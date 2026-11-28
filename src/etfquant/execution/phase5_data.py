"""Verified five-minute coverage and point-in-time actions for Phase 5."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import json

import duckdb
import numpy as np
import pandas as pd

from ..backtest import band
from ..data import DB
from .data import PARQUET, QQ, RAW, SLOTS, Tape, source_json
from .phase4_grid import FIFTEEN, NAMES, Session, digest, load as load_phase4

OUT = Path("results/phase5_grid_longterm")
SNAPSHOTS = Path("data/minute/phase5")
FIRST, LAST = "2021-11-28", "2026-11-27"
HALF_FIRST = "2026-05-28"
ACTIONS = Path("configs/phase5_actions.csv")
PRICES = ["open", "high", "low", "close"]


@dataclass(frozen=True)
class Distribution:
    code: str
    published: pd.Timestamp
    record: pd.Timestamp
    ex: pd.Timestamp
    payment: pd.Timestamp
    cash: float
    split: float
    source: str


def longest(days, valid):
    """Choose the latest run on a tie, with the exchange calendar defining adjacency."""
    runs, active = [], []
    for day in days:
        if day in valid:
            active.append(day)
        elif active:
            runs.append(active)
            active = []
    if active:
        runs.append(active)
    return max(runs, key=lambda r: (len(r), r[-1]), default=[])


def fetch_tencent():
    """Page both target ETFs and preserve all responses, including an empty final page."""
    raw = SNAPSHOTS / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    minimum = pd.Timestamp(FIRST).strftime("%Y%m%d") + "0000"
    stop = (pd.Timestamp(LAST) + pd.Timedelta(days=1)).strftime("%Y%m%d") + "0000"

    def acquire(code):
        symbol, cursor = f"sh{code}", stop
        visited, oldest = [], None
        while cursor > minimum:
            name = f"qq_{symbol}_{cursor}.json"
            path = RAW / name if (RAW / name).exists() else raw / name
            data = source_json(path, f"{QQ}/kline/mkline?param={symbol},m5,{cursor},640")
            visited.append(str(path))
            page = data["data"][symbol].get("m5", [])
            if not page:
                break
            oldest = min(row[0] for row in page)
            if oldest >= cursor:
                raise ValueError(f"Nonadvancing Tencent cursor for {code}")
            cursor = oldest
        return code, dict(earliest=oldest, final_cursor=cursor, files=visited)

    with ThreadPoolExecutor(2) as pool:
        summary = dict(pool.map(acquire, NAMES))
    (raw / "qq_pagination.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def inputs():
    config, execution, pinned_clocks, pinned = load_phase4()
    with duckdb.connect(str(DB), read_only=True) as conn:
        daily = conn.execute("""
            SELECT code,date,open,high,low,close,volume,dividend,split FROM bars
            WHERE code IN ('510050','510300') AND date <= ? ORDER BY date,code
        """, [LAST]).df()
        days = pd.DatetimeIndex(conn.execute("SELECT date FROM sessions WHERE date BETWEEN ? AND ? ORDER BY date",
                                             [FIRST, LAST]).df().date)
    source = pd.read_parquet(PARQUET)
    original = source[source.code.isin(NAMES)].copy()
    parts = [original[["code", "end", *PRICES, "volume", "amount", "source"]]]
    for code in NAMES:
        symbol = "sh" + code
        fetched = []
        for path in (SNAPSHOTS / "raw").glob(f"qq_{symbol}_*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            fetched.extend(row[:6] for row in data["data"][symbol].get("m5", []))
        if fetched:
            chunk = pd.DataFrame(fetched, columns=["end", "open", "close", "high", "low", "volume"])
            chunk["end"] = pd.to_datetime(chunk.end, format="%Y%m%d%H%M")
            chunk = chunk[chunk.end.lt(original.loc[original.code.eq(code), "end"].min())]
            chunk["volume"] = pd.to_numeric(chunk.volume) * 100
            parts.append(chunk.assign(code=code, amount=np.nan, source="tencent_mkline")[parts[0].columns])
    for path in sorted((SNAPSHOTS / "import").glob("*.csv")):
        part = pd.read_csv(path, dtype={"code": str}, parse_dates=["end"])
        required = {"code", "end", *PRICES, "volume", "source"}
        if not required <= set(part) or not part.source.fillna("").str.strip().ne("").all():
            raise ValueError(f"Missing raw-price/share-volume fields or source name: {path}")
        if not part.source.ne("tencent_mkline").all():
            raise ValueError("Imported sources require their own source name")
        if "amount" not in part:
            part["amount"] = np.nan
        parts.append(part[parts[0].columns])
    all_rows = pd.concat(parts, ignore_index=True)
    all_rows["date"] = all_rows.end.dt.normalize()
    all_rows = all_rows[all_rows.code.isin(NAMES) & all_rows.date.between(FIRST, LAST)].copy()
    all_rows["slot"] = all_rows.end.dt.hour * 60 + all_rows.end.dt.minute
    daily = daily.set_index(["code", "date"])
    return config, execution, pinned_clocks, pinned, days, daily, all_rows


def check_actions(daily, active):
    frame = pd.read_csv(ACTIONS, dtype={"code": str}, parse_dates=["published", "record", "ex", "payment"])
    published = {}
    for row in frame.itertuples(index=False):
        event = Distribution(**row._asdict())
        if (not event.published < event.record < event.ex <= event.payment
                or not event.source.startswith("https://") or event.cash < 0 or event.split <= 0):
            raise ValueError(f"Invalid verification record: {event}")
        published[(event.code, event.ex)] = event
    for code in NAMES:
        prior = daily.loc[code]
        relevant = prior.loc[prior.index.isin(active)]
        for ex, row in relevant.iterrows():
            if (pd.notna(row.dividend) and row.dividend) or (pd.notna(row.split) and row.split != 1):
                event = published.get((code, ex))
                if event is None or not np.isclose(event.cash, row.dividend) or not np.isclose(event.split, row.split):
                    raise ValueError(f"Missing verified distribution for {code} {ex.date()}")
        for (etf, ex), event in published.items():
            if etf == code and ex in active:
                if ex not in relevant.index or not np.isclose(relevant.at[ex, "dividend"], event.cash):
                    raise ValueError(f"Distribution not reconciled with DuckDB: {event}")
    return list(published.values())


def prepare(out=OUT):
    cfg, execution, pinned_clocks, pinned, days, daily, raw = inputs()
    numeric = raw[[*PRICES, "volume"]].apply(pd.to_numeric, errors="coerce")
    valid = (np.isfinite(numeric).all(axis=1) & numeric.low.gt(0) & numeric.volume.ge(0)
             & numeric.low.le(numeric[["open", "close"]].min(axis=1))
             & numeric.high.ge(numeric[["open", "close"]].max(axis=1))
             & raw.slot.isin(SLOTS) & raw.end.eq(raw.end.dt.floor("5min")) & raw.date.isin(days))
    raw[numeric.columns] = numeric
    clean = raw[valid].sort_values("end")
    unique = clean.drop_duplicates(["code", "end", "source", *PRICES, "volume"])
    conflicts = unique.duplicated(["code", "end", "source"], keep=False)
    clean = unique[~conflicts]
    complete = clean.groupby(["code", "date", "source"]).agg(
        bars=("slot", "nunique"), open=("open", "first"), close=("close", "last"),
        high=("high", "max"), low=("low", "min"), volume=("volume", "sum")
    ).join(daily, on=["code", "date"], rsuffix="_daily")
    complete["max_ohlc_error"] = pd.concat(
        [(complete[p] - complete[p + "_daily"]).abs() for p in PRICES], axis=1).max(axis=1)
    complete["close_ok"] = (complete.close - complete.close_daily).abs().le(.00101)
    complete["volume_ok"] = np.isclose(complete.volume, complete.volume_daily, rtol=.0001, atol=100)
    complete["eligible"] = complete.bars.eq(48) & complete.close_ok & complete.volume_ok
    selected = complete[complete.eligible].reset_index()
    selected["is_pinned"] = selected.source.eq("tencent_mkline")
    selected = selected.sort_values(["code", "date", "is_pinned", "source"], ascending=[True, True, False, True])
    selected = selected.drop_duplicates(["code", "date"])
    prices = clean.merge(selected[["code", "date", "source"]], on=["code", "date", "source"], how="inner")
    coverage = []
    for code in NAMES:
        for name, sub in clean[clean.code.eq(code)].groupby("source"):
            passed = complete.xs((code, name), level=["code", "source"])
            coverage.append(dict(code=code, source=name, start=sub.date.min(), end=sub.date.max(),
                                 sessions=sub.date.nunique(), bars=len(sub), expected_sessions=len(days),
                                 eligible_sessions=int(passed.eligible.sum()),
                                 missing_rate=1 - sub.end.nunique() / (48 * len(days)),
                                 amount_bars=int(sub.amount.notna().sum())))
    active = longest(days, set(selected.groupby("date").size().loc[lambda s: s.eq(2)].index))
    if not active:
        raise ValueError("No shared consecutive five-minute coverage")
    actions = check_actions(daily, active)
    clock_rows = prices[prices.date.isin(active)].sort_values(["end", "code"])
    by_code = {c: [] for c in NAMES}
    tdx = Tape(clock_rows)
    for day in active:
        for code in NAMES:
            bars = tuple(b for _, batch in tdx.days[day] for b in batch if b.code == code)
            history = daily.loc[code].loc[:day].iloc[:-1].dropna(subset=["close"])
            prev_date, prev = history.index[-1], float(history.close.iloc[-1])
            event = next((a for a in actions if a.code == code and a.ex == day), None)
            record = next((a for a in actions if a.code == code and a.record == day), None)
            pay = next((a for a in actions if a.code == code and a.payment == day), None)
            rule = pinned_clocks[code][0].rule
            reference = (prev - event.cash) / event.split if event else prev
            by_code[code].append(Session(day, prev_date + FIFTEEN, bars[0].start, day + FIFTEEN,
                                         rule, reference, bars, event, record, pay))
    overlap = clean.merge(parts_for_overlap(raw), on=["code", "end"], suffixes=("", "_pinned"))
    overlap = overlap[overlap.source.ne("tencent_mkline")]
    quality = dict(
        expected_sessions=len(days), expected_bars_per_etf=len(days) * 48,
        available_first=str(active[0].date()), available_last=str(active[-1].date()),
        available_sessions=len(active), total_target_bars_seen=len(clean),
        invalid_raw_rows=int((~valid).sum()), exact_duplicate_rows=len(raw[valid]) - len(unique),
        conflicting_source_rows=int(conflicts.sum()),
        active_missing_bars=48 * len(NAMES) * len(active) - len(clock_rows),
        cross_source_overlap=len(overlap),
        cross_source_price_disagreements=int(((overlap[PRICES] - overlap[
            [f"{p}_pinned" for p in PRICES]].set_axis(PRICES, axis=1)).abs().max(axis=1) > .00101).sum()),
        cross_source_volume_disagreements=int((~np.isclose(overlap.volume, overlap.volume_pinned,
                                                          rtol=.0001, atol=100)).sum()),
        daily_ohlc_differences={code: int(complete.xs(code).max_ohlc_error.gt(.00101).sum()) for code in NAMES},
        zero_volume_bars=int(clock_rows.volume.eq(0).sum()),
        distribution_count=sum(a.ex in active for a in actions),
        bands_outside_bars=sum(bar.low < lo - 1e-7 or bar.high > hi + 1e-7
                               for sessions in by_code.values() for s in sessions
                               for lo, hi in [band(s.reference, s.rule)] for bar in s.bars),
        exchange_limit_locked_bars=sum(abs(bar.high - bar.low) < 1e-7 and
                                       (abs(bar.close - lo) < 1e-7 or abs(bar.close - hi) < 1e-7)
                                       for sessions in by_code.values() for s in sessions
                                       for lo, hi in [band(s.reference, s.rule)] for bar in s.bars),
    )
    current = selected.sort_values(["code", "date"])
    switches = current.source.ne(current.groupby("code").source.shift()) & current.code.eq(current.code.shift())
    continuity = current.assign(previous_source=current.groupby("code").source.shift(),
                                previous_close=current.groupby("code").close.shift(),
                                previous_date=current.groupby("code").date.shift())
    continuity["raw_open_gap"] = continuity.open / continuity.previous_close - 1
    quality["source_switches"] = continuity.loc[switches, [
        "code", "date", "source", "previous_source", "previous_date", "raw_open_gap", "max_ohlc_error"
    ]].to_dict("records")
    quality["suspension_days"] = int(daily.reset_index().query("date >= @FIRST").volume.eq(0).sum())
    out.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(SNAPSHOTS / "validated_source_bars.parquet", index=False)
    prices.to_parquet(SNAPSHOTS / "bars_5m.parquet", index=False)
    pd.DataFrame(coverage).to_csv(out / "data_coverage.csv", index=False, encoding="utf-8-sig")
    complete.reset_index().to_csv(out / "data_quality_by_session.csv.gz", index=False)
    distributions = daily.reset_index().query("date >= @FIRST and (dividend != 0 or split != 1)")
    verified = pd.read_csv(ACTIONS, dtype={"code": str}, parse_dates=["published", "record", "ex", "payment"])
    distributions.merge(verified[["code", "ex", "published", "record", "payment", "source"]],
                        left_on=["code", "date"], right_on=["code", "ex"], how="left").drop(columns="ex").to_csv(
        out / "historical_distributions.csv", index=False)
    routes = json.loads(Path("configs/phase5_sources.json").read_text(encoding="utf-8"))
    quality["source_attempts"] = routes
    (out / "data_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    files = sorted((SNAPSHOTS / "raw").glob("*")) + sorted((SNAPSHOTS / "import").glob("*.csv"))
    old_source = RAW / "snapshot_20260528_20261127.json"
    trace = json.loads(old_source.read_text(encoding="utf-8"))["sources"]
    files += [old_source, ACTIONS, PARQUET, SNAPSHOTS / "validated_source_bars.parquet", SNAPSHOTS / "bars_5m.parquet"]
    files += [RAW / f for code in NAMES for f in [*trace[code]["files"], trace[code]["amount_file"]] if f]
    (out / "data_sha256.json").write_text(json.dumps({f.as_posix(): digest(f) for f in files if f.is_file()}, indent=2),
                                          encoding="utf-8")
    return cfg, execution, by_code, pinned_clocks, quality, pinned


def parts_for_overlap(raw):
    return raw[raw.source.eq("tencent_mkline")][["code", "end", *PRICES, "volume"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-tencent", action="store_true")
    options = parser.parse_args()
    if options.download_tencent:
        print(json.dumps(fetch_tencent(), indent=2))
    else:
        print(json.dumps(prepare()[4], ensure_ascii=False, default=str))
