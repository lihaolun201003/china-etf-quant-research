"""Acquire and replay real 510050 bars at supported exchange periods."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..backtest import band
from ..metrics import summarize
from .data import QQ, source_json
from .matching import BAR_MINUTES, SESSION_OPEN_MINUTES, Candle
from .phase4_grid import FIFTEEN, Case, Session, digest
from .phase4_grid_audit import audit
from .phase4_run import records
from .phase5_data import FIRST, HALF_FIRST, LAST, PRICES, check_actions, inputs, longest
from .phase5_grid import freeze
from .phase5_sleeve import LongSleeve


CODE = "510050"
RAW = Path("data/minute/510050_multiscale/raw")
OUT = Path("results/phase5_grid_multiscale")
CAPITAL = 100_000
FEE_BPS = 1.5
COMP_FIELDS = [*PRICES, "volume"]


def fetch_tencent():
    RAW.mkdir(parents=True, exist_ok=True)

    def acquire(minutes):
        cursor = (pd.Timestamp(LAST) + pd.Timedelta(days=1)).strftime("%Y%m%d0000")
        while cursor >= pd.Timestamp(FIRST).strftime("%Y%m%d0000"):
            path = RAW / f"qq_{minutes}_{cursor}.raw"
            url = f"{QQ}/kline/mkline?param=sh{CODE},m{minutes},{cursor},640"
            if not path.exists() and minutes == 10:
                from ..vendor import fetch
                path.write_bytes(fetch(url))
            block = page_rows(source_json(path, url), minutes)
            if not block:
                break
            earlier = min(r[0] for r in block)
            if earlier >= cursor:
                raise ValueError(f"Tencent {minutes}m cursor did not advance")
            cursor = earlier

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(acquire, BAR_MINUTES))


def page_rows(payload, minutes):
    data = payload.get("data")
    return data.get(f"sh{CODE}", {}).get(f"m{minutes}", []) if isinstance(data, dict) else []


def native(minutes):
    rows = []
    for path in sorted(RAW.glob(f"qq_{minutes}_*.raw")):
        if not re.fullmatch(r"qq_\d+_\d{12}\.raw", path.name):
            continue
        payload = json.loads(path.read_bytes())
        rows.extend(r[:6] for r in page_rows(payload, minutes))
    frame = pd.DataFrame(rows, columns=["end", "open", "close", "high", "low", "volume"]).drop_duplicates()
    if frame.end.duplicated().any():
        raise ValueError(f"Conflicting Tencent {minutes}m bars across pages")
    frame["end"] = pd.to_datetime(frame.end, format="%Y%m%d%H%M")
    frame["date"] = frame.end.dt.normalize()
    frame[COMP_FIELDS] = frame[COMP_FIELDS].apply(pd.to_numeric)
    frame["volume"] *= 100
    frame["amount"] = np.nan
    return frame[frame.date.between(FIRST, LAST)].sort_values("end").reset_index(drop=True)


def end_minutes(minutes):
    return tuple(end for start in SESSION_OPEN_MINUTES for end in range(start + minutes, start + 121, minutes))


def from_pinned(sessions):
    rows = [dict(date=s.date, end=b.end, open=b.open, high=b.high, low=b.low,
                 close=b.close, volume=b.volume, amount=b.amount) for s in sessions for b in s.bars]
    return pd.DataFrame(rows)


def aggregate(frame, minutes):
    """Use only full aligned groups of real 5-minute bars and restart at lunch."""
    ended = frame.end.dt.hour * 60 + frame.end.dt.minute
    opening = np.where(ended <= 690, 570, 780)
    elapsed = ended - opening
    finish = opening + ((elapsed + minutes - 1) // minutes) * minutes
    grouped = frame.assign(bucket=frame.date + pd.to_timedelta(finish, unit="min")).groupby(["date", "bucket"])
    coarse = grouped.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                         close=("close", "last"), volume=("volume", "sum"), count=("end", "size"),
                         amount=("amount", lambda s: s.sum() if s.notna().all() else np.nan)).reset_index()
    if not coarse["count"].eq(minutes // 5).all():
        raise ValueError(f"Incomplete {minutes} minute group")
    return coarse.drop(columns="count").rename(columns={"bucket": "end"})


def reconcile(frame, minutes, calendar, daily):
    if frame.empty:
        return pd.DataFrame(), []
    valid = (np.isfinite(frame[COMP_FIELDS]).all(axis=1) & frame.volume.ge(0) & frame.low.gt(0)
             & frame.low.le(frame[["open", "close"]].min(axis=1))
             & frame.high.ge(frame[["open", "close"]].max(axis=1)) & frame.date.isin(calendar))
    if not valid.all() or frame.end.duplicated().any():
        raise ValueError(f"Invalid row or timestamp in {minutes}m data")
    minute = frame.end.dt.hour * 60 + frame.end.dt.minute
    slots = frame.assign(slot=minute).groupby("date").slot.agg(tuple)
    bars = frame.groupby("date").agg(bars=("end", "size"), open=("open", "first"), high=("high", "max"),
                                     low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
    rows = bars.join(daily, rsuffix="_daily")
    differences = pd.concat({p: (rows[p] - rows[f"{p}_daily"]).abs() for p in PRICES}, axis=1)
    rows["close_error"] = differences.close
    rows["max_ohlc_error"] = differences.max(axis=1)
    rows["volume_error"] = (rows.volume - rows.volume_daily).abs()
    rows["eligible"] = (
        slots.map(lambda actual: actual == end_minutes(minutes)) & rows.close_error.le(.00101)
        & np.isclose(rows.volume, rows.volume_daily, atol=100, rtol=.0001))
    days = longest(calendar, set(rows.index[rows.eligible]))
    return rows, days


def build_sessions(frame, days, minutes, daily, actions, rule):
    selected = frame[frame.date.isin(days)]
    schedules = {name: {getattr(a, name): a for a in actions if a.code == CODE}
                 for name in ("ex", "record", "payment")}
    closes = daily.close.dropna()
    sessions = []
    for day, rows in selected.groupby("date"):
        index = closes.index.searchsorted(day)
        if not index:
            raise ValueError("Missing preceding trading session reference")
        prior, price = closes.index[index - 1], closes.iloc[index - 1]
        action = schedules["ex"].get(day)
        reference = (price - action.cash) / action.split if action else price
        bars = tuple(Candle(CODE, row.end, row.open, row.high, row.low, row.close, row.volume,
                            None if pd.isna(row.amount) else row.amount, minutes) for row in rows.itertuples())
        floor, ceiling = band(reference, rule)
        if any(b.low < floor - 1e-7 or b.high > ceiling + 1e-7 for b in bars):
            raise ValueError(f"Out-of-band raw candle on {day.date()} for {minutes}m")
        sessions.append(Session(day, prior + FIFTEEN, bars[0].start, day + FIFTEEN, rule, reference, bars,
                                action, schedules["record"].get(day), schedules["payment"].get(day)))
    return tuple(sessions)


def run_group(label, sessions, picked, execution, collar):
    minutes = sessions[0].bars[0].minutes
    first, last = sessions[0].date, sessions[-1].date
    years = ((last - first).days + 1) / 365.2425
    summary, audit_rows, daily_rows, orders, fills, distributions = [], [], [], [], [], []
    for row in picked.itertuples(index=False):
        case = Case(f"{row.parameter_id}-{label}", row.parameter_id, row.portfolio, "grid",
                    row.weight, row.spacing, row.qty, "base", FEE_BPS, 0)
        sleeve = LongSleeve(CODE, case, execution, CAPITAL, collar, 0).run(sessions)
        checked = audit(sleeve, sessions)
        if not checked["passed"]:
            raise ValueError(f"{case.experiment_id}: {checked['details']}")
        fill_rows = list(records([sleeve], "fills"))
        if len({f["at"] for f in fill_rows}) != len(fill_rows):
            raise ValueError(f"{case.experiment_id} had multiple executions in one source candle")
        snapshots = pd.DataFrame(sleeve.rows).set_index("date")
        nav = snapshots.cash + snapshots.market_value
        perf = summarize(SimpleNamespace(nav=nav, trades=pd.DataFrame(), initial_cash=CAPITAL))
        final = snapshots.iloc[-1]
        buys = sum(f["side"] == 1 for f in fill_rows)
        summary.append(dict(experiment_id=case.experiment_id, phase4_experiment_id=row.experiment_id,
                            parameter_id=case.parameter_id, experiment=label, code=CODE, minutes=minutes,
                            start=first, end=last, sessions=len(sessions), initial_cash=CAPITAL,
                            spacing=case.spacing, qty=case.qty, weight=case.weight,
                            final_asset=nav.iloc[-1], net_profit=nav.iloc[-1] - CAPITAL,
                            cumulative_return=perf["cumulative"],
                            annualized_return=(nav.iloc[-1] / CAPITAL) ** (1 / years) - 1,
                            max_drawdown=perf["max_drawdown"], drawdown_sessions=perf["max_drawdown_sessions"],
                            sharpe=perf["sharpe"], buy_count=buys, sell_count=len(fill_rows) - buys,
                            fills=len(fill_rows), grid_pairs=sleeve.pair_count(), grid_profit=sleeve.pairs.profit,
                            realized_pnl=final.realized, unrealized_pnl=final.unrealized,
                            dividend=final.dividend_income, commission=final.commission_cumulative,
                            minimum_cash=sleeve.cash_floor, end_cash=final.cash, end_shares=final.shares,
                            end_market_value=final.market_value))
        audit_rows.append(dict(experiment_id=case.experiment_id, experiment=label, **checked))
        daily_rows.extend(dict(experiment_id=case.experiment_id, asset=d["cash"] + d["market_value"], **d)
                          for d in sleeve.rows)
        orders.extend(records([sleeve], "orders"))
        fills.extend(fill_rows)
        distributions.extend(dict(experiment_id=case.experiment_id, **event) for event in sleeve.adjustments)
    print(f"{label} {first.date()} to {last.date()}: {len(summary)} accounts audited", flush=True)
    return summary, audit_rows, daily_rows, orders, fills, distributions


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, execution, pinned, pinned_versions, calendar, daily, _ = inputs()
    picked, frozen_hash = freeze(OUT)
    if set(picked.etf_codes) != {CODE} or set(picked.portfolio) != {"A"}:
        raise ValueError("Unexpected instruments in the frozen 70 strategies")
    daily_etf = daily.loc[CODE]
    raw_periods = {minutes: native(minutes) for minutes in BAR_MINUTES}
    half = from_pinned(pinned[CODE])
    base_frames = raw_periods[5].set_index("end")[COMP_FIELDS]
    if not np.array_equal(base_frames.loc[half.end].to_numpy(), half[COMP_FIELDS].to_numpy()):
        raise ValueError("Recent native 5m does not reproduce the pinned snapshot")
    coverage, quality, days_by_period = [], [], {}
    for minutes, frame in raw_periods.items():
        stats, days = reconcile(frame, minutes, calendar, daily_etf)
        days_by_period[minutes] = days
        if len(stats):
            quality.append(stats.reset_index().assign(minutes=minutes))
            frame.to_parquet(RAW.parent / f"tencent_510050_{minutes}m.parquet", index=False)
        coverage.append(dict(code=CODE, source="Tencent mkline", minutes=minutes, bars=len(frame),
                             first=frame.date.min(), last=frame.date.max(), observed_sessions=frame.date.nunique(),
                             qualified_sessions=len(days), longest_start=days[0] if days else None,
                             longest_end=days[-1] if days else None, requested_sessions=len(calendar),
                             full_target=len(days) == len(calendar), rejected_sessions=len(stats) - int(stats.eligible.sum())
                             if len(stats) else 0, daily_ohlc_disagreements=int(stats.max_ohlc_error.gt(.00101).sum())
                             if len(stats) else 0))
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    pd.concat(quality, ignore_index=True).to_csv(OUT / "native_daily_quality.csv", index=False)
    full = [m for m in BAR_MINUTES if len(days_by_period[m]) == len(calendar)]
    chosen = min(full) if full else max(BAR_MINUTES, key=lambda m: (len(days_by_period[m]), -m))
    extended = [m for m in BAR_MINUTES if days_by_period[m] and days_by_period[m][0] < pd.Timestamp(HALF_FIRST)]
    all_days = set(day for minutes in extended for day in days_by_period[minutes])
    actions = check_actions(daily, all_days)
    collar = cfg["grid"]["seed_collar_bps"]
    rule = pinned[CODE][0].rule
    half_days = [s.date for s in pinned[CODE]]
    overlap = []
    datasets = {"half_5m": pinned[CODE]}
    for minutes in (15, 30, 60):
        coarse = aggregate(half, minutes)
        coarse.to_parquet(RAW.parent / f"510050_half_from_5m_{minutes}m.parquet", index=False)
        datasets[f"half_aggregate_{minutes}m"] = build_sessions(coarse, half_days, minutes, daily_etf, actions, rule)
        check = coarse.set_index("end")[COMP_FIELDS].join(raw_periods[minutes].set_index("end")[COMP_FIELDS],
                                                         rsuffix="_native", how="inner")
        overlap.append(dict(minutes=minutes, common_bars=len(check), any_ohlc_difference=int(
            pd.concat([(check[p] - check[f"{p}_native"]).abs() for p in PRICES], axis=1).max(axis=1).gt(1e-7).sum()),
                            volume_differences=int((check.volume - check.volume_native).abs().gt(1e-7).sum())))
    for minutes in extended:
        datasets[f"extended_native_{minutes}m"] = build_sessions(raw_periods[minutes], days_by_period[minutes],
                                                                  minutes, daily_etf, actions, rule)
    pd.DataFrame(overlap).to_csv(OUT / "native_aggregation_overlap.csv", index=False)

    payload = [[] for _ in range(6)]
    for label, sessions in datasets.items():
        for target, part in zip(payload, run_group(label, sessions, picked, execution, collar), strict=True):
            target.extend(part)
    summary, audits, daily_rows, order_rows, fill_rows, distributions = (pd.DataFrame(p) for p in payload)
    zero = summary[summary.experiment.eq("half_5m")].set_index("parameter_id").cumulative_return
    original = pd.read_csv("results/phase4_grid/fee_sensitivity.csv").query("bps == 1.5 and minimum == 0")
    reference = original.set_index("parameter_id").final_asset.reindex(zero.index)
    half_base = summary[summary.experiment.eq("half_5m")].set_index("parameter_id").final_asset.reindex(zero.index)
    if len(zero) != 70 or not np.allclose(reference, half_base, rtol=0, atol=1e-6):
        raise ValueError("5-minute financial results do not match Phase 4")
    half_cmp = summary[summary.experiment.str.startswith("half_")].copy()
    half_cmp["return_difference_vs_5m"] = half_cmp.cumulative_return - half_cmp.parameter_id.map(zero)
    half_cmp.to_csv(OUT / "half_year_comparison.csv", index=False)
    summary[summary.experiment.str.startswith("extended_")].to_csv(OUT / "extended_summary.csv", index=False)
    if len(audits) != 70 * len(datasets) or not audits.passed.all():
        raise ValueError("Incomplete replay or audit coverage")
    for filename, frame in (("summary.csv", summary), ("audit.csv", audits), ("daily_accounts.csv.gz", daily_rows),
                            ("orders.csv.gz", order_rows), ("fills.csv.gz", fill_rows),
                            ("corporate_actions.csv", distributions)):
        frame.to_csv(OUT / filename, index=False)
    hashes = {path.as_posix(): digest(path) for path in sorted(RAW.glob("qq_*.raw"))}
    hashes.update({path.as_posix(): digest(path) for path in sorted(RAW.parent.glob("*.parquet"))})
    manifest = dict(selected_minutes=chosen, full_five_year_coverage=bool(full), capital=CAPITAL, commission_bps=FEE_BPS,
                    minimum_commission=0, matching="base", frozen_sha256=frozen_hash,
                    pinned=tape_versions(pinned_versions), files=hashes,
                    audited_accounts=len(audits), fills=len(fill_rows),
                    bar_policy="at most one execution per ETF and bar; skip two-sided ambiguity; refresh on next bar")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def tape_versions(pinned):
    return {k: pinned[k] for k in ("minute_sha256", "database_sha256", "base_config_sha256")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-tencent", action="store_true")
    flags = parser.parse_args()
    if flags.fetch_tencent:
        fetch_tencent()
    run()
