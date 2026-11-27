"""Fetch, normalize and audit the minute tape without manufacturing missing bars."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..data import DB
from ..vendor import fetch, metadata
from .matching import Candle

ROOT = Path("data/minute")
RAW = ROOT / "raw"
PARQUET = ROOT / "bars_5m.parquet"
OUT = Path("results/phase2")
QQ = "https://ifzq.gtimg.cn/appstock/app"
SLOTS = tuple(range(9 * 60 + 35, 11 * 60 + 31, 5)) + tuple(range(13 * 60 + 5, 15 * 60 + 1, 5))
PRICE_FIELDS = ["open", "close", "high", "low"]


def source_json(path, url):
    if path.exists():
        return json.loads(path.read_bytes())
    payload = fetch(url)
    data = json.loads(payload)
    if data.get("code") != 0 or not isinstance(data.get("data"), dict):
        raise ValueError(f"Tencent reported {data.get('msg')}")
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return data


def acquire(first, last, workers=10):
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    RAW.mkdir(parents=True, exist_ok=True)

    def collect(item):
        symbol = item["exchange"] + item["code"]
        cursor = (last + pd.Timedelta(days=1)).strftime("%Y%m%d%H%M")
        minimum = first.strftime("%Y%m%d") + "0935"
        paths, error = [], None
        try:
            while cursor > minimum:
                name = f"qq_{symbol}_{cursor}.json"
                raw = source_json(RAW / name, f"{QQ}/kline/mkline?param={symbol},m5,{cursor},640")
                pages = raw["data"][symbol].get("m5", [])
                paths.append(name)
                if not pages:
                    break
                next_cursor = min(row[0] for row in pages)
                if next_cursor >= cursor:
                    raise ValueError("Provider cursor did not move backward")
                cursor = next_cursor
        except (OSError, ValueError, KeyError) as failure:
            error = f"{type(failure).__name__}: {failure}"
        amount_path = f"qq_amount_{symbol}_{last:%Y%m%d}.json"
        try:
            source_json(RAW / amount_path, f"{QQ}/day/query?code={symbol}")
        except (OSError, ValueError):
            amount_path = None
        return item["code"], {"files": paths, "amount_file": amount_path, "error": error}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        sources = dict(pool.map(collect, metadata()))
    manifest = {"from": str(first.date()), "to": str(last.date()), "sources": sources,
                "acquired_at": datetime.now(timezone.utc).isoformat(), "page_requested": 640,
                "source": "Tencent mkline and day/query"}
    (RAW / f"snapshot_{first:%Y%m%d}_{last:%Y%m%d}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def read_amounts(symbol, path):
    """Exact differences of published cumulative CNY, joined only with matching volumes."""
    if not path:
        return pd.DataFrame(columns=["end", "amount", "timeline_volume"])
    payload = json.loads((RAW / path).read_bytes())
    samples = []
    for day in payload["data"].get(symbol, {}).get("data", []):
        if not isinstance(day.get("data"), list):
            continue
        lookup = {}
        for item in day["data"]:
            if isinstance(item, str):
                fields = item.split()
                if len(fields) >= 4:
                    try:
                        lookup[fields[0]] = (float(fields[2]) * 100, float(fields[3]))
                    except ValueError:
                        continue
        for j, slot in enumerate(SLOTS):
            now = f"{slot // 60:02d}{slot % 60:02d}"
            earlier = SLOTS[j - 1] if j else None
            previous = (f"{earlier // 60:02d}{earlier % 60:02d}" if j != 24 else "1300") if j else None
            if now not in lookup or (previous and previous not in lookup):
                continue
            vol, amount = lookup[now]
            pre_vol, pre_amount = lookup[previous] if previous else (0., 0.)
            samples.append((day["date"] + now, amount - pre_amount, vol - pre_vol))
    frame = pd.DataFrame(samples, columns=["end", "amount", "timeline_volume"])
    frame["end"] = pd.to_datetime(frame.end, format="%Y%m%d%H%M")
    return frame.drop_duplicates("end", keep=False)


def normalize(manifest):
    first, last = pd.Timestamp(manifest["from"]), pd.Timestamp(manifest["to"])
    record = []
    for item in metadata():
        code = item["code"]
        source = manifest["sources"][code]
        symbol = item["exchange"] + code
        rows = []
        for filename in source["files"]:
            data = json.loads((RAW / filename).read_bytes())
            rows.extend(item[:6] for item in data["data"][symbol].get("m5", []))
        if not rows:
            continue
        frame = pd.DataFrame(rows, columns=["end", *PRICE_FIELDS, "volume"]).drop_duplicates()
        if not frame.end.is_unique:
            raise ValueError(f"Conflicting minute candles for {code}")
        frame["end"] = pd.to_datetime(frame.end, format="%Y%m%d%H%M")
        frame["date"] = frame.end.dt.normalize()
        frame = frame[frame.date.between(first, last)].copy()
        frame["slot"] = frame.end.dt.hour * 60 + frame.end.dt.minute
        frame[[*PRICE_FIELDS, "volume"]] = frame[[*PRICE_FIELDS, "volume"]].apply(pd.to_numeric)
        frame["volume"] = frame.volume * 100
        amounts = read_amounts(symbol, source["amount_file"])
        frame = frame.merge(amounts, how="left", on="end") if len(amounts) else frame.assign(amount=np.nan, timeline_volume=np.nan)
        scale = (frame.timeline_volume - frame.volume).abs().le(100.0)
        worth = frame.amount.between((frame.low - .001) * frame.volume - .01,
                                     (frame.high + .001) * frame.volume + .01)
        frame["amount"] = frame.amount.where(scale & worth & frame.amount.ge(0))
        frame["amount_source"] = np.where(frame.amount.notna(), "tencent_day_cumulative_diff", "")
        frame["source"] = "tencent_mkline"
        record.append(frame.drop(columns="timeline_volume").assign(code=code))
    if not record:
        raise ValueError("No usable source data")
    df = pd.concat(record, ignore_index=True).sort_values(["end", "code"])
    invalid = (~np.isfinite(df[[*PRICE_FIELDS, "volume"]])).any(axis=1)
    invalid |= df.low.le(0) | df.volume.lt(0) | df.high.lt(df[["low", "open", "close"]].max(axis=1))
    invalid |= df.low.gt(df[["open", "close"]].min(axis=1)) | ~df.slot.isin(SLOTS)
    if invalid.any():
        raise ValueError(f"Invalid real candles require investigation: {invalid.sum()}")
    return df.reset_index(drop=True)


def quality(df, manifest):
    with duckdb.connect(str(DB), read_only=True) as db:
        daily = db.execute("""SELECT code, date, open, high, low, close, volume, amount
                              FROM bars WHERE date BETWEEN ? AND ?""",
                           [manifest["from"], manifest["to"]]).df()
        sessions = db.execute("SELECT date FROM sessions WHERE date BETWEEN ? AND ? ORDER BY date",
                              [manifest["from"], manifest["to"]]).df().date
    aggregate = df.groupby(["code", "date"]).agg(
        bars=("end", "size"), open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"), volume=("volume", "sum"),
        slot_first=("slot", "min"), slot_last=("slot", "max"),
        amount_bars=("amount", "count"), amount=("amount", "sum")).reset_index()
    codes = sorted(manifest["sources"])
    pairs = pd.MultiIndex.from_product([codes, sessions], names=["code", "date"]).to_frame(index=False)
    comparison = pairs.merge(aggregate, how="left", on=["code", "date"]).merge(
        daily, how="left", on=["code", "date"], suffixes=("", "_daily"))
    prices = pd.DataFrame({field: (comparison[field] - comparison[field + "_daily"]).abs()
                           for field in PRICE_FIELDS})
    comparison["price_diff_max"] = prices.max(axis=1)
    comparison["volume_relative_diff"] = (comparison.volume / comparison.volume_daily - 1).abs()
    comparison["same_volume"] = np.isclose(comparison.volume, comparison.volume_daily, atol=100, rtol=.0001)
    comparison["close_volume_ok"] = prices.close.le(.00101) & comparison.same_volume
    comparison["aggregation_ok"] = comparison.price_diff_max.le(.00101) & comparison.same_volume
    comparison["bars"] = comparison.bars.fillna(0).astype(int)
    comparison["amount_bars"] = comparison.amount_bars.fillna(0).astype(int)
    comparison["missing_slots"] = 48 - comparison.bars
    comparison["delayed_open_pattern"] = (comparison.bars.eq(36) & comparison.slot_first.eq(10 * 60 + 35)
                                          & comparison.slot_last.eq(15 * 60) & comparison.close_volume_ok)
    full = comparison.pivot(index="date", columns="code", values="bars").eq(48).all(axis=1)
    blocks = full.ne(full.shift()).cumsum()
    covers = [part.index for _, part in full.groupby(blocks) if part.iloc[0]]
    longest = max(covers, key=len) if covers else []
    OUT.mkdir(parents=True, exist_ok=True)
    columns = ["code", "date", "bars", "missing_slots", "slot_first", "slot_last", "price_diff_max",
               "volume_relative_diff", "close_volume_ok", "aggregation_ok", "amount_bars", "delayed_open_pattern"]
    comparison[columns].to_csv(OUT / "minute_audit_by_session.csv", index=False)
    firstlast = df.groupby("code").date.agg(first="min", last="max").reset_index()
    grouped = comparison.groupby("code").agg(bars=("bars", "sum"), amount_bars=("amount_bars", "sum"),
                                               missing_slots=("missing_slots", "sum"),
                                               matched_sessions=("aggregation_ok", "sum"),
                                               delayed_opens=("delayed_open_pattern", "sum"))
    grouped["full_sessions"] = comparison.assign(full=comparison.bars.eq(48)).groupby("code").full.sum()
    grouped.reset_index().merge(firstlast, on="code", how="left").to_csv(
        OUT / "minute_coverage.csv", index=False)
    info = {
        "from": manifest["from"], "to": manifest["to"], "codes": int(df.code.nunique()),
        "expected_sessions": len(sessions), "bars": len(df),
        "zero_volume_bars": int(df.volume.eq(0).sum()),
        "null_amount_bars": int(df.amount.isna().sum()),
        "matched_daily_ohlcv": int(comparison.aggregation_ok.sum()),
        "matched_daily_close_volume": int(comparison.close_volume_ok.sum()),
        "price_mismatches_gt_one_tick": {key: int(prices[key].gt(.00101).sum()) for key in PRICE_FIELDS},
        "raw_volume_max_difference_shares": float((comparison.volume - comparison.volume_daily).abs().max()),
        "delayed_open_patterns": int(comparison.delayed_open_pattern.sum()),
        "all_25_full_sessions": int(full.sum()), "all_25_longest_full_run": len(longest),
        "all_25_longest_full_start": str(longest[0].date()) if len(longest) else None,
        "all_25_longest_full_end": str(longest[-1].date()) if len(longest) else None,
        "source_errors": {c: v["error"] for c, v in manifest["sources"].items() if v["error"]},
        "raw_files": sum(len(v["files"]) for v in manifest["sources"].values()),
        "tape_sha256": sha256(PARQUET.read_bytes()).hexdigest(),
    }
    (OUT / "minute_quality.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def build(first, last):
    start, end = pd.Timestamp(first), pd.Timestamp(last)
    filename = RAW / f"snapshot_{start:%Y%m%d}_{end:%Y%m%d}.json"
    manifest = json.loads(filename.read_text(encoding="utf-8"))
    frame = normalize(manifest)
    temporary = PARQUET.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(PARQUET)
    return quality(frame, manifest)


class Tape:
    def __init__(self, frame):
        self.frame = frame
        self.days = {}
        self.by_code = {}
        for day, group in frame.groupby("date"):
            self.by_code[day] = {
                code: rows.set_index("slot") for code, rows in group.groupby("code")}
            self.days[day] = [
                (stamp, tuple(Candle(r.code, stamp, r.open, r.high, r.low, r.close,
                                     r.volume, None if pd.isna(r.amount) else r.amount)
                              for r in bars.itertuples(index=False)))
                for stamp, bars in group.groupby("end", sort=True)]

    @classmethod
    def load(cls):
        return cls(pd.read_parquet(PARQUET))

    def curve(self, day, code, count):
        profiles = []
        for old in reversed([past for past in self.by_code if past < day]):
            observed = self.by_code[old].get(code)
            if observed is not None and len(observed) == 48 and observed.volume.sum() > 0:
                profiles.append((observed.volume / observed.volume.sum()).reindex(SLOTS).to_numpy())
            if len(profiles) >= count:
                break
        return np.mean(profiles, axis=0) if profiles else None
