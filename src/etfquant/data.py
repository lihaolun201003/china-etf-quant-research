"""Point-in-time price and action data, with a separate archival inspection layer."""
from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import duckdb
import exchange_calendars as xcals
import numpy as np
import pandas as pd

from .vendor import CACHE, INDICES, RAW, archive, metadata
from .fund_profiles import load_fund_profiles

DB = Path("data/database/etf.duckdb")
PROCESSED = Path("data/processed")
META = Path("data/metadata")
PRICES = ["open", "high", "low", "close"]
FIELDS = ["date", *PRICES, "volume", "amount"]


def validate(frame):
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    numeric = [*PRICES, "volume", "amount"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    duplicate = frame.duplicated("date", keep=False)
    bad_price = (~np.isfinite(frame[PRICES])).any(axis=1) | frame[PRICES].le(0).any(axis=1)
    bad_price |= frame.high.lt(frame[["open", "close", "low"]].max(axis=1) - 1e-8)
    bad_price |= frame.low.gt(frame[["open", "close", "high"]].min(axis=1) + 1e-8)
    bad_volume = frame.volume.notna() & (~np.isfinite(frame.volume) | frame.volume.lt(0))
    bad_amount = frame.amount.notna() & (~np.isfinite(frame.amount) | frame.amount.lt(0))
    rejected = duplicate | bad_price | frame.date.isna() | bad_volume | bad_amount
    stats = {"input": len(frame), "duplicates": int(duplicate.sum()),
             "bad_price": int(bad_price.sum()), "bad_volume": int(bad_volume.sum()),
             "bad_amount": int(bad_amount.sum()), "bad_date": int(frame.date.isna().sum()),
             "rejected": int(rejected.sum())}
    return frame.loc[~rejected].sort_values("date"), stats


def catalog():
    path = RAW / "fundcode_search.js"
    if not path.exists():
        return pd.DataFrame(columns=["code", "catalog_name", "catalog_category"])
    rows = json.JSONDecoder().raw_decode(path.read_text(encoding="utf-8-sig").split("=", 1)[1].lstrip())[0]
    return (pd.DataFrame(rows, columns=["code", "pinyin", "catalog_name", "catalog_category", "initials"])
            [["code", "catalog_name", "catalog_category"]].drop_duplicates("code"))


def read_archive():
    frames, audit = [], []
    with ZipFile(archive()) as zipped:
        for path in zipped.namelist():
            if not path.endswith(".csv"):
                continue
            code = Path(path).name.split("_")[0]
            with zipped.open(path) as f:
                frame = pd.read_csv(f, encoding="utf-8-sig")
            frame.columns = ["date" if i == 0 else column.lower()
                             for i, column in enumerate(frame.columns)]
            frame = frame.rename(columns={"amt": "amount"})
            if "outmessage" in frame:
                audit.append({"code": code, "error_file": 1, "input": 0, "rejected": 0})
                continue
            clean, stats = validate(frame[FIELDS])
            frames.append(clean.assign(code=code))
            audit.append({"code": code, "error_file": 0, **stats})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(audit)


def read_raw(symbol, manifest):
    parts = []
    for label, provider, _ in manifest["outcomes"]:
        kind, code, start, end = label.split(":")
        if code != symbol or kind != "raw":
            continue
        if provider == "tencent":
            blob = json.loads((CACHE / f"{symbol}_{start}_{end}.json").read_text(encoding="utf-8"))
            rows = blob["data"][symbol].get("day", [])
            frame = pd.DataFrame([r[:6] for r in rows if start <= r[0] <= end],
                                 columns=["date", "open", "close", "high", "low", "volume"])
            frame["volume"] = pd.to_numeric(frame["volume"]) * 100
            frame["amount"] = np.nan
        elif provider == "akshare":
            frame = pd.read_csv(CACHE / f"ak_{symbol}_{start}_{end}.csv")
            frame = frame.rename(columns=dict(zip(
                ["日期", "开盘", "最高", "最低", "收盘", "成交量", "成交额"], FIELDS)))
            frame["volume"] *= 100
        else:
            continue
        parts.append(frame[FIELDS].assign(source=provider))
    if not parts:
        return pd.DataFrame(columns=[*FIELDS, "source"])
    return pd.concat(parts, ignore_index=True)


def read_actions(symbol, end):
    p = CACHE / f"{symbol}_factor_{pd.Timestamp(end).date()}.js"
    if not p.exists():
        return None
    data = json.JSONDecoder().raw_decode(p.read_text(encoding="utf-8").split("=", 1)[1].lstrip())[0]
    frame = pd.DataFrame(data["data"]).rename(columns={
        "d": "date", "f": "price_factor", "s": "share_factor", "u": "cum_cash"})
    frame["date"] = pd.to_datetime(frame.date)
    fields = ["price_factor", "share_factor", "cum_cash"]
    frame[fields] = frame[fields].apply(pd.to_numeric)
    if not frame.date.is_unique or frame.share_factor.le(0).any():
        raise ValueError(f"Invalid corporate actions for {symbol}")
    frame = frame.sort_values("date")
    share = frame.share_factor / frame.share_factor.shift(fill_value=1.0)
    cash = frame.cum_cash.diff().fillna(frame.cum_cash)
    invalid = frame.price_factor.ne(1) | cash.lt(-1e-8)
    return frame.assign(split=share, dividend=cash, action_review=invalid).query(
        "date > '1900-01-01' and date <= @end")


def read_sina(symbol, end):
    path = CACHE / f"{symbol}_sina_{end}.js"
    if not path.exists():
        return None
    from akshare.stock.cons import hk_js_decode
    from py_mini_racer import MiniRacer

    decoder = MiniRacer()
    decoder.eval(hk_js_decode)
    payload = path.read_text(encoding="utf-8").split("=", 1)[1].split(";", 1)[0].strip().strip('"')
    frame = pd.DataFrame(decoder.call("d", payload))
    if "amount" not in frame:
        frame["amount"] = np.nan
    frame["date"] = pd.to_datetime(frame.date, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
    return frame.loc[frame.date.le(end), FIELDS].assign(source="sina")


def make_research(manifest, snapshot, sessions):
    frames, indices, audit, action_tables = [], [], [], []
    end = pd.Timestamp(manifest["end"])
    for item in [*metadata(), *[{"code": s, "exchange": ""} for s in INDICES]]:
        code = item["code"]
        symbol = item["exchange"] + code
        raw, quality = validate(read_raw(symbol, manifest))
        if code in INDICES:
            indices.append(raw.assign(code=code))
            continue
        independent = read_sina(symbol, manifest["end"])
        disagreements = 0
        if independent is not None:
            independent, _ = validate(independent)
            paired = raw.merge(independent, on="date", suffixes=("_tencent", "_sina"))
            disagreements = int((paired.close_tencent - paired.close_sina).abs().gt(.00101).sum())
            # The earlier archive may be adjusted. Only compare/borrow its traded amount below.
            raw = pd.concat([independent, raw.loc[~raw.date.isin(independent.date)]],
                            ignore_index=True).sort_values("date")
        if raw.empty:
            audit.append({"code": code, "status": "missing_quotes"})
            continue
        outside = int((~raw.date.isin(sessions)).sum())
        raw = raw.loc[raw.date.isin(sessions)].copy()
        if raw.empty:
            audit.append({"code": code, "status": "missing_session_quotes"})
            continue
        actions = read_actions(symbol, end)
        if actions is None or actions.action_review.any():
            audit.append({"code": code, "status": "unverified_actions"})
            continue
        # Where the published event has no bar, apply it before the next observable open.
        mapped = actions.copy()
        positions = raw.date.searchsorted(mapped.date)
        safe = (positions > 0) & (positions < len(raw))
        mapped = mapped.loc[safe].copy()
        mapped["effective_date"] = raw.date.iloc[positions[safe]].to_numpy()
        if mapped.effective_date.duplicated().any():
            audit.append({"code": code, "status": "overlapping_actions_without_bar"})
            continue
        action_tables.append(actions.assign(code=code))
        raw = raw.merge(mapped[["effective_date", "split", "dividend"]],
                        left_on="date", right_on="effective_date", how="left")
        raw[["split", "dividend"]] = raw[["split", "dividend"]].fillna({"split": 1.0, "dividend": 0.0})
        raw = raw.drop(columns="effective_date")
        cash = raw.dividend
        raw["reference"] = (raw.close.shift() - cash) / raw.split
        gross = (raw.close * raw.split + cash) / raw.close.shift()
        raw["return_index"] = gross.fillna(1.0).cumprod()
        raw["code"] = code
        actual = snapshot.loc[snapshot.code.eq(code), ["date", "amount"]]
        raw = raw.merge(actual.rename(columns={"amount": "archive_amount"}), how="left", on="date")
        plausible = raw.archive_amount.between(raw.low * raw.volume * .98, raw.high * raw.volume * 1.02)
        raw["amount"] = raw.amount.where(raw.amount.gt(0), raw.archive_amount.where(plausible))
        raw["liquidity"] = raw.amount.fillna(raw.low * raw.volume)
        frames.append(raw.drop(columns="archive_amount"))
        audit.append({"code": code, "status": "usable", "first": raw.date.min(),
                      "last": raw.date.max(), "sessions_missing": int(sessions.to_series()
                      .between(raw.date.min(), raw.date.max()).sum()) - len(raw),
                      "zero_volume": int(raw.volume.eq(0).sum()),
                      "amount_missing": int(raw.amount.isna().sum()), "actions": len(mapped),
                      "large_research_returns": int((gross - 1).abs().gt(.18).sum()),
                      "independent_close_disagreements": disagreements,
                      "outside_calendar": outside, **quality})
    if not frames or not indices:
        raise ValueError("Verified ETF quotes and index quotes are required")
    actions = pd.concat(action_tables, ignore_index=True)
    return pd.concat(frames, ignore_index=True), pd.concat(indices, ignore_index=True), actions, pd.DataFrame(audit)


def build(end):
    end = str(end)
    manifest = json.loads((RAW / f"vendor_{end}.json").read_text(encoding="utf-8"))
    snapshot, snapshot_audit = read_archive()
    instruments = pd.DataFrame(metadata())
    info = (snapshot.groupby("code").date.agg(first_observed="min", last_observed="max", rows="size")
            .reset_index().merge(snapshot_audit, on="code", how="right")
            .merge(catalog(), on="code", how="left").merge(
                instruments[["code", "name", "index_id", "category"]], on="code", how="left"))
    info["kind"] = np.select([
        info.category.notna() | info.catalog_name.str.contains("ETF", case=False, na=False)
        & ~info.catalog_name.str.contains("联接|LOF", case=False, na=False),
        info.code.str.startswith(("16", "50")) | info.catalog_name.str.contains("LOF", case=False, na=False),
        info.code.str.startswith(("15", "51", "56", "58")),
    ], ["ETF", "LOF_or_other", "ETF_code_candidate"], default="unclassified")
    sessions = xcals.get_calendar("XSHG", start="2005-01-01", end=end).sessions
    quotes, index_prices, actions, audit = make_research(manifest, snapshot, sessions)
    nav, aum = load_fund_profiles(end, quotes)
    listings = pd.read_csv("configs/verified_listings.csv", dtype={"code": str}, parse_dates=["listing_date"])
    fees = pd.read_csv("configs/verified_fees.csv", dtype={"code": str}, parse_dates=["disclosed_on"])
    listings = listings.loc[listings.listing_date.le(end)]
    fees = fees.loc[fees.disclosed_on.le(end)]
    info = info.merge(listings.rename(columns={"source": "listing_source"}), on="code", how="left")
    info["delisting_date"] = pd.NaT
    missing_fields = ["listing_date", "delisting_date", "management_fee", "custody_fee"]
    tables = {"archive_bars": snapshot, "archive_instruments": info, "bars": quotes,
              "instruments": instruments, "index_bars": index_prices, "actions": actions,
              "sessions": pd.DataFrame({"date": sessions}), "research_audit": audit,
              "fund_nav": nav, "fund_aum": aum, "fund_fees": fees,
              "verified_listings": listings}
    for path in [PROCESSED, META, DB.parent]:
        path.mkdir(parents=True, exist_ok=True)
    temporary = DB.with_suffix(".tmp.duckdb")
    temporary.unlink(missing_ok=True)
    with duckdb.connect(str(temporary)) as conn:
        for name, frame in tables.items():
            conn.register("input_frame", frame)
            conn.execute(f"CREATE TABLE {name} AS SELECT * FROM input_frame")
            target = str((PROCESSED / f"{name}.parquet").resolve()).replace("'", "''")
            conn.execute(f"COPY {name} TO '{target}' (FORMAT PARQUET)")
            conn.unregister("input_frame")
        conn.execute("CREATE UNIQUE INDEX bar_key ON bars(code, date)")
    temporary.replace(DB)
    coverage = snapshot.merge(info[["code", "kind"]], on="code")
    report = {
        "vendor_end": end, "vendor_acquired_utc": manifest["acquired_utc"],
        "archive_revision": manifest["revision"],
        "archive_sha256": hashlib.sha256(archive().read_bytes()).hexdigest(),
        "archive_files": len(info), "archive_nonempty_codes": int(snapshot.code.nunique()),
        "archive_rows": len(snapshot),
        "archive_first": str(snapshot.date.min().date()), "archive_last": str(snapshot.date.max().date()),
        "archive_types": info.kind.value_counts().to_dict(),
        "archive_rejections": snapshot_audit.drop(columns="code").sum().astype(int).to_dict(),
        "archive_coverage": coverage.groupby("kind").agg(
            codes=("code", "nunique"), rows=("date", "size"), first=("date", "min"),
            last=("date", "max")).reset_index().to_dict("records"),
        "archive_field_completeness": snapshot[FIELDS].notna().mean().to_dict(),
        "archive_subtick_close": int((snapshot.close * 1000 - (snapshot.close * 1000).round()).abs().gt(.0001).sum()),
        "research_codes": int(quotes.code.nunique()), "research_rows": len(quotes),
        "research_first": str(quotes.date.min().date()), "research_last": str(quotes.date.max().date()),
        "research_sources": quotes.source.value_counts().to_dict(),
        "research_completeness": quotes[[*PRICES, "volume", "amount", "return_index"]].notna().mean().to_dict(),
        "index_coverage": index_prices.groupby("code")["date"].agg(["min", "max", "count"]).reset_index().to_dict("records"),
        "profile_coverage": {
            "nav_codes": int(nav.code.nunique()), "nav_rows": len(nav),
            "matched_premium_rows": int(nav.premium_estimate.notna().sum()),
            "aum_codes": int(aum.code.nunique()), "aum_rows": len(aum),
            "published_at_known": False,
            "verified_listing_codes": int(listings.code.nunique()),
            "verified_fee_codes": int(fees.code.nunique()),
        },
        "missing_fields": missing_fields,
        "failed_requests": [row for row in manifest["outcomes"] if row[1].startswith("error:")],
    }
    (META / "quality.json").write_text(json.dumps(report, indent=2, default=str, ensure_ascii=False),
                                       encoding="utf-8")
    audit.to_csv(META / "research_audit.csv", index=False)
    return report


@dataclass
class Market:
    sessions: pd.DatetimeIndex
    fields: dict[str, pd.DataFrame]
    instruments: pd.DataFrame
    indices: dict[str, pd.DataFrame]

    @classmethod
    def load(cls, db=DB):
        with duckdb.connect(str(db), read_only=True) as conn:
            bars = conn.table("bars").df()
            instruments = conn.table("instruments").df().set_index("code").loc[sorted(bars.code.unique())]
            sessions = pd.DatetimeIndex(conn.table("sessions").df().date).sort_values()
            indices = {code: part.set_index("date").sort_index() for code, part in
                       conn.table("index_bars").df().groupby("code")}
        fields = {field: bars.pivot(index="date", columns="code", values=field)
                  .reindex(index=sessions, columns=instruments.index)
                  for field in ["open", "close", "volume", "liquidity", "reference",
                                "return_index", "split", "dividend"]}
        return cls(sessions, fields, instruments, indices)
