"""Observation-time fund disclosures for browsing and post-trade analysis."""
import json
import re

import pandas as pd

from .vendor import CACHE, metadata


def javascript_value(text, name, default):
    assignment = re.search(rf"\b{name}\s*=\s*", text)
    if assignment is None:
        return default
    value, _ = json.JSONDecoder().raw_decode(text[assignment.end():])
    return default if value is None else value


def load_fund_profiles(end, quotes):
    navs, assets = [], []
    for item in metadata():
        code = item["code"]
        path = CACHE / f"{item['exchange']}{code}_profile_{end}.js"
        if not path.exists():
            continue
        data = path.read_text(encoding="utf-8-sig")
        records = javascript_value(data, "Data_netWorthTrend", [])
        # Money-market funds report a different income/NAV convention.
        if records and item["category"] != "money":
            frame = pd.DataFrame(records)
            frame["date"] = (pd.to_datetime(frame.x, unit="ms", utc=True)
                             .dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize())
            frame["nav"] = pd.to_numeric(frame.y, errors="coerce")
            navs.append(frame.loc[frame.nav.gt(0) & frame.date.le(end), ["date", "nav"]]
                        .drop_duplicates("date", keep=False).assign(code=code))
        report = javascript_value(data, "Data_fluctuationScale", {})
        if report.get("categories") and len(report["categories"]) == len(report.get("series", [])):
            frame = pd.DataFrame({"date": pd.to_datetime(report["categories"]),
                                  "aum_cny": [r["y"] for r in report["series"]]})
            frame["aum_cny"] = pd.to_numeric(frame.aum_cny, errors="coerce") * 100_000_000
            assets.append(frame.loc[frame.aum_cny.gt(0) & frame.date.le(end)].assign(code=code))
    nav = (pd.concat(navs, ignore_index=True) if navs else
           pd.DataFrame({"code": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                         "nav": pd.Series(dtype=float)}))
    aum = (pd.concat(assets, ignore_index=True) if assets else
           pd.DataFrame({"code": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                         "aum_cny": pd.Series(dtype=float)}))
    nav = nav.merge(quotes[["code", "date", "close"]], how="left", on=["code", "date"])
    nav["premium_estimate"] = nav["close"] / nav.nav - 1
    for frame in [nav, aum]:
        frame["source"] = "eastmoney_profile"
        frame["published_at"] = pd.NaT
    return nav.drop(columns="close"), aum
