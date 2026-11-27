"""Acquire dated, replayable source responses before normalization."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import json
import time
from urllib.request import Request, urlopen
import csv
from zipfile import ZipFile

ARCHIVE_REVISION = "1befd61ca0df43f95a7d7f9b8f873db92fb0e3ee"
ARCHIVE_REPO = "YuxuanXiu/China-ETF-LOF-Daily-Market-Data"
TENCENT = "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
SINA = "https://finance.sina.com.cn/realstock/company"
INDICES = ("sh000300", "sh000985")
CATALOG = "https://fund.eastmoney.com/js/fundcode_search.js"
PROFILES = "https://fund.eastmoney.com/pingzhongdata"
RAW = Path("data/raw")
CACHE = RAW / "vendor"


def fetch(url):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=12) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def cached(name, url):
    path = CACHE / name
    if path.exists():
        return path.read_bytes()
    body = fetch(url)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(body)
    tmp.replace(path)
    return body


def archive():
    path = RAW / "archive.zip"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        body = fetch(f"https://codeload.github.com/{ARCHIVE_REPO}/zip/{ARCHIVE_REVISION}")
        path.write_bytes(body)
    with ZipFile(path) as zipped:
        if not zipped.namelist()[0].startswith(f"China-ETF-LOF-Daily-Market-Data-{ARCHIVE_REVISION}/"):
            raise ValueError("Archive revision does not match the project")
    return path


def metadata():
    with open("configs/universe.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def tencent(symbol, start, end):
    name = f"{symbol}_{start}_{end}.json"
    body = cached(name, f"{TENCENT}?param={symbol},day,{start},{end},750")
    payload = json.loads(body)
    if not isinstance(payload.get("data"), dict) or symbol not in payload["data"]:
        (CACHE / name).unlink(missing_ok=True)
        raise ValueError(f"Tencent returned an invalid response for {symbol}")
    records = payload["data"][symbol].get("day", [])
    if len(records) >= 750:
        raise ValueError(f"Response reached the row limit for {symbol}")
    return [row for row in records if str(start) <= row[0] <= str(end)]


def windows(first, last):
    while first <= last:
        end = min(date(first.year + 1, 12, 31), last)
        yield first, end
        first = end + timedelta(days=1)


def acquire(end, workers=10, use_akshare=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    catalog = RAW / "fundcode_search.js"
    if not catalog.exists():
        try:
            catalog.write_bytes(fetch(CATALOG))
        except OSError as failure:
            print(f"Optional fund catalogue was unavailable: {failure}")
    listed = metadata()
    with ZipFile(archive()) as zipped:
        first_dates = {p.split("/")[-1].split("_")[0]: p.split("_")[-3]
                       for p in zipped.namelist() if p.endswith(".csv")}
    tasks = []
    for row in listed:
        code = row["code"]
        symbol = row["exchange"] + code
        tasks.append(("factor", symbol, None, None))
        tasks.append(("sina", symbol, None, None))
        tasks.append(("profile", symbol, None, None))
        try:
            first = date.fromisoformat(first_dates[code])
        except (ValueError, KeyError):
            first = date(2005, 1, 1)
        tasks.extend(("raw", symbol, start, stop) for start, stop in windows(first, end))
    for symbol in INDICES:
        tasks.extend(("raw", symbol, start, stop)
                     for start, stop in windows(date(2005, 1, 1), end))

    def run(task):
        kind, symbol, start, stop = task
        label = f"{kind}:{symbol}:{start}:{stop}"
        try:
            if kind == "factor":
                body = cached(f"{symbol}_factor_{end}.js", f"{SINA}/{symbol}/hfq.js")
                if not body.startswith(b"var") or b"data" not in body:
                    (CACHE / f"{symbol}_factor_{end}.js").unlink(missing_ok=True)
                    raise ValueError("unexpected corporate-action response")
                return label, "sina", None
            if kind == "sina":
                path = f"{symbol}_sina_{end}.js"
                body = cached(path, f"{SINA}/{symbol}/hisdata_klc2/klc_kl.js")
                if not body.startswith(b"var KLC_K2"):
                    (CACHE / path).unlink(missing_ok=True)
                    raise ValueError("unexpected Sina K-line response")
                return label, "sina", None
            if kind == "profile":
                path = f"{symbol}_profile_{end}.js"
                body = cached(path, f"{PROFILES}/{symbol[2:]}.js")
                if b"Data_netWorthTrend" not in body:
                    (CACHE / path).unlink(missing_ok=True)
                    raise ValueError("unexpected fund profile response")
                return label, "eastmoney_profile", None
            rows = tencent(symbol, start, stop)
            return label, "tencent", len(rows)
        except Exception as original:
            if not use_akshare or kind != "raw" or symbol in INDICES:
                return label, f"error: {original}", 0
            try:
                import akshare as ak
                file = CACHE / f"ak_{symbol}_{start}_{stop}.csv"
                if not file.exists():
                    frame = ak.fund_etf_hist_em(symbol=symbol[2:], period="daily",
                                                start_date=start.strftime("%Y%m%d"),
                                                end_date=stop.strftime("%Y%m%d"), adjust="")
                    if frame.empty:
                        raise ValueError("empty AKShare response")
                    frame.to_csv(file, index=False)
                return label, "akshare", None
            except Exception as alternate:
                return label, f"error: {original}; AKShare: {alternate}", 0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        outcomes = list(executor.map(run, tasks))
    manifest = {"end": str(end), "acquired_utc": datetime.now(timezone.utc).isoformat(),
                "revision": ARCHIVE_REVISION, "outcomes": outcomes}
    (RAW / f"vendor_{end}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    errors = [row for row in outcomes if row[1].startswith("error:")]
    print(f"{len(outcomes)} source requests, {len(errors)} failures")
    for row in errors:
        print(row)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("end", type=date.fromisoformat)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--akshare", action="store_true")
    args = parser.parse_args()
    acquire(args.end, args.workers, args.akshare)
