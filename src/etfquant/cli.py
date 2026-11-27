"""Command-line entry points. Run from the repository root."""
import argparse
import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import duckdb
import exchange_calendars as xcals
import pandas as pd

from .data import DB, build
from .experiments import run_suite
from .vendor import acquire


def latest_session():
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    cutoff = now.date() if now.hour >= 18 else now.date() - timedelta(days=1)
    return xcals.get_calendar("XSHG").date_to_session(pd.Timestamp(cutoff), direction="previous").date()


def main():
    parser = argparse.ArgumentParser(prog="etf-research")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "build", "update"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--end", type=date.fromisoformat, help="snapshot cutoff, defaults to the last completed session")
        if name in ("fetch", "update"):
            cmd.add_argument("--workers", type=int, default=12)
            cmd.add_argument("--akshare", action="store_true", help="try AKShare if Tencent fails")
    run = commands.add_parser("experiment")
    run.add_argument("--config", default="configs/experiment.toml")
    run.add_argument("--workers", type=int, default=4)
    query = commands.add_parser("query")
    query.add_argument("sql")
    query.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.command in ("fetch", "build", "update"):
        end = args.end or latest_session()
        if args.command in ("fetch", "update"):
            acquire(end, args.workers, args.akshare)
        if args.command in ("build", "update"):
            print(json.dumps(build(end), ensure_ascii=False, indent=2, default=str))
    if args.command == "experiment":
        run_suite(args.config, args.workers)
    if args.command == "query":
        with duckdb.connect(str(DB), read_only=True, config={"enable_external_access": "false"}) as db:
            result = db.execute(args.sql).df()
        if args.csv:
            result.to_csv(args.csv, index=False)
        else:
            print(result.to_string(index=False))


if __name__ == "__main__":
    main()
