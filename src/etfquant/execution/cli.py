"""CLI for Phase 2. Run from the repository root."""
import argparse
import json

from .data import acquire, build
from .experiment import execute, read_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "build", "experiment", "figures", "all"])
    parser.add_argument("--config", default="configs/execution.toml")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    case = read_plan(args.config)["experiment"]
    bounds = case["start"], case["end"]
    if args.command in {"fetch", "all"}:
        record = acquire(*bounds, args.workers)
        errors = {code: r["error"] for code, r in record["sources"].items() if r["error"]}
        print(json.dumps({"source_errors": errors}, ensure_ascii=False))
    if args.command in {"build", "all"}:
        print(json.dumps(build(*bounds), ensure_ascii=False, indent=2))
    if args.command in {"experiment", "all"}:
        execute(args.config)
    if args.command in {"figures", "all"}:
        from .plots import render
        render()


if __name__ == "__main__":
    main()
