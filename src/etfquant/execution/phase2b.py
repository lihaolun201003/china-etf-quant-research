"""Calibrate, train and evaluate Phase 2B without downloading market data."""
import argparse
from collections import Counter
from dataclasses import replace
import csv
from contextlib import ExitStack
import gzip
import io
import json
import tomllib

import numpy as np
import pandas as pd

from .algorithms import Parameters
from .paired import NAMES, OUT, TaskMarket, create_tasks, replay
from .paired_audit import verify_task

TUNABLE = {"02": "vwap_days", "03": "pov_rate", "04": "ac_kappa"}


def write(rows, name):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def read_config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def task_export(tasks, invalid):
    OUT.mkdir(parents=True, exist_ok=True)
    write([t.row() for group in tasks.values() for t in group], "tasks")
    write(invalid, "excluded_tasks")


def tune(market, validation, config):
    if not validation or any(t.split != "validation" for t in validation):
        raise ValueError("Classic calibration accepts validation tasks only")
    selection = config["selection"]
    penalty = selection["completion_penalty_bps"]
    records, chosen = [], {}
    for model, field in TUNABLE.items():
        for value in selection[field]:
            params = replace(Parameters(), **{field: value})
            scores, completions, costs = [], [], []
            for task in validation:
                ep, _ = replay(market, task, "base", model, params)
                scores.append(ep.score(penalty))
                completions.append(ep.filled / task.qty)
                costs.append(ep.shortfall * 10_000 / task.notional)
            record = {"model": model, "field": field, "value": value,
                      "validation_tasks": len(validation), "mean_score_bps": np.mean(scores),
                      "mean_completion": np.mean(completions), "mean_is_bps": np.mean(costs)}
            records.append(record)
            print(f"{NAMES[model]} {field}={value}: validation {record['mean_score_bps']:.3f} bp", flush=True)
        best = min((row for row in records if row["model"] == model),
                   key=lambda r: (r["mean_score_bps"], -r["mean_completion"]))
        chosen[model] = {field: best["value"]}
    write(records, "parameter_validation")
    (OUT / "classic_selected.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    return chosen


def example_ids(test):
    picks = []
    for code, side, window in [("510300", 1, 12), ("518880", -1, 24), ("513100", 1, 6)]:
        picks.append(next(t.task_id for t in test if t.code == code and t.side == side
                          and t.window == window and t.target_cny == 50000))
    return picks


def gzip_writer(stack, name):
    raw = stack.enter_context((OUT / f"{name}.csv.gz").open("wb"))
    compress = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0))
    stream = stack.enter_context(io.TextIOWrapper(compress, encoding="utf-8", newline=""))
    writer = None

    def emit(rows):
        nonlocal writer
        if rows:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
    return emit


def evaluate(market, tasks, config, chosen, policy):
    penalty = config["selection"]["completion_penalty_bps"]
    modes = config["experiment"]["modes"]
    test = tasks["test"]
    examples = example_ids(test)
    all_rows, paths, audits, extra = [], [], [], []
    action_counts = Counter()
    with ExitStack() as stack:
        order_writer = gzip_writer(stack, "orders")
        event_writer = gzip_writer(stack, "events")
        fill_writer = gzip_writer(stack, "fills")
        for mode in modes:
            for model in NAMES:
                counts = {"orders": 0, "fills": 0, "events": 0, "max_cash_error": 0.}
                params = replace(Parameters(), **chosen.get(model, {}))
                for task in test:
                    ep, steps = replay(market, task, mode, model, params, policy if model == "05" else None,
                                       trace=task.task_id in examples and mode == "base")
                    all_rows.append(ep.summary(model, penalty))
                    paths.extend(steps)
                    record = verify_task(ep)
                    for label in ("orders", "fills", "events"):
                        counts[label] += record[label]
                    counts["max_cash_error"] = max(counts["max_cash_error"], record["max_cash_error"])
                    key = {"task_id": task.task_id, "model": model, "mode": mode}
                    order_writer([{**key, **o.record()} for o in ep.book.orders.values()])
                    event_writer([{**key, **e} for e in ep.book.events])
                    fill_writer([{**key, **f} for f in ep.book.fills])
                    if model == "05":
                        for a, n in ep.used_actions.items():
                            action_counts[mode, a] += n
                audits.append({"model": model, "mode": mode, "tasks_audited": len(test), **counts})
                print(f"{mode}: {NAMES[model]} evaluated on {len(test)} paired orders", flush=True)
    for split in ("train", "validation"):
        for task in tasks[split]:
            ep, _ = replay(market, task, "base", "05", policy=policy)
            extra.append(ep.summary("05", penalty))
    frame = pd.DataFrame(all_rows)
    counts = frame.groupby(["mode", "model"]).task_id.nunique()
    if len(counts) != len(modes) * len(NAMES) or not counts.eq(len(test)).all() or len(frame) != sum(counts):
        raise RuntimeError("Comparison did not evaluate the identical test task set per model and mode")
    write(frame, "test_results")
    write(paths, "example_paths")
    write(audits, "independent_audit")
    write([{"mode": mode, "action": a, "count": n} for (mode, a), n in sorted(action_counts.items())],
          "ppo_test_actions")
    (OUT / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    ppo = pd.concat([pd.DataFrame(extra), frame.loc[frame.model.eq("05") & frame["mode"].eq("base")]],
                    ignore_index=True)
    write(ppo, "ppo_all_splits")
    write(summarize(ppo, ["split"]), "ppo_split_summary")
    summarize_results(frame)
    return len(frame)


def summarize(frame, keys):
    signals = {
        "completion": "mean_completion", "execution_cost": "mean_execution_cost",
        "implementation_shortfall": "mean_shortfall_cny", "is_bps": "mean_is_bps",
        "completion_adjusted_bps": "mean_score_bps", "opportunity_cost": "mean_opportunity_cost",
        "commission": "mean_commission", "arrival_slippage": "mean_arrival_slippage",
        "vwap_deviation": "mean_vwap_deviation", "avg_fill_price": "mean_task_average_fill_price",
        "wait_minutes": "mean_wait_minutes", "children": "mean_children",
    }
    rows = []
    for group_key, g in frame.groupby(keys, sort=True):
        row = dict(zip(keys, group_key if isinstance(group_key, tuple) else (group_key,)))
        count = g.children.sum()
        row.update({"tasks": len(g), **{col: g[src].mean() for src, col in signals.items()},
                    "notional_completion": (g.filled * g.reference).sum() / g.notional.sum(),
                    "child_fill_rate": g.filled_children.sum() / count if count else np.nan,
                    "full_parents_rate": g.completion.eq(1).mean(), "no_fill_rate": g.filled.eq(0).mean(),
                    "exact_vwap_tasks": int(g.vwap_kind.eq("actual").sum()),
                    "proxy_vwap_tasks": int(g.vwap_kind.eq("hlc3_proxy").sum()),
                    "mean_vwap_deviation_actual": g.loc[g.vwap_kind.eq("actual"), "vwap_deviation"].mean(),
                    "mean_vwap_deviation_proxy": g.loc[g.vwap_kind.eq("hlc3_proxy"), "vwap_deviation"].mean(),
                    "cancelled": int(g.cancelled.sum()), "rejected": int(g.rejected.sum()),
                    "p05_cost": g.execution_cost.quantile(.05),
                    "p50_cost": g.execution_cost.median(), "p95_cost": g.execution_cost.quantile(.95),
                    "p99_cost": g.execution_cost.quantile(.99), "max_cost": g.execution_cost.max(),
                    "p95_is_bps": g.is_bps.quantile(.95), "p99_is_bps": g.is_bps.quantile(.99),
                    "max_is_bps": g.is_bps.max()})
        rows.append(row)
    return rows


def summarize_results(frame):
    write(summarize(frame, ["mode", "model"]), "summary")
    dimensions = ("code", "target_cny", "side", "minutes", "start_slot", "liquidity_bucket")
    subgroups = []
    for dim in dimensions:
        for row in summarize(frame, ["mode", "model", dim]):
            subgroups.append({"dimension": dim, "value": row.pop(dim), **row})
    write(subgroups, "by_condition")
    base = frame[frame["mode"].eq("base")]
    extremes = base.sort_values(["model", "is_bps"], ascending=[True, False]).groupby("model").head(10)
    write(extremes, "worst_shortfalls")

    ref = base.loc[base.model.eq("00"), ["task_id", "completion_adjusted_bps"]].set_index("task_id")
    rng = np.random.default_rng(281126)
    intervals = []
    for model, part in base.groupby("model"):
        delta = part.completion_adjusted_bps.to_numpy() - ref.loc[part.task_id, "completion_adjusted_bps"].to_numpy()
        values = pd.DataFrame({"date": part.date, "delta": delta}).groupby("date").delta.agg(["sum", "count"])
        indices = rng.integers(0, len(values), size=(1999, len(values)))
        bootstrap = values["sum"].to_numpy()[indices].sum(axis=1) / values["count"].to_numpy()[indices].sum(axis=1)
        lo, hi = np.quantile(bootstrap, [.025, .975])
        intervals.append({"model": model, "mean_score_gap_bps": delta.mean(), "low_95": lo, "high_95": hi,
                          "test_session_clusters": len(values)})
    write(intervals, "paired_vs_immediate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "report", "all"])
    parser.add_argument("--config", default="configs/execution_2b.toml")
    args = parser.parse_args()
    config = read_config(args.config)
    if args.command == "report":
        from .paired_figures import render
        render()
        return
    market = TaskMarket.load(config["tasks"]["tape_sha256"])
    tasks, invalid = create_tasks(market, config)
    task_export(tasks, invalid)
    if args.command in {"all", "train"}:
        from .ppo import train
        train(market, tasks["train"], tasks["validation"], config)
    if args.command in {"all", "evaluate"}:
        from .ppo import load_policy
        chosen = tune(market, tasks["validation"], config)
        n = evaluate(market, tasks, config, chosen, load_policy())
        run = {"config": config, "valid_counts": {k: len(v) for k, v in tasks.items()},
               "excluded_tasks": len(invalid), "test_runs": n,
               "split_dates": config["splits"],
               "classics": chosen}
        (OUT / "manifest.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    if args.command == "all":
        from .paired_figures import render
        render()


if __name__ == "__main__":
    main()
