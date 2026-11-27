"""Reproducible 9 x 7 strategy/algorithm experiment and independent execution benchmark."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

from ..backtest import Engine, Execution, Position, Universe, lot_floor
from ..data import Market
from ..experiments import read_config, CLASSIC
from ..metrics import summarize, period_returns
from .algorithms import NAME, Parameters
from .audit import verify
from .data import OUT, Tape
from .oms import Book, SQLiteCheckpoint
from .replay import Parent, get_market_days, run, run_window, targets_for

VARIANTS = {
    "01": [{"limit_bps": 2}, {"limit_bps": 20}, {"limit_ttl": 1}, {"limit_ttl": 6}],
    "02": [{"window": 6}, {"window": 24}],
    "03": [{"vwap_days": 3}, {"vwap_days": 20}],
    "04": [{"pov_rate": .003}, {"pov_rate": .02}],
    "05": [{"ac_kappa": 0.}, {"ac_kappa": .35}],
    "06": [{"adaptive_ttl": 1}, {"adaptive_ttl": 4}, {"adaptive_bps": 15}],
}


def read_plan(path="configs/execution.toml"):
    with open(path, "rb") as f:
        return tomllib.load(f)


def divide(x, y):
    return x / y if y else np.nan


def execution_metrics(book, parents):
    children = list(book.orders.values())
    n = len(children)
    fill_qty = sum(f["qty"] for f in book.fills)
    gross = sum(f["price"] * f["qty"] for f in book.fills)
    out = {
        "orders": n, "parents": len(parents), "fills": len(book.fills),
        "order_fill_rate": divide(sum(o.filled > 0 for o in children), n),
        "full_order_rate": divide(sum(o.status == "filled" for o in children), n),
        "partial_order_rate": divide(sum(0 < o.filled < o.qty - 1e-7 for o in children), n),
        "cancel_rate": divide(sum(o.status == "cancelled" for o in children), n),
        "reject_rate": divide(sum(o.status == "rejected" for o in children), n),
        "expire_rate": divide(sum(o.status == "expired" for o in children), n),
        "fill_price_qty_weighted": divide(gross, fill_qty),
        "child_wait_minutes": divide(sum(f["qty"] * (f["at"] - book.orders[f["order_id"]].submitted_at
                                                     ).total_seconds() for f in book.fills), 60 * fill_qty),
    }
    cols = {"commission": "commission", "execution_cost": "timed_cost",
            "filled_slippage": "filled_slippage", "opportunity_cost": "opportunity_cost",
            "implementation_shortfall": "implementation_shortfall", "vwap_deviation": "vwap_deviation",
            "child_arrival_slippage": "child_arrival_slippage"}
    out.update({k: float(parents[v].sum()) if len(parents) else 0. for k, v in cols.items()})
    if parents.empty:
        return {**out, "parent_full_rate": np.nan, "parent_notional_fill": np.nan,
                "parent_wait_minutes": np.nan, "slippage_bps": np.nan, "child_arrival_slippage_bps": np.nan,
                "vwap_deviation_bps": np.nan, "vwap_exact_fill_share": np.nan}
    paid_reference = (parents.filled * parents.reference).sum()
    notional = (parents.requested * parents.reference).sum()
    return {**out, "parent_full_rate": parents.remaining.le(1e-7).mean(),
            "parent_notional_fill": divide(paid_reference, notional),
            "parent_wait_minutes": divide(parents.waiting_qty_seconds.sum(), 60 * fill_qty),
            "slippage_bps": divide(out["filled_slippage"] * 10_000, paid_reference),
            "child_arrival_slippage_bps": divide(out["child_arrival_slippage"] * 10_000,
                sum(f["qty"] * book.orders[f["order_id"]].arrival_reference for f in book.fills)),
            "vwap_deviation_bps": divide(out["vwap_deviation"] * 10_000, paid_reference),
            "vwap_exact_fill_share": divide(parents.loc[parents.vwap_kind.eq("actual"), "filled_gross"].sum(), gross)}


def standard_orders(tape, days, codes, notional, default, execution):
    # Calendar rule is fixed independently of the price path.
    dates = pd.DatetimeIndex(days)
    days_to_use = dates[~dates.to_period("M").duplicated()]
    jobs = [(algo, "default", {}) for algo in NAME]
    jobs.extend((algo, f"v{i}", change) for algo, variants in VARIANTS.items()
                for i, change in enumerate(variants, 1))
    records = []
    for day in days_to_use:
        ref = days[day]
        for code in codes:
            mark = ref.references[code]
            qty = lot_floor(notional / mark, execution.lot)
            if not qty:
                continue
            for side in (1, -1):
                for algo, variant, change in jobs:
                    book = Book(execution)
                    book.begin(ref.open, ref.rules, ref.references, ref.corporate)
                    if side == -1:
                        book.positions[code] = Position(qty)
                        book.cash -= qty * mark
                    p = Parent(f"benchmark_{day:%Y%m%d}_{code}", code, side, qty, mark,
                               ref.open, ref.open, last=mark)
                    parents = pd.DataFrame(run_window(tape, ref, book, [p], algo,
                                                      replace(default, **change), "base"))
                    records.append({"day": day, "code": code, "side": side, "algorithm": algo,
                                    "variant": variant, "parameters": json.dumps(change, sort_keys=True),
                                    "requested": qty, "notional": qty * mark,
                                    **execution_metrics(book, parents)})
    return pd.DataFrame(records)


def write_frames(parts, path):
    filled = [p for p in parts if not p.empty]
    columns = list(dict.fromkeys(c for frame in filled for c in frame))
    # Drop unmapped all-null columns per part, then restore the common export schema.
    tables = [frame.dropna(axis=1, how="all") for frame in filled]
    (pd.concat(tables, ignore_index=True).reindex(columns=columns)
     if tables else pd.DataFrame()).to_csv(path, index=False)


def execute(path="configs/execution.toml"):
    options = read_plan(path)
    config = read_config()
    case = options["experiment"]
    params = Parameters(**options["algorithm"])
    engine = Engine(Market.load(), Execution(**config["execution"]), Universe(**config["universe"]))
    tape = Tape.load()
    pool, modes = case["pool"], case["modes"]
    dates = engine.market.sessions[(engine.market.sessions >= case["start"]) &
                                   (engine.market.sessions <= case["end"])]
    if len(dates) < 2 or str(dates[0].date()) != case["start"] or str(dates[-1].date()) != case["end"]:
        raise ValueError("Requested bounds must both be present in the Phase 1 daily snapshot")
    days = get_market_days(engine, tape, dates, pool)
    OUT.mkdir(parents=True, exist_ok=True)
    store = SQLiteCheckpoint(Path("data/minute/oms.sqlite3"))
    daily_refs, signals = {}, {}
    target_rows = []
    for model in CLASSIC:
        signals[model] = targets_for(engine, dates, pool, model)
        daily_refs[model] = engine.run(model, pool, dates[0], dates[-1], "M")
        for target in signals[model].values():
            if not np.allclose(daily_refs[model].targets.loc[target.day].reindex(target.weights),
                               np.array(list(target.weights.values())), rtol=0, atol=1e-12):
                raise RuntimeError(f"Minute target differs from Phase 1: {model}/{target.day}")
            target_rows.extend(dict(strategy=model, date=target.day, asof=target.asof, code=code, weight=w)
                               for code, w in target.weights.items() if w > 0)
    pd.DataFrame(target_rows).to_csv(OUT / "frozen_signals.csv", index=False)
    summaries, audits, rejected = [], [], []
    exports = {x: [] for x in ("orders", "events", "fills", "parents", "daily_accounts", "daily_weights",
                               "intraday_accounts", "corporate_actions", "period_returns")}
    for mode in modes:
        for model in CLASSIC:
            for algo in NAME:
                version = {"strategy": model, "algorithm": algo, "mode": mode}
                try:
                    output = run(tape, days, engine, signals[model], model, algo, params, mode)
                except ValueError as failure:
                    rejected.append({**version, "reason": str(failure)})
                    continue
                daily = output.result()
                reference = daily_refs[model]
                row = {**version, "first": dates[0], "last": dates[-1], "sessions": len(dates),
                       "signal_dates": len(signals[model]), **summarize(daily, reference),
                       **execution_metrics(output.book, output.parents),
                       "average_daily_tracking_gap": output.daily.deviation.mean(),
                       "final_tracking_gap": output.daily.deviation.iloc[-1],
                       "daily_reference_return": reference.nav.iloc[-1] / reference.initial_cash - 1,
                       "daily_reference_cost": summarize(reference)["cost"]}
                summaries.append(row)
                if mode != "base":
                    continue
                audits.append({**version, **verify(output, tape, days, mode)})
                store.save(f"{model}/{algo}/{mode}", output.book)
                p_returns = pd.concat([period_returns(daily, f).rename_axis("date").reset_index(name="return")
                                       .assign(frequency=f) for f in ("ME", "YE")], ignore_index=True)
                for table, frame in {
                    "orders": pd.DataFrame([o.record() for o in output.book.orders.values()]),
                    "fills": pd.DataFrame(output.book.fills), "events": pd.DataFrame(output.book.events),
                    "parents": output.parents, "daily_accounts": output.daily.reset_index().assign(
                        daily_reference=reference.nav.to_numpy()), "daily_weights": output.holdings,
                    "intraday_accounts": output.intraday, "corporate_actions": pd.DataFrame(output.book.actions),
                    "period_returns": p_returns,
                }.items():
                    exports[table].append(frame.assign(**version))
            print(f"{mode}: completed strategy {model}", flush=True)
    summary = pd.DataFrame(summaries)
    failures = pd.DataFrame(rejected, columns=["strategy", "algorithm", "mode", "reason"])
    failures.to_csv(OUT / "unavailable.csv", index=False)
    if summary.empty:
        raise RuntimeError("No execution experiments could run")
    summary.to_csv(OUT / "all_matching_modes.csv", index=False)
    primary = summary[summary["mode"].eq("base")]
    primary.to_csv(OUT / "matrix.csv", index=False)
    metrics = ["cumulative", "volatility", "max_drawdown", "sharpe", "execution_cost",
               "order_fill_rate", "parent_notional_fill", "implementation_shortfall",
               "opportunity_cost", "average_daily_tracking_gap", "commission"]
    primary.groupby("algorithm")[metrics].mean().rename(index=NAME).to_csv(OUT / "algorithm_summary.csv")
    pd.DataFrame(audits).to_csv(OUT / "independent_audit.csv", index=False)
    for name, parts in exports.items():
        write_frames(parts, OUT / f"{name}.csv")
    standard = standard_orders(tape, days, case["benchmark_codes"], case["benchmark_notional"],
                               params, engine.execution)
    standard.to_csv(OUT / "standard_orders.csv", index=False)
    keep = ["execution_cost", "parent_notional_fill", "implementation_shortfall", "opportunity_cost",
            "filled_slippage", "commission", "vwap_deviation", "parent_wait_minutes"]
    standard.groupby(["algorithm", "variant"])[keep].mean().reset_index().to_csv(
        OUT / "standard_sensitivity.csv", index=False)
    actual = json.loads((OUT / "minute_quality.json").read_text(encoding="utf-8"))
    run_info = {"config": options, "execution_costs": asdict(engine.execution),
                "minute_snapshot": actual, "primary_runs": len(primary), "all_runs": len(summary),
                "standard_runs": len(standard), "rebalances_by_strategy": {
                    k: len(v) for k, v in signals.items()}, "unavailable_runs": len(failures),
                "daily_reference": "same-window Phase 1 next-open engine",
                "phase1_manifest": json.loads(Path("results/experiment_manifest.json").read_text(encoding="utf-8"))["market_sha256"]}
    (OUT / "manifest.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_info
