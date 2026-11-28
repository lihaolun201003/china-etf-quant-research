"""Offline Phase 7 capital, commission and liquidity replay for 510050."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import replace
import gzip
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..metrics import period_returns, summarize
from .phase4_grid import Case, digest
from .phase4_grid_audit import audit
from .phase4_run import records
from .phase5_data import ACTIONS, HALF_FIRST, LAST, check_actions, inputs
from .phase5_multiscale import CODE, COMP_FIELDS, RAW, build_sessions, from_pinned, native, reconcile
from .phase5_sleeve import LongSleeve


OUT = Path("results/phase7_capital_scaling")
PHASE4 = Path("results/phase4_grid/fee_sensitivity.csv")
PHASE5 = Path("results/phase5_grid_multiscale/summary.csv")
YEAR_FIRST = "2025-11-28"
CAPITALS = (5000, 10000, 50000, 100000, 500000, 1000000, 5000000, 10000000)
LARGE = CAPITALS[-3:]
BASE_FEE = (1.5, 0)
FEES = ((0, 0), (1, 0), BASE_FEE, (2, 0), (1.5, 0.1), (1.5, 1), (1.5, 5))
CAPS = (0.001, 0.005, 0.01, 0.05)
TICKS = (0, 1, 3)
STRATEGIES = ("fixed", "scaled", "hold_100", "hold_20", "cash")
LABELS = ("half_5m", "half_15m", "half_30m", "half_60m", "year_30m", "year_60m")


def init_worker(datasets, execution, collar):
    global INPUTS
    INPUTS = datasets, execution, collar


def load_sources():
    cfg, execution, clocks, versions, calendar, daily, _ = inputs()
    full_days = calendar[calendar >= YEAR_FIRST]
    half_days = full_days[full_days >= HALF_FIRST]
    actions = check_actions(daily, set(full_days))
    daily = daily.loc[CODE]
    pinned = clocks[CODE]
    frames = {m: native(m) for m in (5, 15, 30, 60)}
    base = from_pinned(pinned).set_index("end")
    data = {"half_5m": pinned}
    for minutes, frame in frames.items():
        year_available = minutes in (30, 60)
        expected = full_days if year_available else half_days
        _, valid = reconcile(frame, minutes, calendar, daily)
        if list(valid) != list(expected):
            raise ValueError(f"Incomplete source coverage for {minutes}m")
        if minutes == 5:
            pd.testing.assert_frame_equal(frame.set_index("end")[COMP_FIELDS], base[COMP_FIELDS],
                                          check_dtype=False)
            continue
        for period, dates in (("half", half_days), ("year", full_days)) if year_available else (("half", half_days),):
            data[f"{period}_{minutes}m"] = build_sessions(frame, dates, minutes, daily, actions, pinned[0].rule)
    for label, sessions in data.items():
        expected = half_days if label.startswith("half") else full_days
        if [s.date for s in sessions] != list(expected) or any(s.rule.t0 for s in sessions):
            raise ValueError(f"Unexpected dates or settlement rule in {label}")
    return data, execution, cfg["grid"]["seed_collar_bps"], versions


def cash_replay(sessions, capital):
    rows = []
    cash = float(capital)
    for session in sessions:
        rows.append(dict(date=session.date, cash=cash, shares=0., mark=session.bars[-1].close,
                         market_value=0., sellable=0., anchor=None, grid_generation=0, realized=0.,
                         unrealized=0., commission_cumulative=0., dividend_income=0.,
                         grid_profit_cumulative=0.))
    errors = sum(row["date"] != session.date or row["cash"] != capital or any(
                 row[k] for k in ("shares", "market_value", "sellable", "realized", "unrealized",
                                  "commission_cumulative", "dividend_income", "grid_profit_cumulative"))
                 for session, row in zip(sessions, rows, strict=True))
    return rows, dict(sleeve=CODE, passed=not errors, errors=errors,
                      details="cash_only_ledger" if errors else "", orders=0, fills=0,
                      sessions=len(sessions), audited_cash=capital, audited_shares=0,
                      audited_final_asset=capital, audited_fee=0., audited_grid_pairs=0,
                      audited_grid_profit=0., audited_dividends=0., distribution_events=0,
                      max_cash_error=0., max_nav_error=0.)


def evaluate(spec):
    label, capital, strategy, (bps, minimum), cap, ticks = spec
    datasets, execution, collar = INPUTS
    sessions = datasets[label]
    first, last = sessions[0].date, sessions[-1].date
    is_grid = strategy in STRATEGIES[:2]
    qty = {"fixed": 2000, "scaled": capital // 50}.get(strategy, 0)
    weight = {"hold_100": 1., "cash": 0.}.get(strategy, .2)
    eid = f"{label}-{capital}-{strategy}-{bps:g}-{minimum:g}-{cap or 'base'}-{ticks}"
    case = Case(eid, "A-10-2000-20" if is_grid else strategy, "A", strategy,
                weight, .01 if is_grid else 0., qty, "base", bps, minimum)
    # Keep base price eligibility and use the requested cap as effective participation.
    # The unchanged Matcher multiplies participation by its base liquidity factor (.65).
    if cap is not None:
        execution = replace(execution, participation=cap / .65)
    effective = execution.participation * .65
    if strategy == "cash":
        snapshots, checked = cash_replay(sessions, capital)
        orders, fills, events = [], [], []
        shortages, grid_pairs, grid_profit, min_cash, seed_value = Counter(), 0, 0., capital, 0.
    else:
        sleeve = LongSleeve(CODE, case, execution, capital, collar, ticks).run(sessions)
        checked = audit(sleeve, sessions)
        snapshots = sleeve.rows
        orders = list(records([sleeve], "orders"))
        fills = list(records([sleeve], "fills"))
        events = list(records([sleeve], "events"))
        shortages, grid_pairs = sleeve.shortages, sleeve.pair_count()
        grid_profit, min_cash, seed_value = sleeve.pairs.profit, sleeve.cash_floor, sleeve.seed_gross

    paired_equivalent_grids = sum(sleeve.pairs.volume.values()) / qty if is_grid else 0.
    volumes = {b.end: b.volume for s in sessions for b in s.bars} if fills else {}
    by_bar = Counter()
    actual_participation = 0.
    for f in fills:
        at = f["at"]
        f["bar_volume"] = volumes[at]
        f["bar_participation"] = f["qty"] / volumes[at]
        by_bar[at] += f["qty"]
        actual_participation = max(actual_participation, f["bar_participation"])
    one_fill = len(by_bar) == len(fills)
    breaches = sum(shares > (cap if cap is not None else effective) * volumes[at] + 1e-6
                   for at, shares in by_bar.items())
    checked.update(one_fill_per_bar=one_fill, volume_cap_violations=breaches)
    if not checked["passed"] or not one_fill or breaches:
        raise ValueError(f"{eid} failed audit: {checked}")

    daily = [dict(experiment_id=eid, asset=d["cash"] + d["market_value"], **d) for d in snapshots]
    nav = pd.Series([d["asset"] for d in daily], index=pd.DatetimeIndex(d["date"] for d in daily))
    model = SimpleNamespace(nav=nav, initial_cash=capital, trades=pd.DataFrame())
    metrics = summarize(model)
    monthly = [dict(experiment_id=eid, month=f"{date:%Y-%m}", period_return=ret)
               for date, ret in period_returns(model, "ME").items()]
    scoped = [o for o in orders if not is_grid or o["parent_id"] != "seed"]
    filled = sum(o["filled"] > 0 for o in scoped)
    full = sum(o["status"] == "filled" for o in scoped)
    accepted = sum(o["status"] != "rejected" for o in scoped)
    partial_events = sum(e["status"] == "partial" and (not is_grid or e["parent_id"] != "seed") for e in events)
    requested = sum(o["qty"] for o in scoped)
    executed = sum(o["filled"] for o in scoped)
    # Use the calendar-day convention of Phase 5, with the inclusive endpoints.
    years = ((last - first).days + 1) / 365.2425
    final = snapshots[-1]
    result = dict(experiment_id=eid, dataset=label, window=label.split("_")[0],
                  minutes=sessions[0].bars[0].minutes, start=first, end=last, sessions=len(sessions),
                  strategy=strategy, initial_cash=capital, initial_weight=weight,
                  realized_seed_weight=seed_value / capital, spacing=case.spacing, qty=qty,
                  bps=bps, minimum=minimum, matching="base",
                  volume_cap=cap, effective_volume_cap=effective, adverse_ticks=ticks,
                  final_asset=nav.iloc[-1], net_profit=nav.iloc[-1] - capital,
                  cumulative_return=metrics["cumulative"], annualized_return=(nav.iloc[-1] / capital) ** (1 / years) - 1,
                  max_drawdown=metrics["max_drawdown"], sharpe=metrics["sharpe"],
                  grid_pairs=grid_pairs, paired_equivalent_grids=paired_equivalent_grids, grid_profit=grid_profit,
                  realized_pnl=final["realized"], unrealized_pnl=final["unrealized"],
                  dividend_income=final["dividend_income"], commission=final["commission_cumulative"],
                  fill_count=len(fills), turnover_amount=sum(f["price"] * f["qty"] for f in fills),
                  average_grid_profit=grid_profit / paired_equivalent_grids if paired_equivalent_grids else None,
                  submitted_orders=len(scoped), accepted_orders=accepted, filled_orders=filled,
                  wholly_unfilled_orders=len(scoped) - filled, accepted_unfilled_orders=accepted - filled,
                  partial_orders=filled - full, fully_filled_orders=full, partial_fill_events=partial_events,
                  order_fill_rate=filled / len(scoped) if scoped else None,
                  accepted_order_fill_rate=filled / accepted if accepted else None,
                  order_full_fill_rate=full / len(scoped) if scoped else None,
                  partial_fill_ratio=(filled - full) / filled if filled else None,
                  requested_shares=requested, filled_shares=executed,
                  quantity_fill_rate=executed / requested if requested else None,
                  highest_fill_participation=actual_participation,
                  average_capital_utilization=sum(d["market_value"] / d["asset"] for d in daily) / len(daily),
                  minimum_cash=min_cash, minimum_free_cash=min(
                      (e["cash"] - e["frozen_cash"] for e in events), default=capital),
                  peak_frozen_cash=max((e["frozen_cash"] for e in events), default=0.),
                  peak_frozen_shares=max((e["frozen_shares"] for e in events), default=0.),
                  cash_shortage_count=shortages["insufficient_cash"],
                  sellable_shortage_count=shortages["insufficient_sellable_or_t1"],
                  end_cash=final["cash"], end_shares=final["shares"], end_market_value=final["market_value"])
    return result, daily, monthly, orders, fills, events, dict(experiment_id=eid, **checked)


def specifications():
    for label, capital in product(LABELS, CAPITALS):
        for strategy, fee in product(STRATEGIES, FEES):
            yield label, capital, strategy, fee, None, 0
        if capital in LARGE:
            for strategy, cap, ticks in product(STRATEGIES[:2], CAPS, TICKS):
                yield label, capital, strategy, BASE_FEE, cap, ticks


def reproduce(baseline):
    archives = pd.read_csv(PHASE5).query("parameter_id == 'A-10-2000-20'").set_index("experiment")
    old4 = pd.read_csv(PHASE4).query("parameter_id == 'A-10-2000-20' and bps == 1.5 and minimum == 0").iloc[0]
    rename = dict(zip(LABELS, ("half_5m", "half_aggregate_15m", "half_aggregate_30m",
                               "half_aggregate_60m", "extended_native_30m", "extended_native_60m"), strict=True))
    checks = []
    fields = dict(final_asset="final_asset", max_drawdown="max_drawdown", fill_count="fills",
                  grid_pairs="grid_pairs", grid_profit="grid_profit", commission="commission",
                  end_shares="end_shares", end_cash="end_cash", dividend_income="dividend")
    for row in baseline.query("initial_cash == 100000").itertuples():
        archive = archives.loc[rename[row.dataset]]
        for new, old in fields.items():
            checks.append(dict(experiment_id=row.experiment_id, prior="phase5_multiscale", metric=new,
                               actual=getattr(row, new), archived=archive[old]))
        if row.dataset == "half_5m":
            for metric in ("final_asset", "commission", "fill_count", "max_drawdown"):
                checks.append(dict(experiment_id=row.experiment_id, prior="phase4", metric=metric,
                                   actual=getattr(row, metric), archived=old4[metric]))
    result = pd.DataFrame(checks)
    result["absolute_error"] = (result.actual - result.archived).abs()
    if len(result) != 116 or not result.absolute_error.le(1e-6).all():
        raise ValueError("100,000 yuan base case failed historical reproduction")
    return result


def run(workers):
    datasets, execution, collar, versions = load_sources()
    args = datasets, execution, collar
    specs = list(specifications())
    OUT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".phase7-", dir=OUT.parent) as temporary:
        stage = Path(temporary)
        summary, audits, writers = [], [], {}
        with ExitStack() as stack:
            paths = ("daily_accounts.csv.gz", "monthly_returns.csv", "orders.csv.gz", "fills.csv.gz",
                     "order_events.csv.gz")
            handles = {p: stack.enter_context(gzip.open(stage / p, "wt", compresslevel=3, encoding="utf-8", newline="")
                                             if p.endswith(".gz") else
                                             (stage / p).open("w", encoding="utf-8", newline="")) for p in paths}
            if workers == 1:
                init_worker(*args)
                results = map(evaluate, specs)
            else:
                pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=args))
                results = pool.map(evaluate, specs, chunksize=2)
            for i, (row, *payload, checked) in enumerate(results, 1):
                summary.append(row)
                audits.append(checked)
                for name, rows in zip(paths, payload, strict=True):
                    if rows:
                        if name not in writers:
                            writers[name] = csv.DictWriter(handles[name], fieldnames=rows[0].keys())
                            writers[name].writeheader()
                        writers[name].writerows(rows)
                if i % 100 == 0 or i == len(specs):
                    print(f"{i}/{len(specs)} independent accounts replayed and audited", flush=True)

        all_rows = pd.DataFrame(summary)
        keys = ["dataset", "initial_cash", "bps", "minimum"]
        hold = all_rows[all_rows.strategy.eq("hold_20")].set_index(keys).cumulative_return
        all_rows["same_weight_hold_return"] = hold.reindex(pd.MultiIndex.from_frame(all_rows[keys])).to_numpy()
        all_rows["excess_vs_same_weight_hold"] = all_rows.cumulative_return - all_rows.same_weight_hold_return
        if all_rows.excess_vs_same_weight_hold.isna().any() or not all_rows.experiment_id.is_unique:
            raise ValueError("Missing comparison benchmark or duplicate experiment id")
        grid = all_rows[all_rows.strategy.isin(STRATEGIES[:2])]
        fee_rows = grid[grid.volume_cap.isna()]
        baseline = fee_rows.query("bps == 1.5 and minimum == 0")
        liquidity = grid[grid.initial_cash.isin(LARGE) & grid.bps.eq(1.5) & grid.minimum.eq(0)]
        frames = {"summary": all_rows, "fixed_quantity": baseline[baseline.strategy.eq("fixed")],
                  "scaled_quantity": baseline[baseline.strategy.eq("scaled")], "fee_sensitivity": fee_rows,
                  "liquidity_sensitivity": liquidity, "benchmarks": all_rows[~all_rows.strategy.isin(STRATEGIES[:2])],
                  "audit": pd.DataFrame(audits), "baseline_reproduction": reproduce(baseline)}
        for name, frame in frames.items():
            frame.to_csv(stage / f"{name}.csv", index=False)
        code_dir = Path(__file__).resolve().parent.relative_to(Path.cwd())
        sources = [ACTIONS, PHASE4, PHASE5, Path("uv.lock")]
        sources += [code_dir / f"{name}.py" for name in ("phase7_capital_scaling", "phase4_grid",
                    "phase4_grid_audit", "phase5_sleeve", "phase5_multiscale", "phase5_data", "matching", "oms")]
        sources += [path for path in sorted(RAW.glob("qq_*.raw"))
                    if path.name.split("_")[1] in {"5", "15", "30", "60"}]
        manifest = dict(code=CODE, accounts=len(all_rows), strategy_accounts=len(grid), benchmark_accounts=len(frames["benchmarks"]),
                        audited_accounts=len(audits), fills=int(all_rows.fill_count.sum()),
                        parameters=dict(capitals=CAPITALS, spacing=.01, fixed_qty=2000, initial_grid_weight=.2,
                                        baseline_cap=execution.participation * .65, seed_collar_bps=collar,
                                        fees=FEES, caps=CAPS, adverse_ticks=TICKS, lot=execution.lot),
                        coverage={label: dict(start=str(s[0].date.date()), end=str(s[-1].date.date()),
                                              days=len(s), bars=sum(len(d.bars) for d in s))
                                  for label, s in datasets.items()},
                        pinned=versions, source_files={p.as_posix(): digest(p) for p in sources},
                        output_files={p.name: digest(p) for p in sorted(stage.iterdir())})
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        OUT.mkdir(exist_ok=True)
        for file in sorted(stage.iterdir(), key=lambda p: (p.name == "manifest.json", p.name)):
            file.replace(OUT / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
