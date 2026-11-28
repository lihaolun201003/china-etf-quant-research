"""Run, audit and export all Phase 4 scenarios."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from ..metrics import period_returns, summarize
from .phase4_grid import CONFIG, NAMES, OUT, PORTFOLIOS, Sleeve, cases, load
from .phase4_grid_audit import audit


def init_worker():
    global INPUTS
    INPUTS = load()


def account_rows(case, sleeves, clocks, capital):
    rows = []
    dates = [s.date for s in next(iter(clocks.values()))]
    for i, date in enumerate(dates):
        parts = {s.code: s.rows[i] for s in sleeves}
        cash = sum(p["cash"] for p in parts.values()) if parts else capital
        value = sum(p["market_value"] for p in parts.values())
        asset = cash + value
        row = dict(experiment_id=case.experiment_id, date=date, cash=cash, etf_market_value=value,
                   asset=asset, cash_ratio=cash / asset, position_ratio=value / asset,
                   realized_pnl=sum(p["realized"] for p in parts.values()),
                   unrealized_pnl=sum(p["unrealized"] for p in parts.values()), dividend_income=0.)
        for code in NAMES:
            part = parts.get(code, {})
            for field in ("cash", "shares", "sellable", "anchor", "market_value", "mark", "grid_generation"):
                row[f"{code}_{field}"] = part.get(field)
        rows.append(row)
    return rows


def records(sleeves, source):
    for sleeve in sleeves:
        rows = getattr(sleeve.book, source)
        if source == "orders":
            for order in rows.values():
                edge = sleeve.labels.get(order.order_id, (None, None))
                yield dict(experiment_id=sleeve.case.experiment_id, sleeve=sleeve.code, **order.record(),
                           grid_edge_low=edge[0], grid_edge_high=edge[1])
        else:
            for row in rows:
                yield dict(experiment_id=sleeve.case.experiment_id, sleeve=sleeve.code, **row)


def evaluate(case):
    from types import SimpleNamespace

    cfg, execution, clocks, _ = INPUTS
    capital = cfg["experiment"]["initial_cash"]
    codes = PORTFOLIOS[case.portfolio]
    collar = cfg["grid"]["seed_collar_bps"]
    sleeves = [Sleeve(c, case, execution, capital / len(codes), collar).run(clocks[c]) for c in codes]
    daily = account_rows(case, sleeves, clocks, capital)
    checks = [audit(s, clocks[s.code]) for s in sleeves]
    final = daily[-1]
    cash = sum(a["audited_cash"] for a in checks) if checks else capital
    value = sum(a["audited_final_asset"] for a in checks) if checks else capital
    combined_ok = (abs(cash - final["cash"]) < 1e-6 and abs(value - final["asset"]) < 1e-6
                   and len(daily) == len(next(iter(clocks.values()))))
    combined = dict(sleeve="portfolio", passed=combined_ok and all(a["passed"] for a in checks),
                    errors=sum(a["errors"] for a in checks) + int(not combined_ok),
                    details="; ".join(f'{a["sleeve"]}: {a["details"]}' for a in checks if a["details"]),
                    orders=sum(a["orders"] for a in checks), fills=sum(a["fills"] for a in checks),
                    sessions=len(daily), audited_cash=cash, audited_shares=sum(a["audited_shares"] for a in checks),
                    audited_final_asset=value, audited_fee=sum(a["audited_fee"] for a in checks),
                    audited_grid_pairs=sum(a["audited_grid_pairs"] for a in checks),
                    audited_grid_profit=sum(a["audited_grid_profit"] for a in checks),
                    max_cash_error=max((a["max_cash_error"] for a in checks), default=0.),
                    max_nav_error=max((a["max_nav_error"] for a in checks), default=0.))
    nav = pd.Series([d["asset"] for d in daily], index=pd.DatetimeIndex(d["date"] for d in daily))
    model = SimpleNamespace(nav=nav, initial_cash=capital, trades=pd.DataFrame())
    perf = summarize(model)
    fills = list(records(sleeves, "fills"))
    fill_counts = Counter(f["side"] for f in fills)
    orders = list(records(sleeves, "orders"))
    completed = Counter(o["side"] for o in orders if o["status"] == "filled")
    final_shares = {c: final[f"{c}_shares"] for c in codes}
    share_path = np.array([s.share_path for s in sleeves])
    initialized = np.logical_or.accumulate(share_path > 0, axis=1).all(axis=0) if sleeves else []
    row = {**asdict(case), "scenario": case.scenario, "etf_codes": "+".join(codes),
           "etf_names": "+".join(NAMES[c] for c in codes) or "现金",
           "initial_cash": capital, "final_asset": final["asset"], "net_profit": final["asset"] - capital,
           "cumulative_return": perf["cumulative"], "annualized_return": perf["cagr"],
           "max_drawdown": perf["max_drawdown"], "sharpe": perf["sharpe"],
           "buy_count": fill_counts[1], "sell_count": fill_counts[-1], "fill_count": len(fills),
           "fully_filled_buy_orders": completed[1], "fully_filled_sell_orders": completed[-1],
           "partial_fill_count": sum(e["status"] == "partial" for s in sleeves for e in s.book.events),
           "grid_pair_count": sum(s.pair_count() for s in sleeves),
           "grid_pair_profit": sum(s.pairs.profit for s in sleeves),
           "grid_pair_gross_profit": sum(s.pairs.gross_profit for s in sleeves),
           "realized_pnl": final["realized_pnl"], "unrealized_pnl": final["unrealized_pnl"],
           "dividend_income": final["dividend_income"], "commission": sum(f["commission"] for f in fills),
           "turnover_amount": sum(f["price"] * f["qty"] for f in fills),
           "minimum_cash": float(np.min(np.sum([s.cash_path for s in sleeves], axis=0))) if sleeves else capital,
           "avg_cash_ratio": sum(d["cash_ratio"] for d in daily) / len(daily),
           "avg_position_ratio": sum(d["position_ratio"] for d in daily) / len(daily),
           "cash_shortage_count": sum(s.shortages["insufficient_cash"] for s in sleeves),
           "sellable_shortage_count": sum(s.shortages["insufficient_sellable_or_t1"] for s in sleeves),
           "outside_band_count": sum(s.shortages["outside_exchange_band"] for s in sleeves),
           "cash_zero": any(s.cash_zero for s in sleeves),
           "sold_out": any(s.sold_out for s in sleeves),
           "etf_positions_all_zero": bool(sleeves) and bool(np.any(initialized & (share_path.sum(axis=0) == 0))),
           "end_cash": final["cash"], "end_shares": sum(final_shares.values()),
           "end_shares_by_etf": json.dumps(final_shares),
           "end_etf_market_value": final["etf_market_value"],
           "actual_initial_weight": sum(s.seed_gross for s in sleeves) / capital,
           "audit_passed": combined["passed"]}
    monthly = [dict(experiment_id=case.experiment_id, month=f"{date:%Y-%m}", period_return=ret)
               for date, ret in period_returns(model, "ME").items()]
    checked = [dict(experiment_id=case.experiment_id, **a) for a in (combined, *checks)]
    return row, daily, monthly, orders, fills, checked


def evaluate_checked(case):
    try:
        return evaluate(case)
    except Exception as error:
        raise RuntimeError(f"Experiment {case.experiment_id}") from error


def save_results(cfg, execution, source, workers):
    benchmarks, grids = cases(cfg)
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".phase4-", dir=OUT.parent) as path:
        stage = Path(path)
        files = ("daily_accounts.csv", "monthly_returns.csv", "orders.csv.gz", "fills.csv.gz", "audit.csv")
        rows, headers, failed = [], set(), []
        with ExitStack() as stack:
            handles = {
                f: stack.enter_context(gzip.open(stage / f, "wt", compresslevel=4, encoding="utf-8-sig",
                                                 newline="") if f.endswith(".gz") else
                                       (stage / f).open("w", encoding="utf-8-sig", newline=""))
                for f in files}
            all_cases = benchmarks + grids
            if workers > 1:
                pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, initializer=init_worker))
                results = pool.map(evaluate_checked, all_cases, chunksize=3)
            else:
                init_worker()
                results = map(evaluate_checked, all_cases)
            for i, (row, *tables) in enumerate(results, 1):
                rows.append(row)
                if not row["audit_passed"]:
                    failed.extend(x for x in tables[-1] if not x["passed"])
                for filename, table in zip(files, tables, strict=True):
                    if table:
                        pd.DataFrame(table).to_csv(handles[filename], index=False, header=filename not in headers)
                        headers.add(filename)
                if i % 100 == 0 or i == len(all_cases):
                    print(f"{i}/{len(all_cases)} audited, {len(failed)} failures", flush=True)

        if failed:
            raise ValueError(f"Independent audit failed: {failed[:8]}")
        table = pd.DataFrame(rows)
        if table.experiment_id.duplicated().any() or len(rows) != len(all_cases):
            raise ValueError("Incomplete experiment matrix")
        holds = table[table.kind.eq("direct_hold")].set_index(["portfolio", "scenario"]).cumulative_return
        table["direct_hold_return"] = [holds.get((r.portfolio, r.scenario), 0.) for r in table.itertuples()]
        table["excess_vs_direct_hold"] = table.cumulative_return - table.direct_hold_return
        same_weight = table[table.kind.eq("same_weight_hold")].set_index(["portfolio", "weight"]).cumulative_return
        table["same_weight_hold_return"] = [same_weight.get((r.portfolio, r.weight), np.nan)
                                             if r.scenario == "base-0-0" else np.nan for r in table.itertuples()]
        table["excess_vs_same_weight_hold"] = table.cumulative_return - table.same_weight_hold_return
        grid = table[table.kind.eq("grid")]
        basic = grid[grid.scenario.eq("base-0-0")]
        ranking = basic.sort_values(["final_asset", "parameter_id"], ascending=[False, True]).copy()
        ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
        fee = grid[grid["mode"].eq("base")].copy()
        baseline_return = basic.set_index("parameter_id").cumulative_return
        sens = grid[grid.bps.eq(0)].copy()
        for df in (fee, sens):
            df["base_zero_fee_return"] = df.parameter_id.map(baseline_return)
            df["return_change_from_base_zero_fee"] = df.cumulative_return - df.base_zero_fee_return
        aggregate = basic.groupby(["portfolio", "etf_codes", "etf_names"]).agg(
            experiments=("experiment_id", "size"), profitable=("net_profit", lambda x: x.gt(1e-6).sum()),
            losing=("net_profit", lambda x: x.lt(-1e-6).sum()),
            mean_return=("cumulative_return", "mean"), median_return=("cumulative_return", "median"),
            best_asset=("final_asset", "max"), worst_asset=("final_asset", "min"),
            mean_max_drawdown=("max_drawdown", "mean"), average_fee=("commission", "mean"),
        ).reset_index()
        outputs = {"summary": basic, "ranking": ranking, "etf_summary": aggregate,
                   "fee_sensitivity": fee, "matching_sensitivity": sens, "benchmarks": table[table.kind.ne("grid")]}
        for name, df in outputs.items():
            df.to_csv(stage / f"{name}.csv", index=False, encoding="utf-8-sig")
        manifest = {"config": cfg, "base_execution": asdict(execution), "data": source,
                    "portfolios": PORTFOLIOS, "base_count": len(basic),
                    "fee_paid_count": int(grid.bps.gt(0).sum()),
                    "other_matching_count": int(grid["mode"].ne("base").sum()),
                    "benchmark_count": len(benchmarks),
                    "audit_portfolio_count": len(table), "audit_failures": len(failed),
                    "time_zone": "Asia/Shanghai", "quote_eligibility": "submitted_at <= bar_start",
                    "intrabar_policy": "skip both eligible sides for the ETF on an ambiguous bar",
                    "capital_policy": "equal isolated sleeves, no transfers",
                    "fee_policy": "accumulate per submitted order, charge increment on each fill",
                    "cash_shortage_policy": "count transitions into a blocked next buy, including any sleeve",
                    "corporate_actions": {"effective_events": [], "excluded_announcement": {
                        "code": "510050", "published": "2026-11-25", "record_date": "2026-12-01",
                        "ex_date": "2026-12-02", "payment_date": "2026-12-07", "cash_per_share": .052,
                        "source": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-11-25/510050_20261125_6HA6.pdf"}}}
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        OUT.mkdir(exist_ok=True)
        for f in stage.iterdir():
            os.replace(f, OUT / f.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg, execution, _, source = load()
    save_results(cfg, execution, source, args.workers)


if __name__ == "__main__":
    main()
