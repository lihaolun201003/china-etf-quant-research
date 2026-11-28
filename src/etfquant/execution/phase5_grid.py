"""Run the frozen Phase 4 portfolio matrix and independently reconcile each replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import gzip
import json
import tempfile

import numpy as np
import pandas as pd

from ..metrics import summarize
from .phase4_grid import Case, NAMES, PORTFOLIOS, digest
from .phase4_grid_audit import audit
from .phase4_run import account_rows, records
from .phase5_data import FIRST, HALF_FIRST, LAST, OUT, prepare
from .phase5_sleeve import LongSleeve

PHASE4 = Path("results/phase4_grid/summary.csv")
FEES = {"F0": (0., 0), "F1": (1., 0), "F2": (1.5, 0), "F3": (2., 0),
        "F4": (1., 5), "F5": (1.5, 5), "F6": (2., 5)}
SCENARIOS = [(f, "base", 0) for f in FEES] + list(product(("F0", "F2"), ("optimistic", "conservative"), (0,)))
SCENARIOS += [("F2", "base", ticks) for ticks in (1, 2)]
BASELINE = ("F2", "base", 0)
CAPITAL = 100_000
TABLES = ("daily_accounts.csv.gz", "orders.csv.gz", "fills.csv.gz", "audit.csv",
          "annual_returns.csv", "monthly_returns.csv", "corporate_actions.csv")
ACTION_COLUMNS = ["experiment_id", "sleeve", "type", "date", "old_anchor", "new_anchor",
                  "split", "dividend", "shares", "credit"]


@dataclass(frozen=True)
class Task:
    window: str
    case: Case
    fee: str
    adverse_ticks: int
    origin: str

    @property
    def tag(self):
        return self.fee, self.case.mode, self.adverse_ticks


def freeze(out):
    phase4 = pd.read_csv(PHASE4, dtype={"etf_codes": str})
    picked = phase4.loc[phase4.scenario.eq("base-0-0") & phase4.net_profit.gt(0)].sort_values("experiment_id")
    if len(picked) != 70 or picked.parameter_id.duplicated().any():
        raise ValueError("Phase 4 selection must contain exactly 70 distinct winning base experiments")
    cols = ["experiment_id", "parameter_id", "portfolio", "etf_codes", "etf_names",
            "spacing", "qty", "weight", "net_profit", "cumulative_return", "final_asset"]
    path = out / "frozen_strategies.csv"
    picked[cols].to_csv(path, index=False, encoding="utf-8-sig")
    return picked, digest(path)


def windows(clocks, pinned):
    requested = {"A": (FIRST, LAST), "B": (FIRST, "2026-05-27"), "D": (HALF_FIRST, LAST)}
    requested.update({f"C{y}": (f"{y}-01-01", min(f"{y}-12-31", LAST)) for y in range(2022, 2027)})
    output = {}
    for key, (first, last) in requested.items():
        tape = pinned if key == "D" else clocks
        output[key] = {code: tuple(s for s in sessions if pd.Timestamp(first) <= s.date <= pd.Timestamp(last))
                       for code, sessions in tape.items()}
    return requested, output


def case_matrix(picked, periods):
    tasks = []
    for window in periods:
        for fee, mode, ticks in SCENARIOS:
            bps, minimum = FEES[fee]
            suffix = f"{window}-{fee}-{mode}-S{ticks}"
            for row in picked.itertuples(index=False):
                case = Case(f"{row.parameter_id}-{suffix}", row.parameter_id, row.portfolio, "grid",
                            row.weight, row.spacing, row.qty, mode, bps, minimum)
                tasks.append(Task(window, case, fee, ticks, row.experiment_id))
            if ticks == 0:
                for portfolio in "ABC":
                    case = Case(f"hold-{portfolio}-{suffix}", f"hold-{portfolio}", portfolio,
                                "direct_hold", 1., mode=mode, bps=bps, minimum=minimum)
                    tasks.append(Task(window, case, fee, ticks, ""))
                for portfolio, weight in picked[["portfolio", "weight"]].drop_duplicates().itertuples(index=False):
                    key = f"same-{portfolio}-{round(weight * 100)}"
                    case = Case(f"{key}-{suffix}", key, portfolio, "same_weight_hold", weight,
                                mode=mode, bps=bps, minimum=minimum)
                    tasks.append(Task(window, case, fee, ticks, ""))
                if fee == "F0" and mode == "base":
                    tasks.append(Task(window, Case(f"cash-{window}", "cash", "cash", "cash", 0.), fee, 0, ""))
    return tasks


def init(cfg, execution, replay, metadata):
    global CONFIG, EXECUTION, REPLAY, WINDOWS
    CONFIG, EXECUTION, REPLAY, WINDOWS = cfg, execution, replay, metadata


def metadata(requested, replay):
    from ..data import DB
    import duckdb

    with duckdb.connect(str(DB), read_only=True) as conn:
        days = pd.DatetimeIndex(conn.execute("SELECT date FROM sessions WHERE date BETWEEN ? AND ? ORDER BY date",
                                             [FIRST, LAST]).df().date)
    out = {}
    for key, (start, end) in requested.items():
        expected = days[(days >= start) & (days <= end)]
        sessions = next(iter(replay[key].values()))
        seen = pd.DatetimeIndex(s.date for s in sessions)
        status = "unavailable" if not len(seen) else ("complete" if expected.equals(seen) else "partial")
        out[key] = dict(requested_start=start, requested_end=end, expected_sessions=len(expected),
                        actual_start=str(seen[0].date()) if sessions else None,
                        actual_end=str(seen[-1].date()) if sessions else None, sessions=len(sessions),
                        data_status=status)
    return out


def returns_by_period(rows, nav, frequency, eid):
    values = rows.set_index("date")
    for label, group in values.groupby(values.index.to_period(frequency), sort=True):
        first_idx = nav.index.get_loc(group.index[0])
        last_idx = nav.index.get_loc(group.index[-1])
        start = nav.iloc[first_idx - 1] if first_idx else CAPITAL
        end = nav.iloc[last_idx]
        changes = group.asset / group.asset.cummax().clip(lower=start) - 1.
        deltas = {}
        for field in ("grid_profit_cumulative", "commission_cumulative", "dividend_income"):
            before = values[field].iloc[first_idx - 1] if first_idx else 0.
            deltas[field] = group[field].iloc[-1] - before
        yield dict(experiment_id=eid, period=str(label), start=group.index[0], end=group.index[-1],
                   start_asset=start, end_asset=end, period_return=end / start - 1.,
                   max_drawdown=changes.min(), grid_pair_profit=deltas["grid_profit_cumulative"],
                   commission=deltas["commission_cumulative"], dividend_income=deltas["dividend_income"])


def evaluate(task):
    case = task.case
    clocks = REPLAY[task.window]
    info = WINDOWS[task.window]
    codes = PORTFOLIOS[case.portfolio]
    row = {**asdict(case), **info, "experiment": task.window, "phase4_experiment_id": task.origin,
           "fee_scenario": task.fee, "adverse_ticks": task.adverse_ticks,
           "etf_codes": "+".join(codes), "etf_names": "+".join(NAMES[c] for c in codes) or "现金",
           "initial_cash": CAPITAL}
    if not info["sessions"]:
        return row, [], [], [], [], [], [], []
    sleeves = [
        LongSleeve(c, case, EXECUTION, CAPITAL / len(codes), CONFIG["grid"]["seed_collar_bps"],
                   task.adverse_ticks).run(clocks[c]) for c in codes]
    date_rows = account_rows(case, sleeves, clocks, CAPITAL)
    audits = [audit(s, clocks[s.code]) for s in sleeves]
    for i, day in enumerate(date_rows):
        for field in ("commission_cumulative", "dividend_income", "grid_profit_cumulative"):
            day[field] = sum(s.rows[i][field] for s in sleeves)
    daily = pd.DataFrame(date_rows)
    nav = daily.set_index("date").asset
    perf = summarize(SimpleNamespace(nav=nav, initial_cash=CAPITAL, trades=pd.DataFrame()))
    years_fraction = ((nav.index[-1] - nav.index[0]).days + 1) / 365.2425
    cagr = (nav.iloc[-1] / CAPITAL) ** (1 / years_fraction) - 1
    annual = list(returns_by_period(daily, nav, "Y", case.experiment_id))
    monthly = list(returns_by_period(daily, nav, "M", case.experiment_id))
    expected_years = WINDOWS
    for year in annual:
        details = expected_years.get("C" + year["period"])
        year["full_natural_year"] = (year["period"] not in ("2021", "2026") and details is not None
                                    and details["data_status"] == "complete"
                                    and str(year["start"].date()) == details["actual_start"]
                                    and str(year["end"].date()) == details["actual_end"])
    fills = list(records(sleeves, "fills"))
    orders = list(records(sleeves, "orders"))
    adjustments = [dict(experiment_id=case.experiment_id, sleeve=s.code, **a)
                   for s in sleeves for a in s.adjustments]
    final = date_rows[-1]
    audited = sum(a["audited_final_asset"] for a in audits) if codes else CAPITAL
    audited_cash = sum(a["audited_cash"] for a in audits) if codes else CAPITAL
    errors = sum(a["errors"] for a in audits)
    errors += int(abs(audited - final["asset"]) > 1e-6 or abs(audited_cash - final["cash"]) > 1e-6)
    checked = [dict(experiment_id=case.experiment_id, sleeve="portfolio", passed=errors == 0, errors=errors,
                    details=" | ".join(a["details"] for a in audits if a["details"]),
                    orders=len(orders), fills=len(fills), sessions=len(nav), audited_cash=audited_cash,
                    audited_shares=sum(a["audited_shares"] for a in audits), audited_final_asset=audited,
                    audited_fee=sum(a["audited_fee"] for a in audits),
                    audited_grid_pairs=sum(a["audited_grid_pairs"] for a in audits),
                    audited_grid_profit=sum(a["audited_grid_profit"] for a in audits),
                    audited_dividends=sum(a["audited_dividends"] for a in audits),
                    distribution_events=sum(a["distribution_events"] for a in audits),
                    max_cash_error=max((a["max_cash_error"] for a in audits), default=0.),
                    max_nav_error=max((a["max_nav_error"] for a in audits), default=0.))]
    checked += [dict(experiment_id=case.experiment_id, **a) for a in audits]
    row.update(
        final_asset=final["asset"], net_profit=final["asset"] - CAPITAL, cumulative_return=perf["cumulative"],
        annualized_return=cagr, max_drawdown=perf["max_drawdown"], drawdown_sessions=perf["max_drawdown_sessions"],
        sharpe=perf["sharpe"], calmar=cagr / -perf["max_drawdown"] if perf["max_drawdown"] < 0 else np.nan,
        yearly_returns=json.dumps({a["period"]: a["period_return"] for a in annual}),
        winning_years=sum(a["period_return"] > 0 for a in annual),
        losing_years=sum(a["period_return"] < 0 for a in annual),
        full_years=sum(a["full_natural_year"] for a in annual),
        full_winning_years=sum(a["full_natural_year"] and a["period_return"] > 0 for a in annual),
        worst_year_return=min(a["period_return"] for a in annual),
        profitable_month_ratio=sum(a["period_return"] > 0 for a in monthly) / len(monthly),
        buy_count=sum(f["side"] == 1 for f in fills), sell_count=sum(f["side"] == -1 for f in fills),
        fill_count=len(fills), grid_pair_count=sum(s.pair_count() for s in sleeves),
        grid_pair_profit=final["grid_profit_cumulative"], realized_pnl=final["realized_pnl"],
        unrealized_pnl=final["unrealized_pnl"], dividend_income=final["dividend_income"],
        commission=final["commission_cumulative"], turnover_amount=sum(f["price"] * f["qty"] for f in fills),
        minimum_cash=float(np.min(np.sum([s.cash_path for s in sleeves], axis=0))) if sleeves else CAPITAL,
        avg_cash_ratio=daily.cash_ratio.mean(), avg_position_ratio=daily.position_ratio.mean(),
        cash_shortage_count=sum(s.shortages["insufficient_cash"] for s in sleeves),
        sellable_shortage_count=sum(s.shortages["insufficient_sellable_or_t1"] for s in sleeves),
        sold_out_count=sum(s.sold_out_count() for s in sleeves),
        longest_buy_block_minutes=max((s.longest_block(clocks[s.code], 1) for s in sleeves), default=0) * 5,
        longest_sell_block_minutes=max((s.longest_block(clocks[s.code], -1) for s in sleeves), default=0) * 5,
        end_cash=final["cash"], end_etf_market_value=final["etf_market_value"],
        end_shares=sum((final[f"{c}_shares"] for c in codes)),
        audit_passed=errors == 0,
    )
    return row, date_rows, orders, fills, checked, annual, monthly, adjustments


def evaluate_checked(task):
    try:
        return evaluate(task)
    except Exception as error:
        raise RuntimeError(f"Replay failed for {task.case.experiment_id}") from error


def compare_exports(trades):
    keys = ["portfolio", "weight", "experiment", "fee_scenario", "mode"]
    direct = trades[trades.kind.eq("direct_hold")].set_index(keys[0:1] + keys[2:]).cumulative_return
    same = trades[trades.kind.eq("same_weight_hold")].set_index(keys).cumulative_return
    for key, refs, index_cols in (("direct_hold", direct, keys[0:1] + keys[2:]),
                                  ("same_weight_hold", same, keys)):
        trades[f"{key}_return"] = refs.reindex(pd.MultiIndex.from_frame(trades[index_cols])).to_numpy()
        trades[f"excess_vs_{key}"] = trades.cumulative_return - trades[f"{key}_return"]
    trades["excess_vs_cash"] = trades.cumulative_return
    selected = trades[trades.kind.eq("grid")]
    main = selected["fee_scenario"].eq("F2") & selected["mode"].eq("base") & selected.adverse_ticks.eq(0)
    continuous = selected[selected.experiment.eq("A")]
    ranked = selected[main & selected.experiment.eq("A")].sort_values(
        ["final_asset", "parameter_id"], ascending=[False, True]).copy()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    reproduction = selected[selected.experiment.eq("D")].copy()
    phase4 = pd.concat((pd.read_csv(PHASE4), pd.read_csv(PHASE4.with_name("fee_sensitivity.csv")),
                        pd.read_csv(PHASE4.with_name("matching_sensitivity.csv")))).drop_duplicates("experiment_id")
    lookup = phase4.set_index(["parameter_id", "bps", "minimum", "mode"])
    for field in ("final_asset", "net_profit", "fill_count", "grid_pair_count", "commission", "grid_pair_profit"):
        reference = lookup[field].reindex(pd.MultiIndex.from_frame(
            reproduction[["parameter_id", "bps", "minimum", "mode"]])).to_numpy()
        reproduction[f"phase4_{field}"] = np.where(reproduction.adverse_ticks.eq(0), reference, np.nan)
        reproduction[f"delta_{field}"] = reproduction[field] - reproduction[f"phase4_{field}"]
    for field in [f"delta_{f}" for f in ("final_asset", "net_profit", "fill_count", "grid_pair_count",
                                         "commission", "grid_pair_profit")]:
        known = reproduction[field].dropna()
        if not len(known) or not known.abs().le(1e-6).all():
            raise ValueError(f"Phase 4 reproduction difference in {field}")
    return {
        "summary_5y": ranked.sort_values("parameter_id").drop(columns="rank"),
        "ranking_5y": ranked,
        "historical_validation": selected[selected.experiment.eq("B")],
        "annual_independent_tests": selected[selected.experiment.str.startswith("C")],
        "phase4_reproduction": reproduction,
        "fee_sensitivity": continuous[continuous["mode"].eq("base") & continuous.adverse_ticks.eq(0)],
        "matching_sensitivity": continuous[continuous.fee_scenario.isin(["F0", "F2"]) & continuous.adverse_ticks.eq(0)],
        "slippage_sensitivity": continuous[continuous.fee_scenario.eq("F2") & continuous["mode"].eq("base")],
        "benchmarks": trades[trades.kind.ne("grid")],
    }


def run(out, workers):
    cfg, execution, clocks, pinned, _, provenance = prepare(out)
    picked, frozen_hash = freeze(out)
    requested, replay = windows(clocks, pinned)
    info = metadata(requested, replay)
    tasks = case_matrix(picked, requested)
    rows, headers = [], set()
    with ExitStack() as stack:
        handles = {name: stack.enter_context(
            gzip.open(out / name, "wt", encoding="utf-8-sig", newline="", compresslevel=3) if name.endswith(".gz")
            else (out / name).open("w", encoding="utf-8-sig", newline="")) for name in TABLES}
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, initializer=init,
                                                           initargs=(cfg, execution, replay, info)))
            results = pool.map(evaluate_checked, tasks, chunksize=4)
        else:
            init(cfg, execution, replay, info)
            results = map(evaluate_checked, tasks)
        passed = 0
        for i, (row, *payload) in enumerate(results, 1):
            rows.append(row)
            if row.get("audit_passed") is False:
                raise ValueError(f"Independent audit failed: {payload[3]}")
            passed += int(row.get("audit_passed", False))
            for name, table in zip(TABLES, payload, strict=True):
                if table:
                    frame = pd.DataFrame(table)
                    if name == "corporate_actions.csv":
                        frame = frame.reindex(columns=ACTION_COLUMNS)
                    frame.to_csv(handles[name], index=False, header=name not in headers)
                    headers.add(name)
            if i % 500 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} scenarios recorded; {passed} audited accounts", flush=True)
        if "corporate_actions.csv" not in headers:
            handles["corporate_actions.csv"].write(",".join(ACTION_COLUMNS) + "\n")
    table = pd.DataFrame(rows)
    if table.experiment_id.duplicated().any():
        raise ValueError("Duplicate case ID")
    for name, export in compare_exports(table).items():
        export.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "windows": info, "frozen_count": len(picked), "frozen_sha256": frozen_hash, "phase4_summary_sha256": digest(PHASE4),
        "source": provenance, "data_quality_sha256": digest(out / "data_quality.json"),
        "data_hash_list_sha256": digest(out / "data_sha256.json"),
        "scenario_matrix": SCENARIOS, "fees": FEES, "primary": BASELINE,
        "formal_audit_count": passed, "scheduled_count": len(tasks), "unavailable_count": len(tasks) - passed,
        "audited_by_experiment": table[table.data_status.ne("unavailable")].groupby("experiment").size().to_dict(),
        "full_five_year_coverage": info["A"]["data_status"] == "complete",
        "annualization": "ACT/365.2425 with inclusive first trading day",
        "adverse_scenarios": "additional 1 or 2 quote ticks penetration, and adverse 1 or 2 tick execution price shift limited by order and observed prices",
        "actions": "entitlement by record-close shares, adjust anchor/band at ex-open and credit cash at pay-open",
        "phase4_seed_collar_bps": cfg["grid"]["seed_collar_bps"],
        "phase4_OMS_execution": asdict(execution),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".phase5-", dir=OUT.parent) as folder:
        stage = Path(folder)
        run(stage, args.workers)
        OUT.mkdir(exist_ok=True)
        for path in sorted(stage.iterdir(), key=lambda p: p.name == "manifest.json"):
            path.replace(OUT / path.name)


if __name__ == "__main__":
    main()
