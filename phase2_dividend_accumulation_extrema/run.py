"""Build the experiment matrix and write the daily ETF research tables."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
import pandas as pd

from .audit import audit_portfolio
from .design import strategy_cases
from .engine import prepare_market, run_portfolio
from .extrema import build_signals, evaluate_signals
from .market import load_dividends, load_market

HERE = Path(__file__).resolve().parent
BASE = ("cash", "A0", "A1", "A2", "A3", "A4", "A5", "dca-12", "static-grid")
CORE = BASE + ("B-core", "B80-P0", "B80-P100", "D3", "D5", "D6", "D7", "D8",
               "D-all-assets", "static-D", "E1", "E3", "E5", "E8", "static-E3")
G_CASES = ("cash", "dca-12", "A0", "A1", "A4", "A5", "B-core", "D6", "E3", "E5",
           "static-grid", "static-B80", "static-D", "static-E3", "static-E5")
SELECT = {
    "B": ("B80-P0", "B80-P25", "B-core", "B80-P75", "B80-P100", "B60-P0", "B60-P25",
          "B60-P50", "B60-P75", "B60-P100", "B80-P50-monthly", "B80-P50-compound"),
    "D": ("D3", "D5", "D6", "D7", "D8", "D3-time120", "D5-target15", "D6-time120",
          "D6-score_60", "D6-score_80"),
    "E": tuple(f"E{i}" for i in range(1, 11)) + ("E3-no-profit", "E3-position", "E5-bottom-profit"),
}
_MARKETS = {}


@dataclass(frozen=True)
class Task:
    symbol: str
    case: object
    group: str
    period: str
    start: pd.Timestamp
    end: pd.Timestamp
    detail: str = ""


def initialize(markets):
    global _MARKETS
    _MARKETS = markets


def load_inputs(settings):
    markets, provenance = {}, {}
    for symbol in settings["research"]["symbols"]:
        daily = load_market(symbol).loc[:settings["research"]["end"]]
        div = load_dividends(symbol)
        signals, score = build_signals(daily)
        signals["always"] = True
        fast = daily.signal_close.rolling(5).mean()
        slow = daily.signal_close.rolling(20).mean()
        signals["exit_ma_bearish"] = fast.lt(slow) & fast.shift().ge(slow.shift())
        markets[symbol] = (prepare_market(daily, div), daily, signals, score)
        provenance[symbol] = {
            "first": daily.index[0].date().isoformat(), "last": daily.index[-1].date().isoformat(),
            "sessions": len(daily), "distributions_on_sample": int(div.ex_date.isin(daily.index).sum()),
            "market_sha256": sha256(pd.util.hash_pandas_object(daily, index=True).to_numpy().tobytes()).hexdigest(),
        }
    return markets, provenance


def task_key(task):
    cfg = task.case.config
    return (f"{task.group}/{task.period}/{task.symbol}/{task.case.name}/"
            f"{cfg.capital:g}-{cfg.monthly:g}-{cfg.fee_bps:g}-{cfg.min_fee:g}-{cfg.slippage_ticks}")


def replay(task):
    prepared, daily, signals, score = _MARKETS[task.symbol]
    wanted = task.case
    cfg = replace(wanted.config, fund=task.symbol)
    result = run_portfolio(
        prepared, cfg, task.start, task.end, trigger=signals[wanted.signal], score=score,
        reversal=signals["exit_ma_bearish"], details=bool(task.detail),
    )
    selection = daily.loc[task.start:task.end]
    if not len(selection):
        raise ValueError(f"{task_key(task)}: empty trading interval")
    row = {
        "experiment_id": task_key(task), "symbol": task.symbol, "frequency": "daily", "group": task.group,
        "period": task.period, "start": selection.index[0], "end": selection.index[-1],
        "sessions": len(selection), "strategy": wanted.name, "family": wanted.family, "arm": wanted.arm,
        "signal": wanted.signal, "matched_static": wanted.static_control,
        **asdict(cfg), **result.summary,
    }
    row.update(zip(("grid_weight_cash", "long_weight_cash", "bottom_weight_cash"), cfg.allocation))
    row.pop("allocation")
    if not np.isfinite(row["audit_error"]) or row["audit_error"] > 5e-6:
        raise AssertionError(f"{row['experiment_id']}: ledger error {row['audit_error']}")
    details = None
    if task.detail:
        summary = result.ledger.copy()
        if "date" not in summary:
            summary = summary.rename_axis("date").reset_index()
        summary["date"] = pd.to_datetime(summary["date"])
        summary.insert(0, "experiment_id", row["experiment_id"])
        if task.detail == "archive":
            audit = dict(experiment_id=row["experiment_id"], **audit_portfolio(result))
            # Export simulated balances and executions. The source tape stays local.
            summary = summary.drop(columns=["open", "close", "previous_reference", "lower", "upper"])
            trades = result.trades.drop(columns=["open"]).assign(experiment_id=row["experiment_id"])
            details = (summary, trades, result.transfers.assign(experiment_id=row["experiment_id"]),
                       result.events.assign(experiment_id=row["experiment_id"]), pd.DataFrame([audit]))
        else:
            details = summary[["date", "daily_return"]]
    return row, details


def tasks_for(names, cases, symbols, group, period, start, end, details=()):
    return [Task(symbol, cases[name], group, period, pd.Timestamp(start), pd.Timestamp(end),
                 "archive" if name in details else "")
            for symbol in symbols for name in names]


def with_controls(names, cases):
    return tuple(dict.fromkeys((*names, *(cases[name].static_control for name in names
                                         if cases[name].static_control))))


def calendar(markets):
    all_dates = [data[1].index for data in markets.values()]
    return all_dates[0].intersection(all_dates[1]).sort_values()


def historical_batches(cases, markets, settings):
    dates = calendar(markets)
    start, end = dates[0], dates[-1]
    symbols = tuple(markets)
    available = set(settings["ledger"]["cases"])
    batches = {}
    for years in settings["research"]["years"]:
        cutoff = end - pd.DateOffset(years=years) + pd.Timedelta(days=1)
        # Matched static controls need the same executions on the same dates.
        names = tuple(cases) if years == 10 else with_controls(CORE, cases)
        batches[("history", f"{years}y")] = tasks_for(
            names, cases, symbols, "history", f"{years}y", cutoff, end,
            available if settings["ledger"]["period"] == f"{years}y" else (),
        )
    batches[("history", "common_max")] = tasks_for(with_controls(CORE, cases), cases, symbols, "history",
                                                  "common_max", start, end)
    for symbol, (_, daily, _, _) in markets.items():
        batches[("history", f"listed_{symbol}")] = tasks_for(
            with_controls(BASE, cases), cases, (symbol,), "history", f"listed_{symbol}", daily.index[0], end,
        )
    # Same external cash schedule for every strategy within an amount/capital cohort.
    first = end - pd.DateOffset(years=10) + pd.Timedelta(days=1)
    batches[("capital", "10y")] = [
        Task(symbol, replace(case, config=replace(case.config, capital=amount, monthly=monthly)),
             "capital", "10y", first, end,
             "archive" if amount == 5000 and monthly > 0 and name in ("A1", "E3") else "")
        for symbol in symbols for name in G_CASES for case in (cases[name],)
        for amount in settings["capital"]["initial"] for monthly in settings["capital"]["monthly"]
    ]
    # Cost scenarios are also run at the small-size target.
    cost_scenarios = [(1.5, 0., 0), *settings["cost"]["scenarios"]]
    batches[("cost", "5y")] = [
        Task(symbol, replace(case, config=replace(case.config, capital=amount, fee_bps=bps,
                                                   min_fee=minimum, slippage_ticks=ticks)),
             "cost", "5y", end - pd.DateOffset(years=5) + pd.Timedelta(days=1), end)
        for symbol in symbols for name in with_controls(("A0", "A1", "A4", "A5", "B-core", "D6", "E3"), cases)
        for case in (cases[name],) for amount in (5000, settings["research"]["initial"])
        for bps, minimum, ticks in cost_scenarios
    ]
    for method in ("open", "range_skip"):
        name = f"10y_{method}"
        batches[("daily_matching", name)] = [
            Task(symbol, replace(cases[case], config=replace(cases[case].config, grid_match=method)),
                 "daily_matching", name, first, end)
            for symbol in symbols
            for case in with_controls(("A0", "A4", "A5", "B-core", "E3"), cases)
        ]
    for year in (2013, 2015, 2018, 2020, 2021):
        a, b = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 4, 12, 31)
        batches[("start_date", str(year))] = tasks_for(
            with_controls(CORE, cases), cases, symbols, "start_date", str(year), a, b,
        )
    for year in range(dates[0].year + 1, settings["research"]["walk_last_full_test_year"] + 1):
        a, b = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
        batches[("calendar_year", str(year))] = tasks_for(
            with_controls(CORE, cases), cases, symbols, "calendar_year", str(year), a, b,
        )
    start = end - pd.DateOffset(years=10) + pd.Timedelta(days=1)
    batches[("regime", "10y")] = [
        Task(symbol, cases[name], "regime", "10y", start, end, "returns")
        for symbol in symbols for name in CORE
    ]
    return batches


def base_frame(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    shared = ["symbol", "group", "period", "start", "end", "initial_capital", "monthly",
              "fee_bps", "min_fee", "slippage_ticks"]
    if df.duplicated(shared + ["strategy"]).any():
        raise ValueError("Duplicate strategy inside a matched research cohort")
    indexed = df.set_index([*shared, "strategy"]).total_return
    hold = df[shared].assign(strategy="A0")
    static = df[shared].assign(strategy=df.matched_static)
    df["excess_vs_hold"] = df.total_return - indexed.reindex(pd.MultiIndex.from_frame(hold)).to_numpy()
    df["excess_vs_static"] = df.total_return - indexed.reindex(pd.MultiIndex.from_frame(static)).to_numpy()
    return df


def fit_candidates(candidates, training, validation):
    """Select on in-sample observations only, with a deterministic, bounded shortlist."""
    train = training.set_index("strategy")
    valid = validation.set_index("strategy")

    def quality(frame, name):
        candidate = frame.loc[name]
        return candidate["annualized_return"] + .35 * candidate["max_drawdown"]

    selected = {}
    for family, names in candidates.items():
        shortlisted = sorted(names, key=lambda name: (-quality(train, name), name))[:3]
        selected[family] = min(shortlisted, key=lambda name: (-quality(valid, name), name))
    return selected


def validation_windows(markets, settings):
    dates = calendar(markets)
    research = settings["research"]
    last = dates[-1]
    test_start = pd.Timestamp(last.year - research["holdout_years"] + 1, 1, 1)
    valid_start = pd.Timestamp(test_start.year - research["validation_years"], 1, 1)
    day = pd.Timedelta(days=1)
    folds = {
        "fixed_holdout": (dates[0], valid_start - day, valid_start, test_start - day, test_start, last),
    }
    for year in range(research["walk_first_test_year"], last.year + 1):
        test = pd.Timestamp(year, 1, 1)
        valid = pd.Timestamp(year - 1, 1, 1)
        train = pd.Timestamp(year - 1 - research["walk_train_years"], 1, 1)
        folds[f"walk_{year}"] = (train, valid - day, valid, test - day,
                                test, min(last, pd.Timestamp(year, 12, 31)))
    return folds


def validate(cases, markets, settings, play):
    symbols = tuple(markets)
    names = tuple(dict.fromkeys([*BASE, *(n for names in SELECT.values() for n in names)]))
    folds = validation_windows(markets, settings)
    pretest = []
    for label, (ta, tb, va, vb, _, _) in folds.items():
        pretest.extend(tasks_for(names, cases, symbols[:1], "train", label, ta, tb))
        pretest.extend(tasks_for(names, cases, symbols[:1], "validation", label, va, vb))
    progress = base_frame([row for row, _ in play(pretest)])
    selections, tests, all_frozen = [], [], []
    for label, (ta, tb, va, vb, xa, xb) in folds.items():
        subset = progress[progress.period.eq(label)]
        selected = fit_candidates(SELECT, subset[subset.group.eq("train")], subset[subset.group.eq("validation")])
        for family, name in selected.items():
            matched = subset[subset.strategy.eq(name)].set_index("group")
            selections.append(dict(
                fold=label, family=family, strategy=name, fit_symbol=symbols[0], train_start=ta,
                train_end=tb, validation_start=va, validation_end=vb, test_start=xa, test_end=xb,
                train_return=matched.loc["train", "annualized_return"],
                validation_return=matched.loc["validation", "annualized_return"],
            ))
        tests.extend(tasks_for(CORE, cases, symbols, "fixed_oos", label, xa, xb))
        additional = tuple(name for name in selected.values() if name not in CORE)
        tests.extend(tasks_for(additional, cases, symbols, "fixed_oos", label, xa, xb))
        controls = tuple(sorted({cases[name].static_control for name in (*CORE, *additional)}
                                - {"", *CORE, *additional}))
        tests.extend(tasks_for(controls, cases, symbols, "fixed_oos", label, xa, xb))
        if label == "fixed_holdout":
            all_frozen.extend(tasks_for(tuple(cases), cases, symbols, "holdout_sensitivity", label, xa, xb))
    test = base_frame([row for row, _ in play(tests)])
    chosen = pd.DataFrame(selections)
    test = test.merge(chosen[["fold", "strategy", "family"]].rename(columns={"fold": "period"})
                      .assign(frozen_pick=True), on=["period", "strategy", "family"], how="left",
                      validate="many_to_one")
    test["frozen_pick"] = test.frozen_pick.eq(True)
    stress = base_frame([row for row, _ in play(all_frozen)])
    return progress, chosen, test, stress


def evaluate_extrema(markets, settings):
    _, _, va, vb, xa, xb = validation_windows(markets, settings)["fixed_holdout"]
    first = calendar(markets)[0]
    parts = {"matched_history": (first, xb), "train": (first, va - pd.Timedelta(days=1)),
             "validation": (va, vb), "holdout": (xa, xb)}
    return pd.concat([
        evaluate_signals(daily, signals.drop(columns=["always", "exit_ma_bearish"]), sample_start=a, sample_end=b)
        .assign(symbol=symbol, partition=part, start=a, end=b)
        for symbol, (_, daily, signals, _) in markets.items() for part, (a, b) in parts.items()
    ], ignore_index=True)


def projections(settings):
    rows = []
    for capital in settings["capital"]["initial"]:
        for monthly in settings["capital"]["monthly"]:
            for years in settings["capital"]["projection_years"]:
                for annual in settings["capital"]["projection_returns"]:
                    asset = float(capital)
                    multiplier = (1. + annual) ** (1. / 12)
                    for _ in range(years * 12):
                        asset = asset * multiplier + monthly
                    paid = capital + 12 * years * monthly
                    rows.append(dict(scenario="constant_return_theoretical", initial_capital=capital,
                                     monthly=monthly, years=years, assumed_annual_return=annual,
                                     invested_capital=paid, final_asset=asset, net_profit=asset - paid))
    return pd.DataFrame(rows)


def market_regimes(replays, markets, settings):
    rows = []
    for row, detail in replays:
        _, daily, _, _ = markets[row["symbol"]]
        lookback = settings["research"]["regime_lookback"]
        threshold = settings["research"]["regime_return_threshold"]
        previous = daily.signal_close.pct_change(lookback).shift()
        regime = pd.Series(np.select([previous >= threshold, previous <= -threshold], ["bull", "bear"],
                                    default="sideways"), index=previous.index).where(previous.notna())
        data = detail.assign(regime=detail.date.map(regime))
        for label, subset in data.groupby("regime", sort=True):
            returns = subset.daily_return
            rows.append(dict(
                symbol=row["symbol"], strategy=row["strategy"], regime=label, sessions=len(returns),
                first=subset.date.min(), last=subset.date.max(), conditional_twr=(1 + returns).prod() - 1,
                annualized_day_mean=returns.mean() * 252,
            ))
    return pd.DataFrame(rows)


def save(out, name, frame):
    options = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
    frame.to_csv(out / name, index=False, encoding="utf-8-sig", float_format="%.10g", compression=options)


def run(out, workers, settings_path):
    with settings_path.open("rb") as f:
        settings = tomllib.load(f)
    out.mkdir(parents=True, exist_ok=True)
    markets, provenance = load_inputs(settings)
    cases = strategy_cases(settings)
    batches = historical_batches(cases, markets, settings)
    initialize(markets)
    pool = ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(markets,)) if workers > 1 else None

    def play(tasks):
        return list(pool.map(replay, tasks, chunksize=3)) if pool else list(map(replay, tasks))

    try:
        rows, journal = [], [[], [], [], [], []]
        for (group, window), tasks in batches.items():
            output = play(tasks)
            print(f"{group} {window}: {len(output)} audited runs", flush=True)
            if group == "regime":
                save(out, "market_regime_results.csv", market_regimes(output, markets, settings))
                continue
            for row, detail in output:
                rows.append(row)
                if detail:
                    for target, item in zip(journal, detail, strict=True):
                        target.append(item)
        preliminary, freeze, oos, holdout = validate(cases, markets, settings, play)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    print(f"Validation: {len(preliminary)} train/validation candidates, {len(oos)} matched tests", flush=True)
    result = base_frame(rows)
    core = result[result.group.eq("history")]
    selected = {
        "strategy_results.csv": result,
        "dividend_strategy_results.csv": core[core.family.eq("A")],
        "profit_reinvestment_results.csv": core[core.family.eq("B")],
        "account_allocation_results.csv": core[core.family.isin(("D", "E"))],
        "capital_comparison.csv": result[result.group.eq("capital") & result.monthly.eq(0)],
        "monthly_investment_results.csv": result[result.group.eq("capital")],
        "cost_sensitivity.csv": result[result.group.eq("cost")],
        "daily_matching_sensitivity.csv": result[result.group.eq("daily_matching")],
        "start_date_results.csv": result[result.group.eq("start_date")],
        "calendar_year_results.csv": result[result.group.eq("calendar_year")],
        "walk_forward_results.csv": oos,
        "selection_train_validation.csv": preliminary,
        "parameter_freeze.csv": freeze,
        "holdout_parameter_sensitivity.csv": holdout,
        "extrema_detection_results.csv": evaluate_extrema(markets, settings),
        "compounding_scenarios.csv": projections(settings),
    }
    for name, frame in selected.items():
        save(out, name, frame)
    names = ("daily_account_ledger.csv", "fill_journal.csv.gz", "transfer_journal.csv.gz",
             "event_journal.csv.gz", "independent_audit.csv")
    for name, tables in zip(names, journal, strict=True):
        combined = pd.concat([frame for frame in tables if not frame.empty], ignore_index=True)
        save(out, name, combined)
    manifest = dict(
        configuration_sha256=sha256(settings_path.read_bytes()).hexdigest(), python=sys.version.split()[0],
        pandas=pd.__version__, numpy=np.__version__, inputs=provenance,
        reports={name: len(frame) for name, frame in selected.items()},
        detail_rows={"daily": sum(map(len, journal[0])), "fills": sum(map(len, journal[1])),
                     "transfers": sum(map(len, journal[2])), "events": sum(map(len, journal[3])),
                     "independent_runs": len(journal[4]),
                     "independent_max_error": max(float(df.max_error.iloc[0]) for df in journal[4])},
        maximum_audit_error=float(pd.concat([result, preliminary, oos, holdout]).audit_error.max()),
    )
    (out / "run_metadata.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--config", type=Path, default=HERE / "experiment.toml")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.out, args.workers, args.config)


if __name__ == "__main__":
    main()
