"""Fixed comparisons, sensitivity runs and nested chronological model selection."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace, asdict, field
from functools import lru_cache
from itertools import product
import hashlib
import json
from pathlib import Path
import platform
import tomllib

import numpy as np
import pandas as pd

from .backtest import Engine, Execution, Universe
from .data import Market, META
from .metrics import block_inference, daily_returns, drawdown, period_returns, summarize
from .strategies import NAMES
from . import portfolio

RESULTS = Path("results")
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
TRADES = RESULTS / "trades"
CLASSIC = tuple(f"{i:02d}" for i in range(9))
CONTROLS = ("inverse_vol", "momentum_top3", "max_sharpe", "bl_prior", "cash", "etf300",
            "stock_bond", "index300_price", "indexall_price")
REFERENCE = "01"
PARAMETERS = {
    "02": [{"short": 10, "long": 60}, {"short": 40, "long": 200}],
    "03": [{"months": 8}, {"months": 12}],
    "04": [{"lookback": 126, "top_k": 1}, {"lookback": 252, "top_k": 3},
           {"use_defensive_hurdle": True}],
    "05": [{"method": "max_sharpe"}, {"method": "utility", "cap": .35}, {"shrink": False}],
    "06": [{"lookback": 63}, {"lookback": 252}],
    "07": [{"confidence": .10}, {"confidence": .50}, {"views": "none"}],
    "08": [{"lookback": 63}, {"lookback": 252}],
}


def read_config(path="configs/experiment.toml"):
    with open(path, "rb") as f:
        return tomllib.load(f)


@dataclass(frozen=True)
class Spec:
    family: str
    model: str
    pool: str
    start: str
    end: str
    frequency: str = "M"
    variant: str = "default"
    params: dict = field(default_factory=dict)
    cost: float = 1.


_WORKER_ENGINE = None


def setup(execution, universe):
    global _WORKER_ENGINE
    _WORKER_ENGINE = Engine(Market.load(), Execution(**execution), Universe(**universe))
    _reference.cache_clear()


def engine(cost):
    execution = _WORKER_ENGINE.execution
    if cost == 1.:
        return _WORKER_ENGINE
    adjusted = replace(execution, commission_bps=execution.commission_bps * cost,
                       minimum_commission=execution.minimum_commission * cost,
                       slippage_bps=execution.slippage_bps * cost)
    obj = Engine.__new__(Engine)
    obj.__dict__ = {**_WORKER_ENGINE.__dict__, "execution": adjusted}
    return obj


@lru_cache(maxsize=32)
def _reference(pool, start, end, frequency, cost):
    return engine(cost).run(REFERENCE, pool, start, end, frequency)


def one(spec):
    reference = _reference(spec.pool, spec.start, spec.end, spec.frequency, spec.cost)
    result = (reference if spec.model == REFERENCE and not spec.params else
              engine(spec.cost).run(spec.model, spec.pool, spec.start, spec.end,
                                    spec.frequency, spec.params))
    metrics = {"first_session": str(result.nav.index[0].date()),
               "last_session": str(result.nav.index[-1].date()),
               "invested_sessions": int(result.weights.sum(axis=1).gt(1e-9).sum()),
               **summarize(result, reference)}
    if spec.family == "primary":
        result.trades.to_csv(TRADES / f"{spec.model}.csv", index=False)
        result.orders.to_csv(TRADES / f"{spec.model}_orders.csv", index=False)
        result.dividends.to_csv(TRADES / f"{spec.model}_actions.csv", index=False)
        result.weights.to_csv(TABLES / f"{spec.model}_weights.csv", index_label="date")
        result.targets.to_csv(TABLES / f"{spec.model}_targets.csv", index_label="date")
        return metrics, result
    return metrics, None


def record(spec, metrics):
    row = asdict(spec)
    row["params"] = json.dumps(row["params"], sort_keys=True)
    return {**row, "name": NAMES[spec.model], **metrics}


def comparisons(config):
    split = config["splits"]
    actual_end = json.loads((META / "quality.json").read_text(encoding="utf-8"))["vendor_end"]
    frequency = config["experiment"]["frequency"]
    pool = config["experiment"]["primary_pool"]
    start, stop = split["test"]
    jobs = [Spec("primary", model, pool, start, stop, frequency)
            for model in CLASSIC + CONTROLS]
    for label, (first, last) in split.items():
        if label == "test" or first > actual_end:
            continue
        jobs.extend(Spec("split", model, pool, first, min(last, actual_end), frequency, label)
                    for model in CLASSIC)
    jobs.extend(Spec("pool", model, group, start, stop, frequency, group)
                for group, model in product("ABDE", CLASSIC))
    jobs.extend(Spec("frequency", model, pool, start, stop, freq, freq)
                for freq, model in product(("D", "W"), CLASSIC))
    jobs.extend(Spec("cost", model, pool, start, stop, frequency, f"{cost:g}x", cost=cost)
                for cost, model in product((0., 2.), CLASSIC))
    for model, variants in PARAMETERS.items():
        jobs.extend(Spec("parameters", model, pool, start, stop, frequency, f"v{i}", p)
                    for i, p in enumerate(variants, 1))
    return jobs


def walk_forward(executor, config, progress):
    start, end = config["splits"]["test"]
    pool = config["experiment"]["primary_pool"]
    frequency = config["experiment"]["frequency"]
    all_training, held_out = [], []
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        training = [Spec("walk_train", model, pool, f"{year-3}-01-01", f"{year-1}-12-31",
                         frequency, str(i), params)
                    for model in ("02", "03", "04", "05", "06", "07", "08")
                    for i, params in enumerate([{}, *PARAMETERS[model]])]
        records = [record(spec, result)
                   for spec, (result, _) in zip(training, executor.map(one, training))]
        all_training.extend({**row, "out_of_sample_year": year} for row in records)
        ranked = pd.DataFrame(records).sort_values(
            ["sharpe", "variant"], ascending=[False, True], na_position="last")
        selections = ranked.drop_duplicates("model")
        next_year = [Spec("walk_test", row.model, pool, max(start, f"{year}-01-01"),
                          min(end, f"{year}-12-31"), frequency, row.variant, json.loads(row.params))
                     for row in selections.itertuples(index=False)]
        next_year.append(Spec("walk_test", "01", pool, max(start, f"{year}-01-01"),
                              min(end, f"{year}-12-31"), frequency))
        held_out.extend(record(spec, result)
                        for spec, (result, _) in zip(next_year, executor.map(one, next_year)))
        progress(f"Walk-forward {year}: {len(records)} training runs and {len(next_year)} next-year runs")
    pd.DataFrame(all_training).to_csv(TABLES / "walk_forward_training.csv", index=False)
    return pd.DataFrame(held_out)


def diagnostics(market, result):
    asof = result.nav.index[-1]
    held = result.weights.iloc[-1]
    eligible = held.index[held.gt(0)].tolist()
    _, cov = portfolio.moments(market.fields["return_index"].loc[:asof, eligible])
    if cov.empty:
        return
    corr = portfolio.correlation(cov)
    rc = portfolio.risk_contributions(held, cov)
    hrp_weights, tree = portfolio.hrp(cov)
    corr.to_csv(TABLES / "asset_correlation.csv")
    pd.DataFrame({"actual_weight": held, "risk_contribution": rc, "hrp_weight": hrp_weights}
                 ).dropna(how="all").to_csv(TABLES / "portfolio_diagnostics.csv")
    mu, cov = portfolio.moments(market.fields["return_index"].loc[:asof, eligible])
    portfolio.efficient_frontier(mu, cov).to_csv(TABLES / "efficient_frontier.csv", index=False)
    if tree is not None:
        pd.DataFrame(tree, columns=["left", "right", "distance", "count"]).to_csv(
            TABLES / "hrp_linkage.csv", index=False)
        pd.Series(cov.index).to_csv(TABLES / "hrp_labels.csv", index=False, header=["code"])


def export(results, config):
    nav = pd.DataFrame({k: v.nav / v.initial_cash for k, v in results.items()})
    daily = pd.DataFrame({k: daily_returns(v) for k, v in results.items()})
    dd = pd.DataFrame({k: drawdown(v) for k, v in results.items()})
    month = pd.DataFrame({k: period_returns(v, "ME") for k, v in results.items()})
    year = pd.DataFrame({k: period_returns(v, "YE") for k, v in results.items()})
    for name, table in [("nav", nav), ("daily_returns", daily), ("drawdown", dd),
                        ("monthly_returns", month), ("annual_returns", year)]:
        table.to_csv(TABLES / f"{name}.csv", index_label="date")
    # The comparison family is specified before inference. Each row tests mean active return.
    active = daily[list(CLASSIC[2:])].sub(daily[REFERENCE], axis=0)
    options = config["experiment"]
    block_inference(active, options["block_length"], options["bootstrap_draws"],
                    options["seed"]).to_csv(TABLES / "multiple_comparisons.csv", index_label="model")


def run_suite(config_path="configs/experiment.toml", workers=4, progress=print):
    from .plots import save_plots

    config = read_config(config_path)
    for directory in [TABLES, FIGURES, TRADES]:
        directory.mkdir(parents=True, exist_ok=True)
    jobs = comparisons(config)
    records, primary = [], {}
    with ProcessPoolExecutor(max_workers=workers, initializer=setup,
                             initargs=(config["execution"], config["universe"])) as executor:
        for i, (spec, (metrics, result)) in enumerate(zip(jobs, executor.map(one, jobs)), 1):
            records.append(record(spec, metrics))
            if result is not None:
                primary[spec.model] = result
            if i == 18 or i % 25 == 0 or i == len(jobs):
                progress(f"Fixed comparisons {i}/{len(jobs)}")
        frame = pd.DataFrame(records)
        frame.to_csv(TABLES / "experiment_summary.csv", index=False)
        main = frame[frame.family.eq("primary")]
        main.to_csv(TABLES / "primary_summary.csv", index=False)
        export(primary, config)
        diagnostics(Market.load(), primary["08"])
        save_plots()
        walk_forward(executor, config, progress).to_csv(TABLES / "walk_forward.csv", index=False)
    market_fingerprint = {}
    for path in sorted(Path("data/processed").glob("*.parquet")):
        with path.open("rb") as handle:
            market_fingerprint[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest = {"python": platform.python_version(), "config": config,
                "quality": json.loads((META / "quality.json").read_text(encoding="utf-8")),
                "market_sha256": market_fingerprint, "fixed_runs": len(jobs)}
    (RESULTS / "experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
