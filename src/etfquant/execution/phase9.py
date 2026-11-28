"""Run the offline 510050 multi-strategy study from the project root."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import gzip
import io
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib

import numpy as np
import pandas as pd

from .phase4_grid import digest
from .phase4_run import records
from .phase7_capital_scaling import OUT as PHASE7
from .phase8_monthly_contribution import OUT as PHASE8
from .phase9_audit import verify_account
from .phase9_data import HISTORICAL_ACTIONS, folds, load
from .phase9_metrics import exports, performance, regime_metrics
from .phase9_replay import StrategySleeve
from .phase9_signals import Strategy, universe


OUT = Path("results/phase9_single_etf_strategies")
CONFIG = Path("configs/phase9.toml")
BASE = (1.5, 0, 0)
DCA = Strategy("S8", (("target", 1), ("allocation", "dca")))


@dataclass(frozen=True)
class Run:
    tape: str
    fold: str
    start: int
    end: int
    strategy: Strategy
    capital: int
    stage: str
    monthly: int = 0
    costs: tuple = BASE
    resize: bool = False

    @property
    def eid(self):
        costs = "-".join(f"{x:g}" for x in self.costs)
        return f"{self.tape}-{self.fold}-{self.stage}-{self.strategy.key}-{self.capital}-{self.monthly}-{costs}-{int(self.resize)}"


def setup(data, execution, collar, signals, states, market, regimes):
    global INPUTS
    INPUTS = data, execution, collar, signals, states, market, regimes


def evaluate(run):
    data, execution, collar, signals, states, market, regimes = INPUTS
    sessions = data[run.tape][run.start:run.end]
    dates = tuple(s.date for s in sessions)
    month_ends = [i for i, d in enumerate(dates[:-1]) if d.month != dates[i + 1].month] + [len(dates) - 1]
    strategy = run.strategy
    clocks = signals[run.tape]
    state = states.get(strategy.parameters.get("confirmation"), {})
    sleeve = StrategySleeve(run.eid, strategy, execution, run.capital, collar, run.monthly,
                            run.costs, clocks, state, resize=run.resize).run(sessions)
    metrics, values = performance(sleeve, dates, month_ends)
    bps, minimum, ticks = run.costs
    row = dict(experiment_id=run.eid, dataset=run.tape, fold=run.fold, stage=run.stage,
               start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(), sessions=len(dates),
               family=strategy.family, parameter_id=strategy.key, parameters=strategy.json,
               initial_principal=run.capital, monthly_contribution=run.monthly, bps=bps, minimum=minimum,
               adverse_ticks=ticks, monthly_resize=run.resize, **metrics)
    if run.stage == "training":
        return row
    daily, monthly = exports(sleeve, values, month_ends)
    check = verify_account(sleeve, strategy, sessions, clocks, state, daily, row)
    if not check["passed"]:
        raise ValueError(f"{run.eid} failed audit: {check['details']}")
    tables = {
        "daily_accounts.csv.gz": daily.to_dict("records"), "monthly_returns.csv": monthly,
        "orders.csv.gz": list(records([sleeve], "orders")), "fills.csv.gz": list(records([sleeve], "fills")),
    }
    if run.stage in {"full", "test"}:
        tables["market_regime_results.csv"] = regime_metrics(daily, market, regimes)
    return row, check, tables


def batch(items):
    return [evaluate(item) for item in items]


def replay(pool, jobs, size):
    groups = (jobs[i:i + size] for i in range(0, len(jobs), size))
    for group in pool.map(batch, groups) if pool else map(batch, groups):
        yield from group


def axis_neighbors(strategies):
    result = {}
    for s in strategies:
        p = s.parameters
        siblings = [other for other in strategies if other.family == s.family and other.key != s.key]
        neighbors = []
        for field, value in p.items():
            candidates = [o for o in siblings if all(o.parameters[k] == v for k, v in p.items() if k != field)]
            if not candidates:
                continue
            if isinstance(value, (int, float)) and all(isinstance(o.parameters[field], (int, float)) for o in candidates):
                below = [o for o in candidates if o.parameters[field] < value]
                above = [o for o in candidates if o.parameters[field] > value]
                if below:
                    neighbors.append(max(below, key=lambda o: o.parameters[field]).key)
                if above:
                    neighbors.append(min(above, key=lambda o: o.parameters[field]).key)
            else:
                neighbors.extend(o.key for o in candidates)
        result[s.key] = neighbors
    return result


def freeze(training, adjacency):
    picks, sensitivity = [], []
    for (label, fold, capital, family), group in training.groupby(["dataset", "fold", "initial_principal", "family"]):
        group = group.set_index("parameter_id").copy()
        group["quality"] = (.4 * group.twr.rank(pct=True) + .3 * group.max_drawdown.rank(pct=True)
                            + .3 * group.sharpe.fillna(0).rank(pct=True))
        for key, row in group.iterrows():
            neighbors = group.loc[adjacency[key]]
            stable = float(neighbors.quality.median()) if len(neighbors) else row.quality
            win = float(neighbors.twr.gt(0).mean()) if len(neighbors) else np.nan
            high_risk = bool(row.twr > 0 and len(neighbors) and win <= .25)
            group.loc[key, "stability"] = .5 * (row.quality + stable)
            sensitivity.append(dict(dataset=label, fold=fold, initial_principal=capital, family=family,
                                    parameter_id=key, neighbors=" ".join(neighbors.index),
                                    neighbor_count=len(neighbors), train_twr=row.twr,
                                    neighbors_median_twr=neighbors.twr.median() if len(neighbors) else np.nan,
                                    neighbor_positive_fraction=win, high_overfit_risk=high_risk,
                                    stability=.5 * (row.quality + stable)))
        for role, keys in (("return", ["twr", "max_drawdown"]), ("risk", ["sharpe", "max_drawdown", "twr"]),
                           ("stable", ["stability", "max_drawdown", "twr"])):
            scored = group.assign(sharpe=group.sharpe.fillna(0))
            chosen = scored.sort_values(keys, ascending=False, kind="stable").index[0]
            picks.append(dict(dataset=label, fold=fold, initial_principal=capital, family=family,
                              parameter_id=chosen, role=role, train_start=group.start.iloc[0], train_end=group.end.iloc[0]))
        if family in {"S0", "S8"}:
            for key in group.index:
                picks.append(dict(dataset=label, fold=fold, initial_principal=capital, family=family,
                                  parameter_id=key, role="control", train_start=group.start.iloc[0],
                                  train_end=group.end.iloc[0]))
    return pd.DataFrame(picks), pd.DataFrame(sensitivity)


def save(out, name, frame):
    frame.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")


def read_references(pinned):
    for phase, result in ((PHASE7, "scaled_quantity.csv"), (PHASE8, "baseline.csv")):
        manifest = json.loads((phase / "manifest.json").read_text(encoding="utf-8"))
        if manifest["pinned"] != pinned:
            raise ValueError(f"Phase 9 does not share the pinned snapshot for {phase}")
        if digest(phase / result) != manifest["output_files"][result]:
            raise ValueError(f"Archived baseline hash mismatch: {phase / result}")
        for name, hashed in manifest.get("source_files", {}).items():
            if (name.startswith("data/") or name == "configs/phase5_actions.csv") and digest(Path(name)) != hashed:
                raise ValueError(f"Source file differs from Phase 7: {name}")
    p7 = pd.read_csv(PHASE7 / "scaled_quantity.csv").query(
        "initial_cash in (5000,100000) and bps == 1.5 and minimum == 0 and adverse_ticks == 0 and matching == 'base'")
    p8 = pd.read_csv(PHASE8 / "baseline.csv").query("strategy == 'equity' or (strategy == 'fixed' and monthly_contribution == 0)")
    return p7, p8


def reproduction(rows, prior7, prior8):
    output = []
    fields = ["final_asset", "net_profit", "max_drawdown", "grid_profit", "commission", "fill_count", "end_shares"]
    for row in rows:
        if row["fold"] == "phase7":
            conditions = (prior7.dataset == row["dataset"]) & (prior7.initial_cash == row["initial_principal"])
            match = prior7[conditions]
            extra = ("cumulative_return", "cumulative_return")
        else:
            method = "equity" if row["monthly_resize"] else "fixed"
            match = prior8[(prior8.dataset == row["dataset"]) & (prior8.strategy == method)
                           & (prior8.monthly_contribution == row["monthly_contribution"])]
            extra = ("twr", "twr")
        if len(match) != 1:
            raise ValueError(f"Missing a unique baseline for {row['experiment_id']}")
        for key, prior in [*((field, field) for field in fields), extra]:
            actual, expected = row[key], match.iloc[0][prior]
            output.append(dict(experiment_id=row["experiment_id"], source=row["fold"], metric=key,
                               actual=actual, expected=expected, absolute_error=abs(actual - expected)))
    frame = pd.DataFrame(output)
    if frame.empty or frame.absolute_error.max() > 1e-6:
        raise ValueError(f"Historical S0 reproduction failed: {frame.nlargest(5, 'absolute_error').to_dict('records')}")
    return frame


def archive(out, pool, jobs):
    names = ("daily_accounts.csv.gz", "orders.csv.gz", "fills.csv.gz", "monthly_returns.csv", "market_regime_results.csv")
    with ExitStack() as stack:
        handles = {}
        for name in names:
            dest = stack.enter_context((out / name).open("wb"))
            target = stack.enter_context(gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0, compresslevel=5)
                                         ) if name.endswith(".gz") else dest
            handles[name] = stack.enter_context(io.TextIOWrapper(target, encoding="utf-8", newline=""))
        writers, rows, audits = {}, [], []
        for i, (row, check, tables) in enumerate(replay(pool, jobs, 1), 1):
            eid = row["experiment_id"]
            rows.append(row)
            audits.append(dict(experiment_id=eid, **check))
            for name, values in tables.items():
                if not values:
                    continue
                if name not in writers:
                    header = ["experiment_id", *[key for key in values[0] if key != "experiment_id"]]
                    if name == "market_regime_results.csv":
                        header += ["dataset", "fold", "stage", "family", "parameter_id", "initial_principal"]
                    writers[name] = csv.DictWriter(handles[name], header, lineterminator="\n")
                    writers[name].writeheader()
                if name == "market_regime_results.csv":
                    tags = {key: row[key] for key in ("dataset", "fold", "stage", "family", "parameter_id", "initial_principal")}
                else:
                    tags = {}
                writers[name].writerows({**value, **tags, "experiment_id": eid} for value in values)
            if i % 150 == 0:
                print(f"Audited accounts {i}/{len(jobs)}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(audits)


def final_jobs(data, partitions, frozen, neighbors, keys, config):
    jobs = []
    for (label, fold, capital), selected in frozen.groupby(["dataset", "fold", "initial_principal"], sort=False):
        partition = partitions[label, fold]
        for key in dict.fromkeys(selected.parameter_id):
            strategy = keys[key]
            jobs.extend(Run(label, fold, *span, strategy, capital, stage)
                        for stage, span in (("validation", partition.validation), ("test", partition.test)))
        local = neighbors[(neighbors.dataset == label) & (neighbors.fold == fold)
                          & (neighbors.initial_principal == capital)]
        jobs.extend(Run(label, fold, *partition.test, keys[key], capital, "neighbor")
                    for key in sorted(set(local.neighbor_id) - set(selected.parameter_id)))
        if fold != next(f.name for (t, _), f in partitions.items() if t == label):
            continue
        full = (0, len(data[label]))
        for key in dict.fromkeys(selected.parameter_id):
            strategy = keys[key]
            jobs.append(Run(label, fold, *full, strategy, capital, "full"))
            if capital == 5000:
                jobs.extend(Run(label, fold, *full, strategy, capital, "fee", costs=tuple(costs))
                            for costs in config["fees"] if tuple(costs) != BASE)
                jobs.extend(Run(label, fold, *full, strategy, capital, "monthly", monthly=monthly, resize=True)
                            for monthly in config["monthly"])
        if capital == 5000:
            jobs.extend(Run(label, fold, *full, DCA, capital, "monthly", monthly=monthly, resize=True)
                        for monthly in config["monthly"] if monthly)
    for label, sessions in data.items():
        if label == "daily":
            continue
        full = (0, len(sessions))
        s0 = Strategy("S0")
        jobs.extend(Run(label, "phase7", *full, s0, capital, "reproduction", resize=False)
                    for capital in config["capitals"])
        jobs.append(Run(label, "phase8", *full, s0, 5000, "reproduction", resize=False))
        jobs.extend(Run(label, "phase8", *full, s0, 5000, "reproduction", monthly=monthly, resize=True)
                    for monthly in config["monthly"])
    if len({job.eid for job in jobs}) != len(jobs):
        raise ValueError("Duplicate account ID")
    return jobs


def summaries(out, training, data, audited, frozen, sensitivity, prior):
    keys = ["dataset", "fold", "stage", "initial_principal", "monthly_contribution", "bps", "minimum", "adverse_ticks"]
    summary = data.copy()
    comparison = data[~data.stage.eq("reproduction")]
    for suffix, baseline in (("grid", comparison[comparison.family.eq("S0")]),
                             ("hold", comparison[comparison.parameters.eq(Strategy("S8", (("target", 1),)).json)])):
        baseline = baseline.set_index(keys).twr
        comparable = summary[keys].assign(stage=summary.stage.replace({"neighbor": "test"}))
        summary[f"excess_twr_vs_{suffix}"] = summary.twr - baseline.reindex(pd.MultiIndex.from_frame(comparable)).to_numpy()
    net = summary[~summary.stage.eq("reproduction")]
    for suffix in ("grid", "hold"):
        if net[f"excess_twr_vs_{suffix}"].isna().any():
            raise ValueError(f"Missing same-period {suffix} benchmark")
    identifiers = ["dataset", "fold", "initial_principal", "family", "parameter_id"]
    stages = {}
    for stage in ("validation", "test", "full"):
        stages[stage] = summary[summary.stage.eq(stage)].merge(
            frozen.groupby(identifiers).role.agg("|".join).rename("roles").reset_index(),
            on=identifiers, validate="one_to_one").merge(
                sensitivity[identifiers + ["stability", "high_overfit_risk", "neighbor_positive_fraction"]],
                on=identifiers, validate="one_to_one")
    validation, test, full = (stages[s] for s in ("validation", "test", "full"))
    test = (test.merge(training[identifiers + ["twr"]].rename(columns={"twr": "train_twr"}),
                       on=identifiers, validate="one_to_one")
            .merge(validation[identifiers + ["twr"]].rename(columns={"twr": "validation_twr"}),
                   on=identifiers, validate="one_to_one"))
    local_keys = ["dataset", "fold", "initial_principal", "parameter_id"]
    nearby_test = (summary[summary.stage.isin(["test", "neighbor"])].set_index(local_keys).twr)
    for index, row in sensitivity.iterrows():
        selection = [nearby_test.get((row.dataset, row.fold, row.initial_principal, k), np.nan)
                     for k in row.neighbors.split()]
        known = np.array(selection)[np.isfinite(selection)]
        if len(known):
            sensitivity.loc[index, "tested_neighbor_count"] = len(known)
            sensitivity.loc[index, "tested_neighbor_median_twr"] = np.median(known)
            sensitivity.loc[index, "tested_neighbor_positive_fraction"] = np.mean(known > 0)
    ranks = pd.concat([full, test], ignore_index=True).sort_values(
        ["dataset", "fold", "initial_principal", "stage", "twr", "max_drawdown"],
        ascending=[True, True, True, True, False, False])
    ranks["rank"] = ranks.groupby(["dataset", "fold", "initial_principal", "stage"]).cumcount() + 1
    for name, frame in {
        "summary": summary, "validation_results": validation, "out_of_sample_results": test,
        "strategy_ranking": ranks, "parameter_sensitivity": sensitivity,
        "fee_sensitivity": summary[summary.initial_principal.eq(5000) & summary.stage.isin(["full", "fee"])],
        "capital_comparison": full, "monthly_contribution": summary[
            summary.initial_principal.eq(5000) & summary.stage.eq("monthly")],
        "audit": audited, "baseline_reproduction": reproduction(
            summary[summary.stage.eq("reproduction")].to_dict("records"), *prior),
    }.items():
        save(out, name, frame)


def build(out, workers):
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    config = cfg["experiment"]
    strategies = list(universe())
    keys = {s.key: s for s in strategies}
    data, execution, collar, pinned, signals, states, market, actions = load(config)
    prior = read_references(pinned)
    partitions = {(label, fold.name): fold for label, sessions in data.items()
                  for fold in folds(label, sessions, config)}
    assert all(0 <= f.train[0] < f.train[1] == f.validation[0] < f.validation[1] == f.test[0] < f.test[1]
               <= len(data[label]) for (label, _), f in partitions.items())
    out.mkdir(parents=True, exist_ok=True)
    save(out, "corporate_actions", actions)
    save(out, "strategy_parameters", pd.DataFrame([dict(parameter_id=s.key, family=s.family, parameters=s.json)
                                                   for s in [*strategies, DCA]]))
    train_jobs = [Run(label, fold, *partition.train, s, capital, "training")
                  for (label, fold), partition in partitions.items()
                  for capital, s in product(config["capitals"], strategies)]
    args = data, execution, collar, signals, states, market, cfg["regimes"]
    with ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, initializer=setup, initargs=args))
        else:
            setup(*args)
            pool = None
        rows = []
        for i, row in enumerate(replay(pool, train_jobs, 12), 1):
            rows.append(row)
            if i % 1000 == 0:
                print(f"Training accounts {i}/{len(train_jobs)}", flush=True)
        training = pd.DataFrame(rows)
        save(out, "training_results", training)
        adjacency = axis_neighbors(strategies)
        frozen, sensitivity = freeze(training, adjacency)
        for stage in ("validation", "test"):
            frozen[f"{stage}_start"] = [data[r.dataset][getattr(partitions[r.dataset, r.fold], stage)[0]].date.date()
                                       for r in frozen.itertuples()]
            frozen[f"{stage}_end"] = [data[r.dataset][getattr(partitions[r.dataset, r.fold], stage)[1] - 1].date.date()
                                     for r in frozen.itertuples()]
        save(out, "parameter_freeze", frozen)
        freeze_hash = digest(out / "parameter_freeze.csv")
        neighbors = pd.DataFrame([
            dict(dataset=r.dataset, fold=r.fold, initial_principal=r.initial_principal, family=r.family,
                 parameter_id=r.parameter_id, neighbor_id=neighbor, test_start=r.test_start, test_end=r.test_end)
            for r in frozen[frozen.role.eq("stable")].itertuples() for neighbor in adjacency[r.parameter_id]
        ])
        save(out, "neighborhood_freeze", neighbors)
        neighbors_hash = digest(out / "neighborhood_freeze.csv")
        jobs = final_jobs(data, partitions, frozen, neighbors, keys, config)
        summary, checked = archive(out, pool, jobs)
    if (digest(out / "parameter_freeze.csv") != freeze_hash or not checked.passed.all()
            or digest(out / "neighborhood_freeze.csv") != neighbors_hash):
        raise ValueError("Freeze integrity or account audit failed")
    summaries(out, training, summary, checked, frozen, sensitivity, prior)
    manifest = dict(code="510050", configuration=cfg, pinned=pinned, training_accounts=len(training),
                    audited_accounts=len(checked), fills=int(summary.fill_count.sum()), parameter_freeze_sha256=freeze_hash,
                    neighborhood_freeze_sha256=neighbors_hash,
                    prefix_signal_audit="passed", temporal_partition_audit="passed",
                    disclosure_sources=["https://www.chinaamc.com/product/fundLishifenhong.do?fundcode=510050"],
                    source_files={p.as_posix(): digest(p) for p in (CONFIG, HISTORICAL_ACTIONS,
                                                                  PHASE7 / "scaled_quantity.csv", PHASE8 / "baseline.csv")},
                    data_coverage={label: dict(start=str(s[0].date.date()), end=str(s[-1].date.date()),
                                               sessions=len(s), bars=sum(len(x.bars) for x in s)) for label, s in data.items()},
                    output_files={p.name: digest(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8", newline="\n")


def run(out, workers):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase9-", dir=out.parent) as temporary:
        stage = Path(temporary)
        build(stage, workers)
        out.mkdir(exist_ok=True)
        for path in sorted(stage.iterdir(), key=lambda p: (p.name == "manifest.json", p.name)):
            path.replace(out / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.output, args.workers)
