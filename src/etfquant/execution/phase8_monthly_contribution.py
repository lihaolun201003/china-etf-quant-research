"""Offline monthly-contribution experiment using the existing 510050 grid and OMS."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import replace
import gzip
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .phase4_grid import Case, digest
from .phase4_run import records
from .phase5_sleeve import LongSleeve
from .phase7_capital_scaling import CODE, LABELS, load_sources
from .phase8_audit import audit_account


OUT = Path("results/phase8_monthly_contribution")
PRIOR = Path("results/phase7_capital_scaling/scaled_quantity.csv")
PRIOR_MANIFEST = Path("results/phase7_capital_scaling/manifest.json")
CAPITAL = 5000
MONTHLY = (0, 1000, 2000)
FEES = ((0, 0), (1.5, 0), (1.5, .1), (1.5, 1), (1.5, 5))
GRID = ("fixed", "contributed", "equity")
HOLD = ("cash", "etf_dca", "hold_20")
BASE_SHARES = 100


class ContributionSleeve(LongSleeve):
    def __init__(self, case, execution, collar, monthly):
        super().__init__(CODE, case, execution, CAPITAL, collar, 0)
        self.initial_grid_qty = case.qty
        self.monthly = monthly
        self.total_contributed = CAPITAL
        self.flows = []
        self.resizes = []
        self.external_flow = 0
        self.allocation_day = False

    def begin(self, session):
        first = not self.rows
        previous = self.rows[-1] if not first else None
        new_month = not first and previous["date"].month != session.date.month
        self.external_flow = self.monthly if new_month else 0
        self.total_contributed += self.external_flow
        self.allocation_day = first or bool(self.external_flow)
        pre_flow_cash = self.book.cash
        if self.external_flow:
            self.book.cash += self.external_flow
            self.flows.append(dict(date=session.date, at=session.open_at - pd.Timedelta(minutes=1),
                                   amount=self.external_flow, cash_before=pre_flow_cash,
                                   cash_after=self.book.cash, contributed_total=self.total_contributed))
        if new_month and self.case.kind in ("contributed", "equity"):
            valued = self.book.cash + previous["shares"] * previous["mark"]
            sizing_base = self.total_contributed if self.case.kind == "contributed" else valued
            qty = math.floor(sizing_base / CAPITAL) * BASE_SHARES
            self.resizes.append(dict(date=session.date, at=session.open_at - pd.Timedelta(minutes=1),
                                     mark_asof=session.asof, mark=previous["mark"], sizing_base=sizing_base,
                                     post_flow_valuation=valued, old_qty=self.case.qty, new_qty=qty,
                                     prior_anchor=self.anchor))
            if qty != self.case.qty:
                if self.book.working():
                    raise ValueError("A resize cannot change working orders")
                self.case = replace(self.case, qty=qty)
                # Previous day orders expired at its close. Keep booked fills and the price anchor.
                self.remainders = dict.fromkeys((1, -1), qty)
                self.blocked.clear()
        super().begin(session)

    def seed(self, bar, observed, asof, *, submitted_at=None):
        if self.case.kind in GRID:
            super().seed(bar, observed, asof, submitted_at=submitted_at)
        elif self.allocation_day and self.case.weight:
            budget = self.total_contributed * self.case.weight - self.seed_spent
            super().seed(bar, observed, asof, submitted_at=submitted_at, budget=budget)

    def finish_seed(self, at):
        if self.case.kind in GRID:
            super().finish_seed(at)
        elif self.seed_at is None:
            self.seed_at = at

    def after_fill(self, fill, at):
        super().after_fill(fill, at)
        if self.case.kind in HOLD and self.seed_remaining == 0:
            self.seed_remaining = None

    def end(self, session, snapshot):
        super().end(session, {**snapshot, "external_flow": self.external_flow,
                              "grid_qty": self.case.qty, "contributed_total": self.total_contributed})

    def pair_count(self):
        return sum(int(shares // BASE_SHARES) for shares in self.pairs.volume.values())


def init_worker(datasets, execution, collar):
    global INPUTS
    INPUTS = datasets, execution, collar


def xirr(first, last, flows, final):
    dates = [first, *(f["date"] for f in flows)]
    contributions = [CAPITAL, *(f["amount"] for f in flows)]
    remaining_years = np.array([(last - date).days / 365 for date in dates], dtype=float)
    amounts = np.array(contributions, dtype=float)

    def difference(log_growth):
        return float(amounts @ np.exp(log_growth * remaining_years) - final)

    return float(np.expm1(brentq(difference, -100, 100, xtol=1e-14)))


def evaluate(spec):
    label, monthly, kind, (bps, minimum) = spec
    datasets, execution, collar = INPUTS
    sessions = datasets[label]
    start, end = sessions[0].date, sessions[-1].date
    grid = kind in GRID
    eid = f"{label}-{monthly}-{kind}-{bps:g}-{minimum:g}"
    weight = {"cash": 0., "etf_dca": 1.}.get(kind, .2)
    case = Case(eid, kind, "A", kind, weight, .01 if grid else 0.,
                BASE_SHARES if grid else 0, "base", bps, minimum)
    sleeve = ContributionSleeve(case, execution, collar, monthly).run(sessions)
    daily = pd.DataFrame(sleeve.rows)
    daily["asset"] = daily.cash + daily.market_value
    previous = daily.asset.shift(fill_value=CAPITAL)
    daily["investment_pnl"] = daily.asset - previous - daily.external_flow
    daily["daily_return"] = daily.asset / (previous + daily.external_flow) - 1
    daily["twr_index"] = (1 + daily.daily_return).cumprod()
    daily["drawdown"] = daily.twr_index / daily.twr_index.cummax().clip(lower=1.) - 1
    daily.insert(0, "experiment_id", eid)
    monthly_rows = (daily.assign(month=daily.date.dt.strftime("%Y-%m"))
                    .groupby("month", sort=True).agg(new_principal=("external_flow", "sum"),
                    total_principal=("contributed_total", "last"), end_asset=("asset", "last"),
                    investment_pnl=("investment_pnl", "sum"), grid_qty=("grid_qty", "last"),
                    cash=("cash", "last"), end_shares=("shares", "last"),
                    twr_index=("twr_index", "last"), dividend_income=("dividend_income", "last"))
                    .reset_index())
    monthly_rows["cumulative_investment_pnl"] = monthly_rows.end_asset - monthly_rows.total_principal
    monthly_rows["monthly_twr"] = monthly_rows.twr_index.pct_change()
    monthly_rows.loc[0, "monthly_twr"] = monthly_rows.at[0, "twr_index"] - 1
    monthly_rows.insert(0, "experiment_id", eid)
    final = daily.iloc[-1]
    actual_pnl = final.asset - sleeve.total_contributed
    summary = dict(experiment_id=eid, dataset=label, window=label.split("_")[0],
                   minutes=sessions[0].bars[0].minutes, start=start, end=end, sessions=len(sessions),
                   strategy=kind, initial_principal=CAPITAL, monthly_contribution=monthly,
                   bps=bps, minimum=minimum, contribution_count=len(sleeve.flows),
                   cumulative_contribution=sleeve.total_contributed - CAPITAL,
                   total_principal=sleeve.total_contributed, final_asset=final.asset, net_profit=actual_pnl,
                   profit_on_contributions=actual_pnl / sleeve.total_contributed, twr=final.twr_index - 1,
                   xirr=xirr(start, end, sleeve.flows, final.asset),
                   max_drawdown=daily.drawdown.min(), grid_profit=sleeve.pairs.profit,
                   realized_pnl=final.realized, unrealized_pnl=final.unrealized, dividend_income=final.dividend_income,
                   commission=final.commission_cumulative, fill_count=len(sleeve.book.fills),
                   avg_capital_utilization=(daily.market_value / daily.asset).mean(),
                   minimum_cash=sleeve.cash_floor, cash_shortage_count=sleeve.shortages["insufficient_cash"],
                   sellable_shortage_count=sleeve.shortages["insufficient_sellable_or_t1"],
                   end_grid_qty=final.grid_qty, end_shares=final.shares, end_cash=final.cash,
                   initial_seed_qty=sum(f["qty"] for f in sleeve.book.fills if f["parent_id"] == "seed"
                                        and f["at"].normalize() == start))
    checked = audit_account(sleeve, sessions, daily, monthly_rows, summary)
    if not checked["passed"]:
        raise ValueError(f"{eid} failed audit: {checked}")
    flows = [dict(experiment_id=eid, **row) for row in sleeve.flows]
    resizes = [dict(experiment_id=eid, **row) for row in sleeve.resizes]
    return (summary, dict(experiment_id=eid, **checked), daily.to_dict("records"),
            monthly_rows.to_dict("records"), flows, resizes, list(records([sleeve], "orders")),
            list(records([sleeve], "fills")))


def reproduce(summary):
    p7 = pd.read_csv(PRIOR).query("initial_cash == 5000").set_index("dataset")
    fixed = summary.query("strategy == 'fixed' and monthly_contribution == 0 and bps == 1.5 and minimum == 0")
    checks = []
    fields = dict(final_asset="final_asset", net_profit="net_profit", twr="cumulative_return",
                  max_drawdown="max_drawdown", grid_profit="grid_profit", commission="commission",
                  fill_count="fill_count", end_shares="end_shares")
    for row in fixed.itertuples():
        for current, archived in fields.items():
            checks.append(dict(experiment_id=row.experiment_id, metric=current, actual=getattr(row, current),
                               phase7_value=p7.at[row.dataset, archived]))
    result = pd.DataFrame(checks)
    result["absolute_error"] = (result.actual - result.phase7_value).abs()
    if len(result) != 48 or not result.absolute_error.le(1e-6).all():
        raise ValueError("Phase 7 no-contribution reproduction failed")
    return result


def run(workers):
    datasets, execution, collar, pinned = load_sources()
    prior_manifest = json.loads(PRIOR_MANIFEST.read_text(encoding="utf-8"))
    if pinned != prior_manifest["pinned"]:
        raise ValueError("Pinned snapshots differ from Phase 7")
    for name, hashed in prior_manifest["source_files"].items():
        if (name.startswith("data/") or name == "configs/phase5_actions.csv") and digest(Path(name)) != hashed:
            raise ValueError(f"Source file differs from Phase 7: {name}")
    specs = list(product(LABELS, MONTHLY, GRID + HOLD, FEES))
    paths = ("daily_accounts.csv.gz", "monthly_accounts.csv", "contributions.csv", "grid_resizes.csv",
             "orders.csv.gz", "fills.csv.gz")
    OUT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".phase8-", dir=OUT.parent) as temporary:
        stage = Path(temporary)
        summary, audits, writers = [], [], {}
        with ExitStack() as stack:
            handles = {p: stack.enter_context(
                gzip.open(stage / p, "wt", encoding="utf-8", newline="", compresslevel=3)
                if p.endswith(".gz") else (stage / p).open("w", encoding="utf-8", newline="")) for p in paths}
            if workers > 1:
                pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                                                               initargs=(datasets, execution, collar)))
                results = pool.map(evaluate, specs, chunksize=2)
            else:
                init_worker(datasets, execution, collar)
                results = map(evaluate, specs)
            for index, (row, checked, *payload) in enumerate(results, 1):
                summary.append(row)
                audits.append(checked)
                for name, rows in zip(paths, payload, strict=True):
                    if rows:
                        if name not in writers:
                            writers[name] = csv.DictWriter(handles[name], fieldnames=rows[0].keys(), lineterminator="\n")
                            writers[name].writeheader()
                        writers[name].writerows(rows)
                if not index % 60:
                    print(f"{index}/{len(specs)} accounts replayed and audited", flush=True)
        data = pd.DataFrame(summary)
        keys = ["dataset", "monthly_contribution", "bps", "minimum"]
        dca = data[data.strategy.eq("etf_dca")].set_index(keys)
        benchmarks = dca.reindex(pd.MultiIndex.from_frame(data[keys]))
        data["excess_profit_vs_etf_dca"] = data.net_profit - benchmarks.net_profit.to_numpy()
        data["excess_twr_vs_etf_dca"] = data.twr - benchmarks.twr.to_numpy()
        data["excess_xirr_vs_etf_dca"] = data.xirr - benchmarks.xirr.to_numpy()
        if data.excess_twr_vs_etf_dca.isna().any() or not data.experiment_id.is_unique:
            raise ValueError("Missing DCA benchmark or duplicate experiments")
        grid = data[data.strategy.isin(GRID)]
        baseline = grid.query("bps == 1.5 and minimum == 0")
        tables = {"summary": data, "baseline": baseline, "fee_sensitivity": grid,
                  "benchmarks": data[data.strategy.isin(HOLD)], "audit": pd.DataFrame(audits),
                  "baseline_reproduction": reproduce(baseline)}
        for name, frame in tables.items():
            frame.to_csv(stage / f"{name}.csv", index=False, lineterminator="\n")
        manifest = dict(code=CODE, accounts=len(data), grid_accounts=len(grid), base_grid_accounts=len(baseline),
                        fills=int(data.fill_count.sum()), added_flows=int(data.contribution_count.sum()),
                        parameters=dict(initial=CAPITAL, monthly=MONTHLY, base_shares=BASE_SHARES,
                                        grid_spacing=.01, grid_weight=.2, matching="base", fees=FEES),
                        coverage=prior_manifest["coverage"], pinned=pinned,
                        phase7_manifest_sha256=digest(PRIOR_MANIFEST), phase7_reference_sha256=digest(PRIOR),
                        output_files={p.name: digest(p) for p in sorted(stage.iterdir())})
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        OUT.mkdir(exist_ok=True)
        for path in sorted(stage.iterdir(), key=lambda p: (p.name == "manifest.json", p.name)):
            path.replace(OUT / path.name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    run(parser.parse_args().workers)
