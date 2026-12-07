"""Derive matched leaderboards and robustness tables from the frozen results."""
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def read(path):
    return pd.read_csv(path, dtype={"symbol": str})


def save(out, name, frame):
    frame.to_csv(out / name, index=False, encoding="utf-8-sig", float_format="%.10g")


def median(values):
    covered = values.dropna()
    return covered.median() if len(covered) else np.nan


def leaderboard(results, oos, stable):
    metrics = {
        "final_asset": "final_asset", "annualized": "annualized_return", "drawdown": "max_drawdown",
        "risk_adjusted": "sharpe", "units": "final_shares", "dividends": "dividends",
    }
    groups = results[results.group.eq("history")]
    batches = [(label, column, groups, ["symbol", "period"]) for label, column in metrics.items()]
    batches += [("out_of_sample", "total_return", oos[oos.period.eq("fixed_holdout")], ["symbol", "period"]),
                ("parameter_stability", "stable_folds", stable, ["symbol", "period"])]
    rows = []
    for label, column, table, keys in batches:
        for (code, period), same_cohort in table.groupby(keys, sort=True):
            ranked = same_cohort.dropna(subset=[column]).sort_values([column, "strategy"],
                                                                   ascending=[False, True])
            ranks = ranked[column].rank(method="min", ascending=False).astype(int)
            rows.extend(dict(leaderboard=label, symbol=code, period=period, rank=rank,
                             strategy=name, value=value, measure=column)
                        for rank, name, value in zip(ranks, ranked.strategy, ranked[column]))
    return pd.DataFrame(rows)


def stability(oos, last_year, annual_target):
    work = oos[oos.period.str.match(r"walk_\d{4}$")].copy()
    work["year"] = work.period.str[-4:].astype(int)
    work = work[work.year.le(last_year)]
    chosen = work[work.frozen_pick].copy()
    chosen["strategy"] = "walk_pick_" + chosen.family
    work = pd.concat([work, chosen], ignore_index=True)
    required = work.year.nunique()
    rows = []
    for (code, name), table in work.groupby(["symbol", "strategy"], sort=True):
        if table.year.nunique() != required:
            continue
        values = table.total_return
        excess = table.excess_vs_hold
        rows.append(dict(
            symbol=code, period=f"{work.year.min()}-{last_year}", strategy=name, family=table.family.iloc[0],
            folds=len(table), positive_folds=int(values.gt(0).sum()),
            stable_folds=int((values.gt(0) & (table.max_drawdown.ge(-.20))).sum()),
            above_hold_folds=int(excess.gt(0).sum()), count_15pct=int(values.ge(annual_target).sum()),
            top_return=values.max(), median_return=values.median(), worst_return=values.min(),
            median_excess=excess.median(), worst_excess=excess.min(),
            median_drawdown=table.max_drawdown.median(), worst_drawdown=table.max_drawdown.min(),
            median_sharpe=median(table.sharpe), compound_test_twr=(1 + values).prod() - 1,
        ))
    return pd.DataFrame(rows)


def parameter_ranges(train_history, holdout):
    rows = []
    groups = [("retrospective_10y", train_history), ("held_out", holdout)]
    for label, panel in groups:
        for (code, family, arm), subset in panel.groupby(["symbol", "family", "arm"], sort=True):
            values = subset.annualized_return
            rows.append(dict(
                symbol=code, period=label, family=family, arm=arm, cases=len(subset),
                minimum_annual=values.min(), median_annual=values.median(), maximum_annual=values.max(),
                p25_annual=values.quantile(.25), p75_annual=values.quantile(.75),
                worst_drawdown=subset.max_drawdown.min(), median_drawdown=subset.max_drawdown.median(),
                median_sharpe=median(subset.sharpe), median_excess_hold=median(subset.excess_vs_hold),
                median_excess_static=median(subset.excess_vs_static),
                count_above_hold=int(subset.excess_vs_hold.gt(0).sum()),
                count_above_static=int(subset.excess_vs_static.gt(0).sum()),
            ))
    return pd.DataFrame(rows)


def profit_plateau(main, holdout):
    rows = []
    for label, panel in (("10y", main), ("holdout", holdout)):
        table = panel[panel.arm.eq("allocation_ratio") & panel.grid_weight_cash.gt(0)].copy()
        index = ["symbol", "grid_weight_cash"]
        base = table[table.profit_fraction.eq(0)].set_index(index).annualized_return
        table["change_vs_zero"] = table.annualized_return - base.reindex(pd.MultiIndex.from_frame(table[index])).to_numpy()
        for (code, fraction), subset in table.groupby(["symbol", "profit_fraction"], sort=True):
            annual = subset.annualized_return
            rows.append(dict(
                period=label, symbol=code, profit_fraction=fraction, allocations=len(subset),
                median_annual=annual.median(), worst_annual=annual.min(), best_annual=annual.max(),
                median_change_vs_zero=subset.change_vs_zero.median(),
                worst_change_vs_zero=subset.change_vs_zero.min(),
                median_grid_realized=subset.grid_realized.median(),
                median_final_shares=subset.final_shares.median(),
                median_profit_shares=subset.grid_profit_shares.median(),
            ))
    stats = pd.DataFrame(rows)
    best = stats.groupby(["period", "symbol"]).median_annual.transform("max")
    stats["gap_to_best"] = best - stats.median_annual
    stats["near_best_half_point"] = stats.gap_to_best.le(.005 + 1e-12)
    return stats


def threshold_years(results, stable, annual_target):
    complete = results[results.group.eq("calendar_year") & results.sessions.gt(200)].copy()
    rows = []
    for (code, name), table in complete.groupby(["symbol", "strategy"]):
        hits = table.loc[table.total_return.ge(annual_target), "period"].astype(str)
        walked = stable[(stable.symbol.eq(code)) & (stable.strategy.eq(name))]
        rows.append(dict(symbol=code, strategy=name, full_calendar_years=len(table),
                         years_at_target=len(hits), calendar_years_at_target=",".join(hits),
                         walk_folds=0 if walked.empty else int(walked.folds.iloc[0]),
                         walk_folds_at_target=np.nan if walked.empty else int(walked.count_15pct.iloc[0])))
    return pd.DataFrame(rows)


def run(out=HERE):
    settings = tomllib.loads((HERE / "experiment.toml").read_text(encoding="utf-8"))["research"]
    result = read(out / "strategy_results.csv")
    oos = read(out / "walk_forward_results.csv")
    holdout = read(out / "holdout_parameter_sensitivity.csv")
    main = result[result.group.eq("history") & result.period.eq("10y")]
    stable = stability(oos, settings["walk_last_full_test_year"], settings["calendar_year_target"])
    tables = {
        "leaderboards.csv": leaderboard(result, oos, stable),
        "parameter_stability.csv": stable,
        "parameter_ranges.csv": parameter_ranges(main, holdout),
        "profit_ratio_stability.csv": profit_plateau(main, holdout),
        "annual_target_frequency.csv": threshold_years(result, stable, settings["calendar_year_target"]),
    }
    for name, frame in tables.items():
        save(out, name, frame)


if __name__ == "__main__":
    run()
