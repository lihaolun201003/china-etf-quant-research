"""Reconcile and replay the original frozen grid on the existing intraday tape."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from etfquant.execution.phase4_grid import Case
from etfquant.execution.phase4_grid_audit import audit
from etfquant.execution.phase5_multiscale import aggregate, from_pinned
from etfquant.execution.phase5_sleeve import LongSleeve
from etfquant.execution.phase7_capital_scaling import load_sources
from etfquant.execution.phase4_grid import load as load_frozen
from etfquant.metrics import summarize

HERE = Path(__file__).resolve().parent
PRIOR = Path("results/phase4_grid/fee_sensitivity.csv")
CASES = {"original_grid": ("grid", .20, .01, 2000), "hold": ("direct_hold", 1., 0., 0),
         "static20": ("same_weight_hold", .20, 0., 0)}


def coarsen(sessions, minutes):
    frame = aggregate(from_pinned(sessions), minutes)
    bounded = {session.date: session for session in sessions}
    rows = []
    for day, parts in frame.groupby("date", sort=True):
        session = bounded[day]
        if len(parts) != 240 // minutes or abs(parts.close.iloc[-1] - session.bars[-1].close) > 1e-8:
            raise ValueError(f"Intraday aggregation failed {day}")
        bars = tuple(replace(
            session.bars[0], end=row.end, open=row.open, high=row.high, low=row.low,
            close=row.close, volume=row.volume, amount=None if pd.isna(row.amount) else row.amount,
            minutes=minutes,
        ) for row in parts.itertuples())
        rows.append(replace(session, bars=bars))
    return tuple(rows)


def replay(code, sessions, label, execution, collar, spec, mode, bps, minimum, ticks, capital):
    name, (kind, weight, spacing, qty) = spec
    portfolio = "A" if code == "510050" else "B"
    eid = f"{code}-{label}-{name}-{mode}-{bps:g}-{minimum:g}-{ticks}-{capital:g}"
    # The previous literature used exactly 2,000 shares at 100,000 yuan;
    # the separately labeled 5,000 yuan sensitivity scales to one lot.
    pos = qty * capital // 100000
    case = Case(eid, f"{portfolio}-10-2000-20", portfolio, kind, weight,
                spacing, pos, mode, bps, minimum)
    sleeve = LongSleeve(code, case, execution, capital, collar, ticks).run(sessions)
    checked = audit(sleeve, sessions)
    if not checked["passed"]:
        raise AssertionError(f"{eid}: {checked['details']}")
    snapshots = pd.DataFrame(sleeve.rows).set_index("date")
    receivable = pd.Series(0., index=snapshots.index)
    entitlements = {item["date"]: item["shares"] for item in sleeve.adjustments if item["type"] == "record"}
    for session in sessions:
        event = session.ex_action
        if event:
            days = (receivable.index >= event.ex) & (receivable.index < event.payment)
            receivable.loc[days] += entitlements.get(event.record, 0.) * event.cash
    nav = snapshots.cash + snapshots.market_value + receivable
    perf = summarize(SimpleNamespace(nav=nav, trades=pd.DataFrame(), initial_cash=capital))
    final = snapshots.iloc[-1]
    return dict(
        experiment_id=eid, symbol=code, sample=label, minutes=sessions[0].bars[0].minutes,
        start=nav.index[0], end=nav.index[-1], sessions=len(nav), strategy=name, mode=mode,
        fee_bps=bps, min_fee=minimum, slippage_ticks=ticks, initial_capital=capital, monthly=0,
        final_asset=float(nav.iloc[-1]), net_profit=float(nav.iloc[-1]) - capital,
        total_return=perf["cumulative"], annualized_return=perf["cagr"],
        max_drawdown=perf["max_drawdown"], sharpe=perf["sharpe"], sortino=perf["sortino"],
        calmar=perf["calmar"], annualized_volatility=perf["volatility"],
        max_drawdown_sessions=perf["max_drawdown_sessions"], trades=len(sleeve.book.fills),
        fees=final.commission_cumulative, avg_utilization=float((snapshots.market_value / nav).mean()),
        final_shares=final.shares, dividends=final.dividend_income, grid_realized=final.realized,
        audit_cash_error=checked["max_cash_error"], audit_nav_error=checked["max_nav_error"],
        phase4_asset_error=None,
    )


def run(out=HERE):
    native, execution, collar, _ = load_sources()
    _, _, raw, _ = load_frozen()
    samples = {(code, "half_5m"): tuple(sessions) for code, sessions in raw.items()}
    for code, sessions in raw.items():
        for minutes in (30, 60):
            samples[code, f"half_{minutes}m_from_5m"] = coarsen(sessions, minutes)
    for sample in ("year_30m", "year_60m"):
        samples["510050", f"{sample}_native"] = native[sample]

    prior = pd.read_csv(PRIOR)
    rows = []
    for (code, label), sessions in samples.items():
        base = ("base", 1.5, 0., 0, 100000)
        sensitivity = [
            ("conservative", 1.5, 0., 0, 100000), ("optimistic", 1.5, 0., 0, 100000),
            ("base", 1.5, 0., 1, 100000), ("base", 1.5, 5., 0, 100000),
            ("base", 1.5, 0., 0, 5000), ("base", 1.5, 5., 1, 5000),
        ] if label == "half_5m" else []
        for spec in CASES.items():
            for conditions in (base, *sensitivity):
                row = replay(code, sessions, label, execution, collar, spec, *conditions)
                if label == "half_5m" and spec[0] == "original_grid" and conditions == base:
                    key = ("A" if code == "510050" else "B") + "-10-2000-20"
                    ref = prior[prior.parameter_id.eq(key) & prior.bps.eq(1.5) & prior.minimum.eq(0)]
                    if len(ref) != 1:
                        raise ValueError(f"Frozen reference for {code} is unavailable")
                    error = row["final_asset"] - ref.final_asset.iloc[0]
                    if abs(error) > 1e-6:
                        raise AssertionError(f"Frozen original differs for {code}: {error}")
                    row["phase4_asset_error"] = error
                rows.append(row)
    pd.DataFrame(rows).to_csv(out / "minute_benchmark_results.csv", index=False,
                              encoding="utf-8-sig", float_format="%.10g")


if __name__ == "__main__":
    run()
