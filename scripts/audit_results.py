"""Independently reconcile primary trade, share, cash and NAV ledgers."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from etfquant.data import Market
from etfquant.experiments import CLASSIC, TABLES, TRADES, read_config


def audit():
    market = Market.load()
    options = read_config()["execution"]
    start_cash = options["initial_cash"]
    unit_nav = pd.read_csv(TABLES / "nav.csv", index_col="date", parse_dates=True)
    raw = market.fields
    codes = raw["close"].columns
    turnover_caps = raw["volume"].rolling(20, min_periods=10).median().shift(1)
    last_close = raw["close"].ffill()
    rows = []
    for model in CLASSIC:
        trades = pd.read_csv(TRADES / f"{model}.csv", dtype={"code": str},
                             parse_dates=["date", "signal_date"])
        orders = pd.read_csv(TRADES / f"{model}_orders.csv", dtype={"code": str},
                             parse_dates=["date", "signal_date"])
        published_weights = pd.read_csv(TABLES / f"{model}_weights.csv", index_col="date",
                                        parse_dates=True)[codes]
        holdings = pd.Series(0., index=codes)
        cash = start_cash
        residual, weight_residual = [], []
        reports = {day: g for day, g in trades.groupby("date", sort=False)}
        for date in unit_nav.index:
            dividend = raw["dividend"].loc[date].fillna(0.)
            cash += float(holdings @ dividend)
            holdings *= raw["split"].loc[date].fillna(1.)
            day_trades = reports.get(date)
            if day_trades is not None:
                for item in day_trades.itertuples(index=False):
                    assert item.signal_date < date and item.signal_date in market.sessions
                    assert np.isclose(raw["open"].at[date, item.code], item.open)
                    assert raw["volume"].at[date, item.code] > 0
                    cap = turnover_caps.at[date, item.code] * options["participation"]
                    assert item.shares <= cap + 1e-7
                    assert np.isclose(item.gross, item.shares * item.price)
                    expected_fee = max(options["minimum_commission"],
                                       item.gross * options["commission_bps"] / 10_000)
                    assert abs(item.commission - expected_fee) < 1e-7
                    if item.side == "buy":
                        assert item.shares % 100 == 0
                        assert item.price >= item.open
                        holdings[item.code] += item.shares
                        cash -= item.gross + item.commission
                    else:
                        assert item.price <= item.open
                        holdings[item.code] -= item.shares
                        cash += item.gross - item.commission
                    assert abs(item.slippage - item.shares * abs(item.price - item.open)) < 1e-7
                    assert cash >= -1e-7 and holdings.min() >= -1e-7
                    assert abs(cash - item.cash_after) < 1e-6
            marks = last_close.loc[date].fillna(0.)
            equity = cash + float(holdings @ marks)
            residual.append(abs(equity - float(unit_nav.at[date, model]) * start_cash))
            weight_residual.append(((holdings * marks) / equity - published_weights.loc[date]).abs().max())
        assert max(residual) < 1e-6, (model, max(residual))
        assert max(weight_residual) < 1e-8
        assert orders.empty or orders.signal_date.lt(orders.date).all()
        rows.append({"model": model, "trades_checked": len(trades),
                     "sessions_checked": len(residual), "max_nav_residual_cny": max(residual),
                     "max_weight_residual": max(weight_residual),
                     "reject_and_retry_events": len(orders)})
    path = Path("results/ledger_audit.json")
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Reconciled {len(rows)} models ({sum(x['trades_checked'] for x in rows)} trades)")


if __name__ == "__main__":
    audit()
