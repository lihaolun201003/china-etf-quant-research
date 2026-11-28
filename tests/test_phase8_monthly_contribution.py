import pandas as pd
import pytest

from etfquant.backtest import Execution, Rule
from etfquant.execution.matching import Candle
from etfquant.execution.phase4_grid import Session
from etfquant.execution import phase8_monthly_contribution as phase8


def sessions(prices, volumes):
    dates = pd.to_datetime(["2025-12-30", "2025-12-31", "2026-01-05", "2026-02-02"])
    for date, prior, price, volume, reference in zip(
        dates, [pd.Timestamp("2025-12-29"), *dates[:-1]], prices, volumes,
        [prices[0], *prices[:-1]], strict=True
    ):
        close = date + pd.Timedelta(hours=15)
        bar = Candle("510050", close, price, price, price, price, volume)
        yield Session(date, prior + pd.Timedelta(hours=15), bar.start, close, Rule(.1, False), reference, (bar,))


def test_grid_resize_expires_partial_without_changing_anchor():
    days = tuple(sessions([3, 3, 2.98, 2.98], [1_000_000, 1_000_000, 16_000, 1_000_000]))
    phase8.init_worker({"half_5m": days}, Execution(slippage_bps=0), 10)
    summary, audit, daily, month, flows, resizes, orders, fills = phase8.evaluate(
        ("half_5m", 5000, "contributed", (1.5, 0))
    )
    buys = [o for o in orders if o["side"] == 1 and not o["active"] and o["filled"]]
    assert [(o["qty"], o["filled"], o["status"]) for o in buys] == [
        (200, 100, "expired"), (300, 300, "filled")
    ]
    assert [r["new_qty"] for r in resizes] == [200, 300]
    assert daily[2]["anchor"] == pytest.approx(daily[1]["anchor"])
    assert summary["total_principal"] == 15_000
    assert audit["passed"]


def test_equity_resize_pauses_and_resumes_on_known_monthly_marks():
    days = tuple(sessions([3, 2.9, 3.1, 3.1], [1_000_000] * 4))
    phase8.init_worker({"half_5m": days}, Execution(slippage_bps=0), 10)
    summary, audit, daily, month, flows, resizes, orders, fills = phase8.evaluate(
        ("half_5m", 0, "equity", (1.5, 0))
    )
    assert not flows
    assert [r["new_qty"] for r in resizes] == [0, 100]
    assert not any(o["submitted_at"].normalize() == days[2].date for o in orders)
    assert daily[2]["anchor"] == pytest.approx(daily[1]["anchor"])
    assert summary["twr"] == pytest.approx(summary["net_profit"] / 5000)
    assert audit["passed"]


def test_cash_contributions_have_zero_investment_return():
    days = tuple(sessions([3, 2.9, 3.1, 3.1], [1_000_000] * 4))
    phase8.init_worker({"half_5m": days}, Execution(slippage_bps=0), 10)
    summary, audit, *_ = phase8.evaluate(("half_5m", 1000, "cash", (1.5, 5)))
    assert summary["final_asset"] == 7000
    assert summary["contribution_count"] == 2
    for field in ("net_profit", "twr", "xirr", "max_drawdown"):
        assert summary[field] == pytest.approx(0.)
    assert audit["passed"]
