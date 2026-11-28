"""Grid regressions for session rollover and unknowable intrabar ordering."""
import pandas as pd
import pytest

from etfquant.backtest import Execution, Rule
from etfquant.execution.matching import Candle
from etfquant.execution.phase4_grid import Case, Session, Sleeve
from etfquant.execution.phase4_grid_audit import audit


CODE = "510050"


def session(date, prices):
    day = pd.Timestamp(date)
    opening = day + pd.Timedelta(hours=9, minutes=30)
    closing = day + pd.Timedelta(hours=15)
    ends = [opening + pd.Timedelta(minutes=i * 5) for i in range(1, len(prices))] + [closing]
    bars = tuple(Candle(CODE, end, opening_price, high, low, closing_price, volume)
                 for end, (opening_price, high, low, closing_price, volume)
                 in zip(ends, prices, strict=True))
    return Session(day, day - pd.Timedelta(hours=9), opening, closing, Rule(.1, False), 4., bars)


def replay(sessions, mode="base"):
    case = Case("test", "test", "A", "grid", .2, .03, 200, mode)
    execution = Execution(commission_bps=0, minimum_commission=0, slippage_bps=0)
    return Sleeve(CODE, case, execution, 100_000, 10).run(sessions)


def test_partial_rolls_overnight_and_improved_fill_keeps_the_limit_anchor():
    sessions = [
        session("2026-06-01", [(4., 4.01, 3.99, 4., 10_000_000),
                                (3.95, 3.96, 3.94, 3.95, 20_000)]),
        session("2026-06-02", [(3.94, 3.96, 3.93, 3.94, 10_000_000),
                                (3.95, 3.98, 3.95, 3.96, 10_000_000)]),
    ]
    grid = replay(sessions)
    fills = grid.book.fills
    assert [(f["side"], f["qty"], f["price"]) for f in fills[1:]] == [(1, 100, 3.95), (1, 100, 3.94)]
    buys = [o for o in grid.book.orders.values() if o.parent_id == "grid-0-1"]
    assert [(o.qty, o.filled, o.limit) for o in buys] == [(200, 100, 3.97), (100, 100, 3.97)]
    assert grid.anchor == 3.97
    new_orders = [o for o in grid.book.orders.values() if o.parent_id.startswith("grid-1-")]
    assert {o.limit for o in new_orders} == {3.94, 4.}
    assert all(o.submitted_at >= fills[-1]["at"] for o in new_orders)
    assert audit(grid, sessions)["passed"]


@pytest.mark.parametrize("mode", ["base", "optimistic", "conservative"])
def test_ambiguity_never_chooses_a_grid_side(mode):
    sessions = [
        session("2026-06-01", [(4., 4.01, 3.99, 4., 10_000_000)]),
        session("2026-06-02", [(4., 4.06, 3.94, 4., 10_000_000)]),
    ]
    grid = replay(sessions, mode)
    assert len(grid.book.fills) == 1
    assert grid.anchor == 4.
    assert audit(grid, sessions)["passed"]
