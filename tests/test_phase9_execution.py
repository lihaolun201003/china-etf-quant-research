"""Regressions for the daily matcher and the Phase 9 audit."""
import math

import pandas as pd
import pytest

from etfquant.backtest import Execution, Rule
from etfquant.execution.matching import Candle, DAILY_OPEN_TO_CLOSE, Matcher
from etfquant.execution.phase4_grid import Session
from etfquant.execution.phase9_audit import Decisions
from etfquant.execution.phase9_replay import StrategySleeve
from etfquant.execution.phase9_signals import Strategy


def daily(day, high, low):
    date = pd.Timestamp(day)
    close = date + pd.Timedelta(hours=15)
    bar = Candle("510050", close, 4., high, low, 4., 5_000_000, minutes=DAILY_OPEN_TO_CLOSE)
    return Session(date, close - pd.Timedelta(days=1), bar.start, close, Rule(.1, False), 4., (bar,))


def test_daily_grid_skips_ambiguity_and_keeps_one_fill_per_day():
    dates = (daily("2024-02-27", 4.02, 3.98), daily("2024-02-28", 4.02, 3.98),
             daily("2024-02-29", 4.0, 3.98))
    signals = {s.date: {"asof": s.asof} for s in dates}
    engine = Execution(slippage_bps=0.)
    sleeve = StrategySleeve("test", Strategy("S0"), engine, 5000, 10, 0, (1.5, 0, 0), signals, {}).run(dates)
    fills = sleeve.book.fills
    assert [f["at"] for f in fills] == [dates[0].close_at, dates[2].close_at]
    assert fills[-1]["price"] == 3.99
    assert sleeve.anchor == 3.99
    with pytest.raises(ValueError, match="ambigu"):
        Matcher(sleeve.book, daily=True)


def test_independent_rounding_preserves_reference_just_below_half_tick():
    assert Decisions.round_price(math.nextafter(1.0995, 0), .001) == pytest.approx(1.099)
    assert Decisions.round_price(1.0995, .001) == pytest.approx(1.1)
