"""Frozen unadjusted ETF bars, cash-action dates and causal signal prices."""

from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from etfquant.data import DB, PRICES, validate


DIRECTORY = Path(__file__).resolve().parent
SAMPLE_END = pd.Timestamp("2026-11-27")
LISTINGS = {"510050": pd.Timestamp("2005-02-23"), "510300": pd.Timestamp("2012-05-28")}
EVENT_DATES = ["published_date", "record_date", "ex_date", "pay_date"]


@lru_cache(maxsize=1)
def _events():
    events = pd.read_csv(DIRECTORY / "dividend_events.csv", dtype={"code": str}, parse_dates=EVENT_DATES)
    valid = (
        events[EVENT_DATES].notna().all(axis=1)
        & events.published_date.lt(events.record_date)
        & events.record_date.lt(events.ex_date)
        & events.ex_date.le(events.pay_date)
        & events.cash.gt(0)
        & np.isfinite(events.cash)
        & events.split.eq(1)
    )
    if not valid.all() or events.duplicated(["code", "ex_date"]).any():
        raise ValueError("Invalid or duplicate cash distribution")
    return events.sort_values(["code", "ex_date"])


def load_dividends(symbol):
    """Return verified cash actions, including the 2026 notice after the sample end."""
    if symbol not in LISTINGS:
        raise KeyError(symbol)
    events = _events()
    return events.loc[events.code.eq(symbol)].reset_index(drop=True)


def signal_prices(quotes, cash):
    """Chain per-bar total returns, with distributions recognized only on the ex-date."""
    previous_close = quotes.close.shift()
    gross = (quotes.close + cash) / previous_close
    signal_close = gross.fillna(1.0).cumprod() * quotes.close.iloc[0]
    base = (signal_close.shift() / previous_close).fillna(1.0)
    return quotes[PRICES].add(cash, axis=0).mul(base, axis=0).add_prefix("signal_")


@lru_cache(maxsize=2)
def _market(symbol):
    start = LISTINGS[symbol]
    with duckdb.connect(str(DB), read_only=True) as conn:
        raw = conn.execute(
            """SELECT date, open, high, low, close, volume, amount, source,
                      reference, dividend, split, return_index
               FROM bars WHERE code = ? AND date BETWEEN ? AND ? ORDER BY date""",
            [symbol, start, SAMPLE_END],
        ).df()
        sessions = pd.DatetimeIndex(conn.execute(
            "SELECT date FROM sessions WHERE date BETWEEN ? AND ? ORDER BY date",
            [start, SAMPLE_END],
        ).df().date)
    clean, checks = validate(raw)
    if checks["rejected"] or clean.empty or clean.date.iloc[0] != start or clean.date.iloc[-1] != SAMPLE_END:
        raise ValueError(f"{symbol} has invalid or incomplete daily input: {checks}")
    quotes = clean.set_index("date")
    if len(quotes.index.difference(sessions)):
        raise ValueError(f"{symbol} has quotes outside the exchange sessions")
    actions = load_dividends(symbol).set_index("ex_date").loc[start:SAMPLE_END]
    if len(actions.index.difference(quotes.index)):
        raise ValueError(f"{symbol} has an ex-date without a tradable daily price")
    if len(pd.DatetimeIndex(actions.record_date).difference(quotes.index)):
        raise ValueError(f"{symbol} has an entitlement date without a daily bar")
    cash = actions.cash.reindex(quotes.index, fill_value=0.0)
    if not np.allclose(quotes.dividend, cash, rtol=0, atol=1e-8) or not quotes.split.eq(1).all():
        raise ValueError(f"{symbol} corporate actions disagree with the frozen vendor factor")
    reference = quotes.close.shift() - cash
    if not np.allclose(quotes.reference, reference, rtol=0, atol=1e-8, equal_nan=True):
        raise ValueError(f"{symbol} price-band reference disagrees with verified actions")
    signals = signal_prices(quotes, cash)
    if not np.allclose(signals.signal_close / quotes.close.iloc[0], quotes.return_index):
        raise ValueError(f"{symbol} reconstructed close returns disagree with project data")
    return quotes.drop(columns=["return_index"]).join(signals)


def load_market(symbol):
    """Load a copy of daily raw and total-return signal OHLC, indexed by trading date."""
    return _market(symbol).copy()
