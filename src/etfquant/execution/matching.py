"""Deterministic fills under explicit OHLCV assumptions."""
from dataclasses import dataclass
from functools import cached_property
import math

import pandas as pd

from ..backtest import lot_floor, tick_round
from .oms import EPS


BAR_MINUTES = (5, 10, 15, 30, 60)
SESSION_OPEN_MINUTES = (9 * 60 + 30, 13 * 60)
DAILY_OPEN_TO_CLOSE = 330


@dataclass(frozen=True)
class Candle:
    code: str
    end: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float | None = None
    minutes: int = 5

    @cached_property
    def start(self):
        return self.end - pd.Timedelta(minutes=self.minutes)


@dataclass(frozen=True)
class Assumption:
    liquidity_scale: float
    through_ticks: int
    allow_touch: bool
    touch_scale: float
    gap_improvement: bool


ASSUMPTIONS = {
    "optimistic": Assumption(1., 0, True, .5, True),
    "base": Assumption(.65, 1, False, 0., True),
    "conservative": Assumption(.30, 2, False, 0., False),
}


def candidate(order, candle, lower, upper, assumption, tick, slippage_bps):
    buy = order.side == 1
    # Without a queue feed, do not buy at an upper-limit open or sell at a lower-limit open.
    if (buy and candle.open >= upper - EPS) or (not buy and candle.open <= lower + EPS):
        return None
    lo, hi = max(candle.low, lower), min(candle.high, upper)
    if lo > hi or not lo - EPS <= candle.open <= hi + EPS:
        return None
    if order.active:
        # Active order with a protective cap. Proxy fill at the eligible open plus adverse slippage.
        raw = candle.open * (1 + order.side * slippage_bps / 10_000)
        price = min(hi, max(lo, tick_round(raw)))
        if order.side * (price - order.limit) > EPS:
            return None
        return price, 1.

    penetration = order.limit - candle.low if buy else candle.high - order.limit
    if penetration < -EPS:
        return None
    if penetration <= EPS:
        if not assumption.allow_touch:
            return None
        scale = assumption.touch_scale
    else:
        if penetration + EPS < assumption.through_ticks * tick:
            return None
        scale = 1.
    favorable_gap = order.side * (candle.open - order.limit) < -EPS
    if favorable_gap and assumption.gap_improvement:
        price = candle.open
    elif favorable_gap and (order.limit < lo or order.limit > hi):
        # The limit is outside all prints. Use the least favorable observable price.
        price = hi if buy else lo
    else:
        price = order.limit
    if not lo - EPS <= price <= hi + EPS:
        return None
    return price, scale


class Matcher:
    """Consume closed bar batches once. Historical and paper live use the same method."""
    def __init__(self, book, mode="base", *, skip_two_sided=False, adverse_ticks=0, daily=False):
        self.book = book
        self.assumption = ASSUMPTIONS[mode]
        self.skip_two_sided = skip_two_sided
        self.adverse_ticks = adverse_ticks
        if daily and not skip_two_sided:
            raise ValueError("Daily matching requires ambiguous two-sided fills to be skipped")
        self.daily = daily

    def on_bars(self, bars):
        bars = tuple(bars)
        if not bars:
            raise ValueError("An empty bar batch cannot advance the clock")
        at = bars[0].end
        minute = at.hour * 60 + at.minute
        width = bars[0].minutes
        on_grid = (width == DAILY_OPEN_TO_CLOSE and minute == 15 * 60 if self.daily else
                   width in BAR_MINUTES and any(0 < minute - start <= 120 and (minute - start) % width == 0
                                                for start in SESSION_OPEN_MINUTES))
        if not on_grid or at != at.floor("min"):
            raise ValueError("Bar end is outside the exchange grid for its period")
        if self.book.last_bar is not None and at <= self.book.last_bar:
            raise ValueError("Duplicate or out-of-order bar batch")
        if (any(b.end != at or b.minutes != width for b in bars) or len({b.code for b in bars}) != len(bars)
                or at.normalize() != self.book.day):
            raise ValueError("Bars must represent unique instruments at one active session time")
        for b in bars:
            if (not all(math.isfinite(x) for x in (b.open, b.high, b.low, b.close, b.volume))
                    or b.volume < 0 or min(b.low, b.open, b.close) <= 0
                    or not b.low <= min(b.open, b.close) <= max(b.open, b.close) <= b.high):
                raise ValueError("Invalid candle")
        self.book.advance(at)
        available = {b.code: b for b in bars}
        orders = sorted(self.book.working(), key=lambda o: (o.side, o.submitted_at, o.order_id))
        capacity = {}
        execution = self.book.execution
        offers = []
        sides = {}
        for order in orders:
            candle = available.get(order.code)
            if candle is None or not candle.volume or order.submitted_at > candle.start or order.expires_at < at:
                continue
            total_cap = candle.volume * execution.participation * self.assumption.liquidity_scale
            capacity.setdefault(order.code, total_cap)
            lower, upper = self.book.bands[order.code]
            tick = self.book.rules[order.code].tick
            offer = candidate(order, candle, lower, upper, self.assumption, tick, execution.slippage_bps)
            if offer is None:
                continue
            price, queue_scale = offer
            if self.adverse_ticks:
                shift = self.adverse_ticks * tick
                if not order.active:
                    penetration = (order.limit - candle.low if order.side == 1
                                   else candle.high - order.limit)
                    if penetration + EPS < self.assumption.through_ticks * tick + shift:
                        continue
                if order.side == 1:
                    price = min(order.limit, upper, candle.high, tick_round(price + shift))
                else:
                    price = max(order.limit, lower, candle.low, tick_round(price - shift))
            offers.append((order, candle, price, queue_scale, total_cap))
            if self.skip_two_sided and min(total_cap * queue_scale, order.remaining) >= execution.lot:
                sides.setdefault(order.code, set()).add(order.side)
        for order, candle, price, queue_scale, total_cap in offers:
            if len(sides.get(order.code, ())) > 1:
                continue
            room = capacity[order.code]
            quota = min(room, total_cap * queue_scale, order.remaining)
            position = self.book.positions.get(order.code)
            odd_close = (order.side == -1 and position is not None
                         and abs(order.remaining - position.shares) < EPS
                         and quota >= order.remaining - EPS)
            qty = order.remaining if odd_close else lot_floor(quota, execution.lot)
            if qty and self.book.fill(order, candle, qty, price):
                capacity[order.code] -= qty

        for order in self.book.working():
            if order.expires_at <= at:
                self.book.finish(order, at, "expired", "deadline")
        self.book.last_bar = at
