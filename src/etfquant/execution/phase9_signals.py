"""Causal transforms and the Phase 9 parameter universe."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Strategy:
    family: str
    values: tuple = ()

    @property
    def parameters(self):
        return dict(self.values)

    @property
    def key(self):
        return self.family + "-" + sha256(self.json.encode()).hexdigest()[:12]

    @property
    def json(self):
        return json.dumps(self.parameters, sort_keys=True, separators=(",", ":"))


def universe():
    def matrix(family, **fields):
        for values in product(*fields.values()):
            yield Strategy(family, tuple(zip(fields, values, strict=True)))

    yield Strategy("S0")
    yield from matrix("S1", period=(7, 14, 20, 30), multiple=(.25, .5, 1, 1.5, 2),
                      source=("bar", "daily"), refresh=("day", "fill"))
    yield from matrix("S2", step=(.0015, .0025, .0033, .005, .0075, .01, .015, .02))
    for entry, exit_ in product((10, 20, 55), (5, 10, 20)):
        if exit_ < entry:
            yield from matrix("S3", entry=(entry,), exit=(exit_,), stop=(0, 1, 2, 3),
                              target=(.2, .5, .8, 1))
    yield from matrix("S4", target=(.2, .4, .5, .6, .8), band=(.02, .05, .10, .15),
                      frequency=("bar", "day", "week", "month"))
    yield from matrix("S5", indicator=(
        *(f"ma{n}" for n in (10, 20, 30, 60, 120, 250)),
        *(f"ma{a}/{b}" for a, b in ((5, 20), (10, 30), (20, 60), (20, 120), (50, 200))),
        "macd", *(f"mom{n}" for n in (10, 20, 60, 120, 252))),
        up=(.2, .5, .8, 1), down=(0, .2))
    for mechanism, variants in {
        "A": ("half", "pause"), "B": ("half", "pause"), "C": (1.5, 2),
        "D": (.2, .4), "E": (.5, 1, 1.5),
    }.items():
        yield from matrix("S6", indicator=("ma20", "ma60", "ma120", "ma20/60", "adx_ma"),
                          mechanism=(mechanism,), variant=variants)
    yield from matrix("S7", confirmation=(1, 3, 5), up=("target", "grid"),
                      flat=("fixed", "atr"), down=(0, .2, "grid"))
    yield from matrix("S8", target=(0, .2, .5, 1))


def wilder(values, n):
    first = values.rolling(n).mean().first_valid_index()
    if first is None:
        return values * np.nan
    seeded = values.copy()
    seeded.loc[:first] = np.nan
    seeded.loc[first] = values.rolling(n).mean().loc[first]
    return seeded.ewm(alpha=1 / n, adjust=False).mean()


def true_range(high, low, previous):
    return pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)


def indicators(daily):
    # Forward adjustment. Today's factor only uses actions effective by today's open.
    conversion = (daily.close.shift() / daily.reference).fillna(1.).cumprod()
    close, high, low = (daily[k] * conversion for k in ("close", "high", "low"))
    tr = true_range(high, low, close.shift())
    data = {"close": close, "conversion": conversion}
    for n in (7, 14, 20, 30):
        data[f"atr{n}"] = wilder(tr, n)
    ma = {n: close.rolling(n).mean() for n in (5, 10, 20, 30, 50, 60, 120, 200, 250)}
    for n, value in ma.items():
        data[f"ma{n}"] = np.sign(close - value)
    for a, b in ((5, 20), (10, 30), (20, 60), (20, 120), (50, 200)):
        data[f"ma{a}/{b}"] = np.sign(ma[a] - ma[b])
    for n in (10, 20, 60, 120, 252):
        data[f"mom{n}"] = np.sign(close.pct_change(n))
    macd = close.ewm(span=12, adjust=False, min_periods=12).mean() - close.ewm(
        span=26, adjust=False, min_periods=26).mean()
    data["macd"] = np.sign(macd - macd.ewm(span=9, adjust=False, min_periods=9).mean())
    up, down = high.diff(), -low.diff()
    positive = wilder(up.where((up > down) & (up > 0), 0.), 14)
    negative = wilder(down.where((down > up) & (down > 0), 0.), 14)
    denominator = positive + negative
    adx = wilder(100 * (positive - negative).abs().div(denominator.where(denominator.ne(0))), 14)
    direction = data["ma60"]
    data["adx_ma"] = direction.where(adx.ge(25) & direction.eq(np.sign(ma[60].diff(5))), 0)
    for n in (10, 20, 55):
        data[f"break{n}"] = high > high.shift().rolling(n).max()
    for n in (5, 10, 20):
        data[f"exit{n}"] = low < low.shift().rolling(n).min()
    data["high"] = high
    data["low"] = low
    momentum = close.pct_change(20)
    bandwidth = 4 * close.rolling(20).std(ddof=0) / ma[20]
    atr_rate = data["atr14"] / close
    trending = adx.ge(25) & bandwidth.ge(.06) & atr_rate.ge(.008)
    slope = ma[60].pct_change(5)
    data["state"] = np.select(
        [trending & direction.gt(0) & slope.gt(0) & momentum.gt(.02),
         trending & direction.lt(0) & slope.lt(0) & momentum.lt(-.02)], [1, -1], default=0)
    data["atr_rate"] = atr_rate
    data["momentum"] = close.pct_change(60)
    frame = pd.DataFrame(data, index=daily.index)
    frame["asof"] = frame.index + pd.Timedelta(hours=15)
    return frame


def bar_atr(sessions, daily):
    tape = pd.DataFrame([(s.date, b.high, b.low, b.close, s.reference)
                         for s in sessions for b in s.bars if b.volume],
                        columns=["date", "high", "low", "close", "reference"])
    factor = tape.date.map(daily.conversion)
    previous = tape.close.shift() * factor.shift()
    previous = previous.where(tape.date.eq(tape.date.shift()), tape.reference * factor)
    tr = true_range(tape.high * factor, tape.low * factor, previous)
    values = pd.DataFrame({f"bar{n}": wilder(tr, n) for n in (7, 14, 20, 30)})
    return values.groupby(tape.date).last()


def execution_signals(daily, bars=None):
    frame = daily.copy()
    if bars is not None:
        frame = frame.join(bars)
    frame = frame.shift()
    # Current conversion is determined by the published action effective at this open.
    frame["raw_factor"] = daily.conversion
    return frame
