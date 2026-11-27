"""Clock, marks, and point-in-time features from the pinned Phase 2 tape."""
from dataclasses import dataclass
from functools import lru_cache
import tomllib

import numpy as np
import pandas as pd

from ..execution.paired import TaskMarket, FIVE

OUT = "results/phase3"
MODELS = {"ma": "Dual MA", "rsi": "RSI", "bands": "Bollinger", "macd": "MACD", "ppo": "PPO"}
BASELINES = {"etf": "CSI 300 ETF", "equal": "Eligible ETF Equal", "dual": "Phase 1 Dual Momentum",
             "minvar": "Phase 1 MinVar", "hrp": "Phase 1 HRP", "cash": "Cash"}


def config(path="configs/phase3.toml"):
    with open(path, "rb") as f:
        return tomllib.load(f)


@dataclass(frozen=True)
class Day:
    date: pd.Timestamp
    asof: pd.Timestamp
    rules: dict
    refs: dict
    actions: dict


class MarketClock:
    def __init__(self, inputs):
        self.inputs = inputs
        self.codes = inputs.codes
        self.lookup = {c: i for i, c in enumerate(self.codes)}
        self.dates = pd.DatetimeIndex(inputs.ends)
        self.ends = tuple(end for day in self.dates for end in inputs.ends[day])
        self.starts = tuple(end - FIVE for end in self.ends)
        self.bars = tuple(tuple(bar for code in self.codes
                                if (bar := inputs.grid[day][code][slot]) is not None)
                          for day in self.dates for slot in range(48))
        self.days = []
        n, m = len(self.ends), len(self.codes)
        self.raw = np.full((n, m), np.nan)
        self.volume = np.zeros((n, m))
        self.candle_range = np.zeros((n, m))
        self.candle_body = np.zeros((n, m))
        self.adjusted = np.full((n, m), np.nan)
        self.mark_before = np.zeros((n, m))
        self.marks = np.zeros((n, m))
        self.age = np.full((n, m), 10_000, dtype=np.int32)
        scale, prior_age, last_marks = np.ones(m), np.full(m, 10_000), np.zeros(m)
        daily = inputs.daily
        for d, date in enumerate(self.dates):
            asof, refs = inputs.references[date]
            splits = daily.market.fields["split"].loc[date].fillna(1.).reindex(self.codes).to_numpy()
            cash = daily.market.fields["dividend"].loc[date].fillna(0.).reindex(self.codes).to_numpy()
            actions = {code: (float(splits[i]), float(cash[i])) for i, code in enumerate(self.codes)
                       if splits[i] != 1. or cash[i]}
            self.days.append(Day(date, asof, {c: daily.rule(c, date) for c in self.codes}, refs, actions))
            # Existing past marks are adjusted by today's known effective distributions.
            day_mark = np.array([refs[c] for c in self.codes], dtype=float)
            ratio = np.divide(day_mark * splits + cash, day_mark, out=splits.copy(), where=day_mark > 0)
            scale *= np.where(np.isfinite(ratio) & (ratio > 0), ratio, 1.)
            last_marks = np.where(np.isfinite(day_mark) & (day_mark > 0), day_mark, last_marks)
            for i in range(d * 48, (d + 1) * 48):
                self.mark_before[i] = last_marks
                for bar in self.bars[i]:
                    j = self.lookup[bar.code]
                    if bar.volume > 0:
                        self.raw[i, j], self.volume[i, j] = bar.close, bar.volume
                        self.candle_range[i,j] = (bar.high - bar.low) / bar.close
                        self.candle_body[i,j] = (bar.close - bar.open) / bar.open
                live = np.isfinite(self.raw[i])
                last_marks = np.where(live, self.raw[i], last_marks)
                self.adjusted[i] = self.raw[i] * scale
                prior_age = np.where(live, 0, prior_age + 1)
                self.marks[i], self.age[i] = last_marks, prior_age
        self.index = pd.DatetimeIndex(self.ends)
        self.features = self.feature_cube()

    @classmethod
    def load(cls, cfg):
        return cls(TaskMarket.load(cfg["data"]["tape_sha256"]))

    def interval(self, bounds):
        days = np.flatnonzero(self.dates.to_series().between(*bounds).to_numpy())
        if not len(days):
            raise ValueError("Empty session interval")
        return int(days[0] * 48), int((days[-1] + 1) * 48)

    def allowed(self, pool):
        if pool == "all":
            return np.ones(len(self.codes), dtype=bool)
        group = self.inputs.daily.info.risk_group.reindex(self.codes)
        return group.isin(["A", "C"]).to_numpy()

    def apply(self, fn, source=None):
        """Compute indicators on strictly trailing observed prints. Carry statistic only."""
        arr = self.adjusted if source is None else source
        work = []
        for col in arr.T:
            series = pd.Series(col).dropna()
            work.append(fn(series).reindex(range(len(arr))).ffill().to_numpy())
        return np.stack(work, axis=1)

    @lru_cache(maxsize=None)
    def ma(self, n):
        return self.apply(lambda s: s.rolling(n).mean())

    @lru_cache(maxsize=None)
    def ema(self, n):
        return self.apply(lambda s: s.ewm(span=n, min_periods=n, adjust=False).mean())

    @lru_cache(maxsize=None)
    def std(self, n):
        return self.apply(lambda s: s.rolling(n).std(ddof=0))

    @lru_cache(maxsize=None)
    def rsi(self, n):
        def calculate(s):
            delta = s.diff()
            pos = delta.clip(lower=0).ewm(alpha=1/n, min_periods=n, adjust=False).mean()
            neg = (-delta.clip(upper=0)).ewm(alpha=1/n, min_periods=n, adjust=False).mean()
            return (100 * pos / (pos + neg)).mask(pos.eq(0) & neg.eq(0), 50)
        return self.apply(calculate)

    @lru_cache(maxsize=None)
    def macd(self, short, long, smooth):
        dif = self.ema(short) - self.ema(long)
        observed = np.where(np.isfinite(self.adjusted), dif, np.nan)
        dea = self.apply(lambda s: s.ewm(span=smooth, min_periods=smooth, adjust=False).mean(), observed)
        return dif, dea

    def feature_cube(self):
        close = self.apply(lambda s: s)
        self.signal_mark = close
        ret = [self.apply(lambda s, n=n: s.pct_change(n)) for n in (1, 3, 12, 48)]
        vol_base = self.apply(lambda s: s.shift(1).rolling(48, min_periods=10).median(),
                              np.where(self.volume > 0, self.volume, np.nan))
        norm_vol = np.log1p(np.divide(self.volume, vol_base, out=np.zeros_like(self.volume),
                                       where=vol_base > 0))
        z = (close - self.ma(24)) / np.maximum(self.std(24), 1e-8)
        dif, dea = self.macd(12, 26, 9)
        risk = self.apply(lambda s: s.pct_change().rolling(24).std())
        cube = np.stack([ret[0]*100, ret[1]*100, ret[2]*50, ret[3]*20, norm_vol / 3,
                         (self.ma(8) / self.ma(32) - 1)*100, (self.rsi(14)-50)/50,
                         z / 3, dif / close * 100, (dif-dea) / close * 100, risk*100,
                         np.minimum(self.age, 48)/48, self.candle_range*100,
                         self.candle_body*100], axis=2)
        self.market_return = np.nan_to_num(ret[3]).mean(axis=1)
        self.breadth = (ret[2] > 0).mean(axis=1)
        return np.clip(np.nan_to_num(cube, nan=0., posinf=10., neginf=-10.), -10, 10).astype(np.float32)
