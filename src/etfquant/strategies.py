"""Strategy signals consume only the history included in their context."""
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import pandas as pd

from . import portfolio as p


@dataclass
class Context:
    date: pd.Timestamp
    asof: pd.Timestamp
    history: pd.DataFrame
    eligible: list[str]
    defensive: str | None = None

    @property
    def prices(self):
        return self.history.reindex(columns=self.eligible)


Signal = Callable[[Context], pd.Series]


def empty():
    return pd.Series(dtype=float)


def equal(codes):
    return pd.Series(1 / len(codes), index=codes) if len(codes) else empty()


def defensive(ctx):
    return pd.Series({ctx.defensive: 1.}) if ctx.defensive else empty()


def fill_defensive(w, ctx):
    rest = max(0., 1 - w.sum())
    if ctx.defensive and rest > 1e-12:
        w.loc[ctx.defensive] = w.get(ctx.defensive, 0.) + rest
    return w


def momentum(prices, days):
    if len(prices) <= days:
        return empty()
    return (prices.iloc[-1] / prices.iloc[-days - 1] - 1).dropna()


def buy_hold(ctx):
    if not ctx.eligible:
        return empty()
    code = "510300" if "510300" in ctx.eligible else ctx.eligible[0]
    return pd.Series({code: 1.})


def dual_ma(ctx, short=20, long=120, fallback=False):
    if not 0 < short < long:
        raise ValueError("Require 0 < short < long")
    prices = ctx.prices.tail(long)
    if len(prices) < long or prices.empty:
        return defensive(ctx) if fallback else empty()
    ok = prices.notna().all() & prices.tail(short).mean().gt(prices.mean())
    w = equal(prices.columns)[ok]
    return fill_defensive(w, ctx) if fallback else w


def faber(ctx, months=10):
    prices = ctx.prices.resample("ME").last()
    completed = prices.loc[prices.index.to_period("M") < ctx.date.to_period("M")].tail(months)
    if len(completed) < months or completed.empty:
        return defensive(ctx)
    ok = completed.notna().all() & completed.iloc[-1].gt(completed.mean())
    return fill_defensive(equal(prices.columns)[ok], ctx)


def dual_momentum(ctx, lookback=252, top_k=1, hurdle=0., use_defensive_hurdle=False):
    scores = momentum(ctx.prices, lookback).sort_values(ascending=False, kind="stable")
    if use_defensive_hurdle and ctx.defensive:
        proxy = momentum(ctx.history[[ctx.defensive]], lookback)
        hurdle = float(proxy.iloc[0]) if len(proxy) else hurdle
    accepted = scores.head(top_k)
    # Each selected sleeve that fails the absolute test is assigned to defense.
    weights = equal(accepted.index)[accepted.gt(hurdle)]
    return fill_defensive(weights, ctx)


def allocate(ctx, family, lookback=126, cap=1., method="min_var",
             shrink=True, risk_aversion=3., confidence=.25, views="momentum"):
    mu, cov = p.moments(ctx.prices, lookback, shrink)
    if cov.empty:
        return empty()
    if family == "05":
        return p.optimize(mu, cov, method, cap, risk_aversion)
    if family == "06":
        return p.risk_parity(cov)
    if family == "inverse_vol":
        return p.inverse_volatility(cov)
    if family == "08":
        return p.hrp(cov)[0]
    prior = equal(cov.index)
    # Equal proxy for market weights. Absolute views are trailing realized returns,
    # winsorized by a predeclared band, with no forward-return labels.
    q = momentum(ctx.prices.reindex(columns=cov.index), 126).mul(2).clip(-.25, .25)
    posterior, adjusted_cov = p.black_litterman(
        cov, prior, q if views == "momentum" else None, confidence, risk_aversion=risk_aversion)
    return p.optimize(posterior, adjusted_cov, "utility", cap, risk_aversion)


def reference_300(ctx):
    return pd.Series({"510300": 1.}) if "510300" in ctx.eligible else empty()


def stock_bond(ctx):
    legs = {"510300": .6, "511010": .4}
    return pd.Series({code: w for code, w in legs.items() if code in ctx.eligible}, dtype=float)


NAMES = {
    "00": "Buy & Hold", "01": "Equal Weight", "02": "Dual MA",
    "03": "Faber", "04": "Dual Momentum", "05": "Markowitz MinVar",
    "06": "Risk Parity", "07": "Black-Litterman", "08": "HRP",
    "inverse_vol": "Inverse Volatility", "momentum_top3": "Dual Momentum Top 3",
    "max_sharpe": "Markowitz Max Sharpe", "bl_prior": "Black-Litterman Prior Only",
    "cash": "Cash", "etf300": "CSI 300 ETF Buy & Hold", "stock_bond": "60/40 ETF",
    "index300_price": "CSI 300 Price Index", "indexall_price": "CSI All Share Price Index",
}

DEFAULTS = {
    "02": {"short": 20, "long": 120, "fallback": False},
    "03": {"months": 10},
    "04": {"lookback": 252, "top_k": 1, "hurdle": 0., "use_defensive_hurdle": False},
    "momentum_top3": {"lookback": 252, "top_k": 3, "hurdle": 0., "use_defensive_hurdle": False},
    "05": {"lookback": 126, "method": "min_var", "cap": 1., "shrink": True, "risk_aversion": 3.},
    "06": {"lookback": 126, "shrink": True},
    "07": {"lookback": 126, "cap": 1., "confidence": .25, "views": "momentum", "risk_aversion": 3.},
    "08": {"lookback": 126, "shrink": True},
    "inverse_vol": {"lookback": 126},
    "max_sharpe": {"lookback": 126, "method": "max_sharpe", "cap": 1.},
    "bl_prior": {"lookback": 126, "views": "none", "cap": 1.},
}


def signal(model, params=None):
    merged = {**DEFAULTS.get(model, {}), **(params or {})}
    if set(merged) - set(DEFAULTS.get(model, {})):
        raise ValueError(f"Unsupported parameters for {model}")
    if model in {"02", "03", "04", "momentum_top3"}:
        fn = {"02": dual_ma, "03": faber, "04": dual_momentum, "momentum_top3": dual_momentum}[model]
        return lambda ctx: fn(ctx, **merged)
    if model in {"05", "06", "07", "08", "inverse_vol", "max_sharpe", "bl_prior"}:
        family = {"max_sharpe": "05", "bl_prior": "07"}.get(model, model)
        return lambda ctx: allocate(ctx, family, **merged)
    if merged:
        raise ValueError(f"{model} does not accept parameters")
    return {"00": buy_hold, "01": lambda ctx: equal(ctx.eligible),
            "cash": lambda ctx: empty(), "etf300": reference_300,
            "stock_bond": stock_bond}[model]
