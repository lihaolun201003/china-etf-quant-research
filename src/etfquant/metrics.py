"""Performance statistics use a common initial value and a matched daily benchmark."""
import numpy as np
import pandas as pd


def daily_returns(result):
    changes = result.nav.pct_change()
    if len(changes):
        changes.iloc[0] = result.nav.iloc[0] / result.initial_cash - 1
    return changes


def drawdown(result):
    return result.nav / result.nav.cummax().clip(lower=result.initial_cash) - 1


def ratios(numerator, denominator):
    return numerator / denominator if np.isfinite(denominator) and denominator > 1e-12 else np.nan


def period_returns(result, frequency):
    return daily_returns(result).add(1).resample(frequency).prod().sub(1)


def summarize(result, benchmark=None, annual_rf=0.):
    nav, trades = result.nav, result.trades
    daily = daily_returns(result)
    dd = drawdown(result)
    age = current = 0
    for value in dd:
        current = current + 1 if value < -1e-12 else 0
        age = max(age, current)
    year_fraction = len(daily) / 252
    cumulative = nav.iloc[-1] / result.initial_cash - 1
    annual = (1 + cumulative) ** (1 / year_fraction) - 1
    daily_rf = (1 + annual_rf) ** (1 / 252) - 1
    excess = daily - daily_rf
    annual_vol = daily.std() * np.sqrt(252)
    downside = np.sqrt(np.square(excess.clip(upper=0.)).mean()) * np.sqrt(252)
    active_total = tracking = np.nan
    if benchmark is not None:
        base = daily_returns(benchmark).reindex(daily.index)
        if base.notna().all():
            active = daily - base
            active_total = cumulative - (float((1 + base).prod()) - 1)
            tracking = ratios(active.mean() * np.sqrt(252), active.std())
    if trades.empty:
        turnover = cost = 0.
    else:
        gross = trades.groupby("date").gross.sum()
        turnover = float((gross / nav.reindex(gross.index)).sum())
        cost = float(trades.commission.sum() + trades.slippage.sum())
    return {
        "cumulative": cumulative, "cagr": annual, "volatility": annual_vol,
        "max_drawdown": dd.min(), "sharpe": ratios(excess.mean() * 252, annual_vol),
        "sortino": ratios(excess.mean() * 252, downside), "calmar": ratios(annual, -dd.min()),
        "excess_return": active_total, "information_ratio": tracking,
        "turnover": turnover, "annual_turnover": turnover / year_fraction,
        "trades": len(trades), "cost": cost, "max_drawdown_sessions": age,
    }


def block_inference(active, block=20, draws=1999, seed=72549):
    """Common circular resampling blocks preserve contemporaneous cross-strategy dependence."""
    x = active.dropna().to_numpy()
    n, k = x.shape
    if n < max(2 * block, 30) or k == 0:
        raise ValueError("Insufficient complete returns for block inference")
    rng = np.random.default_rng(seed)
    observed = np.sqrt(n) * x.mean(axis=0)
    centered = x - x.mean(axis=0)
    samples = np.empty((draws, k))
    offsets = np.arange(block)
    for i in range(draws):
        starts = rng.integers(n, size=int(np.ceil(n / block)))
        positions = ((starts[:, None] + offsets) % n).ravel()[:n]
        samples[i] = np.sqrt(n) * centered[positions].mean(axis=0)
    maximum = samples.max(axis=1)
    return pd.DataFrame({
        "mean_active_daily": x.mean(axis=0),
        "ci_low_daily": x.mean(axis=0) + np.quantile(samples, .025, axis=0) / np.sqrt(n),
        "ci_high_daily": x.mean(axis=0) + np.quantile(samples, .975, axis=0) / np.sqrt(n),
        "p_uncorrected": (1 + (samples >= observed).sum(axis=0)) / (draws + 1),
        "p_max_adjusted": (1 + (maximum[:, None] >= observed).sum(axis=0)) / (draws + 1),
    }, index=active.columns)
