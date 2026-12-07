"""Causal close-of-session signals and separate hindsight-only evaluation."""

from itertools import groupby, product

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from etfquant.execution.phase9_signals import true_range, wilder


FORWARD_HORIZONS = (5, 10, 20, 60, 120, 250)


def _cross_up(values):
    return values.gt(0) & values.shift().le(0)


def _rsi(delta, period):
    up = wilder(delta.clip(lower=0), period)
    down = wilder(-delta.clip(upper=0), period)
    denominator = up + down
    return (100 * up / denominator).mask(denominator.eq(0), 50)


def _endpoint_polynomial(values, period):
    design = np.polynomial.polynomial.polyvander(np.arange(1 - period, 1), 2)
    weights = np.linalg.pinv(design)
    coefficients = sliding_window_view(values.to_numpy(), period) @ weights.T
    return pd.DataFrame(coefficients, index=values.index[period - 1 :], columns=["level", "slope", "curvature"])


def _state_space(values):
    # Log price observation and local linear trend with fixed noise scales.
    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    process = np.diag([0.004**2, 0.0008**2])
    measurement = 0.015**2
    state = np.array([values.iloc[0], 0.0])
    variance = np.diag([measurement, 0.006**2])
    slopes = np.zeros(len(values))
    for i, observation in enumerate(values.to_numpy()):
        predicted = transition @ state
        covariance = transition @ variance @ transition.T + process
        gain = covariance[:, 0] / (covariance[0, 0] + measurement)
        state = predicted + gain * (observation - predicted[0])
        variance = covariance - np.outer(gain, covariance[0])
        slopes[i] = state[1]
    return pd.Series(slopes, index=values.index)


def build_signals(market):
    """Return close-known positive flags and the equal-weight low-price score."""
    low, high, close = (market[f"signal_{field}"] for field in ("low", "high", "close"))
    volume = market["volume"]
    log_close = np.log(close)
    gain = close.pct_change(fill_method=None)
    signals = {}

    for period in (5, 10, 20, 30, 60, 120, 250):
        signals[f"low_{period}"] = low.le(low.shift().rolling(period).min())

    rsi_by_period = {period: _rsi(close.diff(), period) for period in (6, 12, 14, 24)}
    for period, cutoff in product(rsi_by_period, (10, 15, 20, 25, 30)):
        signals[f"rsi_{period}_{cutoff}"] = rsi_by_period[period].le(cutoff)

    average = {period: close.rolling(period).mean() for period in (5, 10, 20, 30, 60)}
    deviation = {period: close.rolling(period).std(ddof=0) for period in (10, 20, 30, 60)}
    for period, sigma in product(deviation, (1.5, 2, 2.5, 3)):
        signals[f"boll_{period}_{sigma:g}"] = close.lt(average[period] - sigma * deviation[period])

    drawdown = {period: 1 - close / high.rolling(period).max() for period in (60, 120, 250)}
    for period, percent in product(drawdown, (5, 10, 15, 20, 25, 30, 40)):
        signals[f"drawdown_{period}_{percent}"] = drawdown[period].ge(percent / 100)

    near_low = close.shift().le(low.shift().rolling(20).min() * 1.04)
    macd = close.ewm(span=12, adjust=False, min_periods=12).mean() - close.ewm(
        span=26, adjust=False, min_periods=26
    ).mean()
    macd_histogram = macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()
    atr = wilder(true_range(high, low, close.shift()), 14) / close
    signals.update(
        low_rebound=near_low & gain.ge(0.01),
        ma_reversal=_cross_up(average[5] - average[20]) & close.le(average[60]),
        macd_reversal=_cross_up(macd_histogram) & macd.lt(0),
        volume_reversal=near_low & gain.gt(0) & volume.ge(1.5 * volume.shift().rolling(20).median()),
        streak_reversal=gain.lt(0).shift().rolling(3).sum().eq(3) & gain.ge(0.005),
        atr_reversal=near_low & gain.gt(0) & atr.diff().lt(0) & atr.diff().shift().ge(0)
        & atr.gt(atr.shift().rolling(20).median()),
    )

    for period in (10, 20, 40):
        if len(close) >= period:
            fit = _endpoint_polynomial(log_close, period).reindex(close.index)
            signals[f"polynomial_{period}"] = _cross_up(fit["slope"]) & fit["curvature"].gt(0) & near_low
            signals[f"curvature_{period}"] = fit["curvature"].gt(0) & fit["slope"].diff().gt(0) & near_low
        else:
            signals[f"polynomial_{period}"] = signals[f"curvature_{period}"] = close.notna() & False

    for span in (5, 10, 20):
        slope = log_close.ewm(span=span, adjust=False, min_periods=span).mean().diff()
        signals[f"smooth_{span}"] = _cross_up(slope) & near_low

    log_diff = log_close.diff()
    signals["first_difference"] = _cross_up(log_diff) & near_low
    signals["second_difference"] = _cross_up(log_diff.diff()) & log_diff.le(0) & near_low

    # Scalar random-walk Kalman gain at steady state (process/observation variance ratio 0.04).
    scalar_filter = log_close.ewm(alpha=(np.sqrt(0.04**2 + 4 * 0.04) - 0.04) / 2, adjust=False).mean()
    signals["kalman_reversal"] = _cross_up(scalar_filter.diff()) & near_low
    signals["state_space_reversal"] = _cross_up(_state_space(log_close)) & near_low

    oversold = ((50 - rsi_by_period[14]) / 30).clip(0, 1)
    below_average = ((average[20] - close) / (2 * deviation[20])).clip(0, 1)
    from_peak = (drawdown[120] / 0.20).clip(0, 1)
    near_floor = (1 - (close / low.rolling(20).min() - 1) / 0.08).clip(0, 1)
    reversal = sum(signals[name].astype(float) for name in (
        "low_rebound", "ma_reversal", "macd_reversal", "state_space_reversal"
    )).clip(0, 1)
    weaker_trend = ((-gain.rolling(20).sum()) / 0.10).clip(0, 1)
    score = (100 * (oversold + below_average + from_peak + near_floor + reversal + weaker_trend) / 6).rename("score")
    confirm_score = 100 * (0.15 * (oversold + below_average + from_peak + near_floor + weaker_trend) + 0.25 * reversal)
    for threshold in (40, 50, 60, 70, 80, 90):
        signals[f"score_{threshold}"] = score.ge(threshold)
        signals[f"score_confirm_{threshold}"] = confirm_score.ge(threshold)

    return pd.DataFrame(signals, index=market.index), score


def signal_events(signals):
    """An episode starts on the first positive day following a non-positive day."""
    return signals & ~signals.shift(fill_value=False)


def _minima(low, window):
    if len(low) < 2 * window + 1:
        return np.array([], dtype=int)
    neighborhoods = sliding_window_view(low, 2 * window + 1)
    # Equal lows are assigned to the earliest day in each neighborhood.
    return np.flatnonzero(np.argmin(neighborhoods, axis=1) == window) + window


def _match(events, labels, tolerance):
    """Chronological one-to-one matching maximizes pairs in a fixed tolerance."""
    pairs = []
    i = j = 0
    while i < len(events) and j < len(labels):
        delta = events[i] - labels[j]
        if abs(delta) <= tolerance:
            pairs.append((events[i], labels[j]))
            i += 1
            j += 1
        elif delta > tolerance:
            j += 1
        else:
            i += 1
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def _forward_returns(events, close, opens):
    result = {}
    for horizon in FORWARD_HORIZONS:
        entries = events[events + horizon < len(close)] + 1
        returns = close[entries + horizon - 1] / opens[entries] - 1
        result[f"forward_{horizon}_count"] = len(returns)
        result[f"forward_{horizon}_mean"] = float(np.mean(returns)) if len(returns) else np.nan
        result[f"forward_{horizon}_median"] = float(np.median(returns)) if len(returns) else np.nan
    return result


def evaluate_signals(market, signals, *, windows=(10, 20, 40), tolerances=(3, 5, 10),
                     sample_start=None, sample_end=None):
    """Use symmetric lows only as labels. Entry returns start at the next open."""
    selected = market.loc[sample_start:sample_end]
    flags = signals.loc[selected.index]
    triggers = signal_events(signals).loc[selected.index]
    low, close, opens = (selected[f"signal_{field}"].to_numpy() for field in ("low", "close", "open"))
    adverse_horizon = 20
    adverse_low = (
        sliding_window_view(low, adverse_horizon).min(axis=1)
        if len(low) >= adverse_horizon else np.array([], dtype=float)
    )
    labels_by_window = {window: _minima(low, window) for window in windows}
    bear = market.signal_close.pct_change(120).shift().loc[selected.index].le(-.10).to_numpy()
    rows = []
    for model in triggers:
        events = np.flatnonzero(triggers[model].to_numpy())
        forwards = _forward_returns(events, close, opens)
        adverse_entries = events[events + 1 < len(adverse_low)] + 1
        adverse = np.minimum(adverse_low[adverse_entries] / opens[adverse_entries] - 1, 0)
        for window, tolerance in product(windows, tolerances):
            # Restrict event dates to next-session executable entries and fully
            # observable matching bands inside the sample. Recall includes every
            # observable low with at least one eligible date in its match band.
            first = window + tolerance
            last = min(len(low) - window - tolerance - 1, len(low) - 2)
            eligible = events[(events >= first) & (events <= last)]
            minima = labels_by_window[window]
            labels = minima[(minima >= first - tolerance) & (minima <= last + tolerance)] if first <= last else minima[:0]
            matches = _match(eligible, labels, tolerance)
            count = len(matches)
            delays = matches[:, 0] - matches[:, 1]
            paid_vs_low = opens[matches[:, 0] + 1] / low[matches[:, 1]] - 1
            unmatched = np.setdiff1d(eligible, matches[:, 0], assume_unique=True)
            misses = np.isin(eligible, unmatched)
            worst_streak = max((sum(1 for _ in streak) for missed, streak in groupby(misses) if missed), default=0)
            bear_misses = misses[bear[eligible]]
            bear_streak = max((sum(1 for _ in streak) for missed, streak in groupby(bear_misses) if missed), default=0)
            error_entries = unmatched[unmatched + 1 < len(adverse_low)] + 1
            errors = np.minimum(adverse_low[error_entries] / opens[error_entries] - 1, 0)
            rows.append({
                "model": model, "label_half_window": window, "match_tolerance": tolerance,
                "signal_days": int(flags[model].sum()), "signal_count": len(events), "eligible_signals": len(eligible),
                "actual_lows": len(labels), "true_positives": count,
                "precision": count / len(eligible) if len(eligible) else np.nan,
                "recall": count / len(labels) if len(labels) else np.nan,
                "median_confirmation_delay": float(np.median(delays)) if count else np.nan,
                "median_absolute_delay": float(np.median(abs(delays))) if count else np.nan,
                "median_entry_vs_low": float(np.median(paid_vs_low)) if count else np.nan,
                "maximum_adverse_20": float(adverse.min()) if len(adverse) else np.nan,
                "average_adverse_20": float(adverse.mean()) if len(adverse) else np.nan,
                "false_entry_count": len(unmatched), "false_entry_with_20_day_path": len(errors),
                "longest_false_signal_streak": worst_streak,
                "bear_eligible_signals": int(bear[eligible].sum()),
                "bear_false_entries": int(bear_misses.sum()), "bear_false_streak": bear_streak,
                "worst_false_entry_loss_20": float(errors.min()) if len(errors) else np.nan,
                **forwards,
            })
    return pd.DataFrame(rows)
