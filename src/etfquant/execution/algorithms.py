"""Child-order quantities and prices from parent orders and observed history."""
from dataclasses import dataclass
import math

import numpy as np

from ..backtest import lot_floor, tick_round

NAME = {
    "00": "Immediate", "01": "Fixed Limit", "02": "TWAP", "03": "VWAP",
    "04": "POV", "05": "Almgren-Chriss", "06": "Adaptive Limit",
}


@dataclass(frozen=True)
class Parameters:
    window: int = 12
    limit_bps: float = 8.
    limit_ttl: int = 3
    pov_rate: float = .01
    vwap_days: int = 10
    ac_kappa: float = .16
    adaptive_ttl: int = 2
    adaptive_bps: float = 7.
    collar_bps: float = 150.

    def __post_init__(self):
        if (not 2 <= self.window <= 48 or self.limit_ttl < 1 or self.adaptive_ttl < 1
                or not 0 <= self.pov_rate <= 1 or self.vwap_days < 1
                or not 0 <= self.ac_kappa <= 5 or self.limit_bps < 0
                or self.adaptive_bps < 0 or self.collar_bps <= 0):
            raise ValueError("Invalid execution parameters")


def scheduled_fraction(code, slot, options, past_curve=None):
    """Cumulative target through the upcoming slot; completed history only."""
    horizon = options.window
    n = slot + 1
    if code == "03" and past_curve is not None:
        window = np.asarray(past_curve[:horizon], dtype=float)
        if window.sum() > 0:
            return float(window[:n].sum() / window.sum())
    if code == "05" and options.ac_kappa > 1e-8:
        k = options.ac_kappa
        return 1 - math.sinh(k * (horizon - n)) / math.sinh(k * horizon)
    return n / horizon


def released(code, total, filled, slot, observed, options, lot, curve=None):
    if code == "04":
        desired = min(total, observed * options.pov_rate)
    elif code in {"00", "01", "06"}:
        desired = total
    else:
        desired = total * scheduled_fraction(code, slot, options, curve)
    needed = max(0., desired - filled)
    if needed >= total - filled - 1e-8:
        return max(0., total - filled)
    return lot_floor(needed, lot)


def quote(code, side, reference, last, recent, remaining, original, slot, options, lower, upper):
    """Reference open is never passed. `last` is a previously completed close."""
    active = code not in {"01", "06"}
    if code == "01":
        price = reference * (1 - side * options.limit_bps / 10_000)
        ttl = options.limit_ttl
    elif code == "06":
        ttl = options.adaptive_ttl
        if len(recent) > 1:
            prices = np.array(recent[-7:], dtype=float)
            volatility_bps = np.std(np.diff(np.log(prices))) * 10_000
        else:
            volatility_bps = 0.
        urgency = .6 * slot / max(1, options.window - 1) + .4 * remaining / original * slot / options.window
        offset = (options.adaptive_bps + min(20., volatility_bps) * .4) * (1 - 1.6 * urgency)
        price = last * (1 - side * offset / 10_000)
        if slot == options.window - 1:
            active = True
    else:
        price, ttl = last, 1
    if active:
        price = last * (1 + side * options.collar_bps / 10_000)
        ttl = 1
    return min(upper, max(.001, lower, tick_round(price))), active, ttl
