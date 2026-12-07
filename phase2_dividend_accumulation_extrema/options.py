"""European option model scenarios on historical underlying paths."""

from dataclasses import dataclass
from itertools import product
from math import ceil, exp, floor, log, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import ndtr

from etfquant.metrics import summarize

from .extrema import build_signals, signal_events


INITIAL_CASH = 100_000.0
MULTIPLIER = 10_000
COMMISSION = 3.0
EXERCISE_FEE = 0.6
HALF_SPREAD = 0.05
OPTION_TICK = 0.0001
MIN_MODEL_MID = 0.002
RATE = 0.02
ETF_COMMISSION = 0.00015
COMMON_START = "2019-12-23"
STRIKE_BANDS = ((0, 3, 0.05), (3, 5, 0.10), (5, 10, 0.25), (10, 20, 0.50),
                (20, 50, 1), (50, 100, 2.5), (100, float("inf"), 5))
STRATEGIES = {
    "extrema_call": ("call", "score_60", 0.0),
    "trend_call": ("call", "macd_reversal", 0.0),
    "protective_put": ("put", "monthly", 0.80),
    "covered_call": ("short_call", "monthly", 0.80),
    "etf_call": ("call", "monthly", 0.80),
}


@dataclass(frozen=True)
class Scenario:
    strategy: str
    tenor: int
    moneyness: float
    fraction: float
    volatility_scale: float
    contract_cap: int = 5


@dataclass
class Position:
    quantity: int
    strike: float
    multiplier: int
    expiry: int


def black_scholes(spot, strike, years, volatility, kind, rate=RATE):
    """European cash payoff; `kind` is call or put."""
    if years <= 0:
        return max(spot - strike, 0.0) if kind == "call" else max(strike - spot, 0.0)
    denominator = volatility * sqrt(years)
    d1 = (log(spot / strike) + (rate + volatility**2 / 2) * years) / denominator
    d2 = d1 - denominator
    discounted = strike * exp(-rate * years)
    if kind == "call":
        return max(spot * ndtr(d1) - discounted * ndtr(d2), 0.0)
    return max(discounted * ndtr(-d2) - spot * ndtr(-d1), 0.0)


def _round_half_up(value, decimals=0):
    scale = 10**decimals
    return floor(value * scale + 0.5) / scale


def adjust_contract(strike, multiplier, previous_close, dividend):
    """Approximate exchange cash-distribution terms using market close and known event."""
    adjusted = int(_round_half_up(multiplier * previous_close / (previous_close - dividend)))
    return _round_half_up(strike * multiplier / adjusted, 3), adjusted


def _strike(reference, moneyness):
    target = reference * moneyness
    low, _, step = next(band for band in STRIKE_BANDS if target <= band[1])
    return max(round(low + _round_half_up((target - low) / step) * step, 3), step)


def _option_fill(mid, *, buy):
    spread = max(mid * HALF_SPREAD, 2 * OPTION_TICK)
    if buy:
        return ceil((mid + spread) / OPTION_TICK) * OPTION_TICK
    return max(floor((mid - spread) / OPTION_TICK) * OPTION_TICK, 0.0)


def _actions(index, dividends):
    ex_cash = np.zeros(len(index))
    record_actions = {}
    if dividends is None:
        return ex_cash, record_actions
    for row in dividends.itertuples():
        record = int(index.searchsorted(pd.Timestamp(row.record_date)))
        ex = int(index.searchsorted(pd.Timestamp(row.ex_date)))
        pay = int(index.searchsorted(pd.Timestamp(row.pay_date)))
        if 0 <= ex < len(index) and index[ex] == pd.Timestamp(row.ex_date):
            ex_cash[ex] += row.cash
        if 0 <= record < len(index) and index[record] == pd.Timestamp(row.record_date):
            record_actions.setdefault(record, []).append((ex, pay, row.cash))
    return ex_cash, record_actions


def _etf_path(opens, closes, allocation, records):
    cost_per_share = opens[0] * (1 + ETF_COMMISSION)
    quantity = int(INITIAL_CASH * allocation // (100 * cost_per_share)) * 100
    cash = INITIAL_CASH - quantity * cost_per_share
    dividends_in_nav = np.zeros(len(opens))
    for actions in records.values():
        for ex, _, dividend in actions:
            if ex < len(opens):
                dividends_in_nav[ex] += quantity * dividend
    return quantity, cash, cash + quantity * closes + dividends_in_nav.cumsum()


def _simulate(scenario, prices, events, volatility, dividend, records, etf_reference):
    opens, closes, prior_closes = prices
    shares, cash, etf_nav = etf_reference
    side, _, _ = STRATEGIES[scenario.strategy]
    kind = "put" if side == "put" else "call"
    covered_call = side == "short_call"
    position = None
    budget = INITIAL_CASH * scenario.fraction
    option_cash = realized = costs = opened = expired_worthless = skipped_size = forced_closed = etf_sold = 0
    gross_premium = peak_premium = 0.0
    path = np.zeros(len(opens))
    receivable = 0.0
    accruals, payments = {}, {}
    for i, (open_price, close_price, reference) in enumerate(zip(opens, closes, prior_closes, strict=True)):
        payment = payments.get(i, 0.0)
        cash += payment
        receivable += accruals.get(i, 0.0) - payment
        iv = volatility[i]
        if position is not None and dividend[i]:
            position.strike, position.multiplier = adjust_contract(
                position.strike, position.multiplier, reference, dividend[i]
            )
            if covered_call and -position.quantity * position.multiplier > shares:
                # Close immediately in the model when the adjusted position cannot
                # be fully covered by the unchanged ETF inventory.
                mid = black_scholes(open_price, position.strike, (position.expiry - i) / 252, iv, kind)
                price = _option_fill(mid, buy=True)
                fee = abs(position.quantity) * COMMISSION
                option_cash += position.quantity * price * position.multiplier - fee
                costs += abs(position.quantity) * ((price - mid) * position.multiplier + COMMISSION)
                forced_closed += abs(position.quantity)
                position = None
                realized = option_cash

        if position is None and events[i] and np.isfinite(iv):
            strike = _strike(reference, scenario.moneyness)
            mid = black_scholes(open_price, strike, scenario.tenor / 252, iv, kind)
            fill = _option_fill(mid, buy=not covered_call)
            if covered_call:
                limit = min(shares // MULTIPLIER, int(budget // (open_price * MULTIPLIER)))
                quantity = -limit if fill * MULTIPLIER > COMMISSION else 0
            else:
                per_contract = fill * MULTIPLIER + COMMISSION
                quantity = int(min(budget, max(cash + option_cash, 0.0)) // per_contract)
                if kind == "put":
                    quantity = min(quantity, shares // MULTIPLIER)
            quantity = int(np.clip(quantity, -scenario.contract_cap, scenario.contract_cap)) if mid >= MIN_MODEL_MID else 0

            if quantity:
                fee = abs(quantity) * COMMISSION
                option_cash -= quantity * fill * MULTIPLIER + fee
                costs += abs(quantity) * (abs(fill - mid) * MULTIPLIER + COMMISSION)
                gross_premium += abs(quantity * fill * MULTIPLIER)
                peak_premium = max(peak_premium, abs(quantity * fill * MULTIPLIER))
                opened += abs(quantity)
                position = Position(quantity, strike, MULTIPLIER, i + scenario.tenor)
            else:
                skipped_size += 1

        option_mark = 0.0
        if position is not None:
            mark = black_scholes(close_price, position.strike, (position.expiry - i) / 252, iv, kind)
            option_mark = position.quantity * mark * position.multiplier
            if position.expiry == i:
                expired_worthless += abs(position.quantity) if mark == 0 else 0
                if mark and (position.quantity < 0 or mark * position.multiplier > EXERCISE_FEE):
                    fee = abs(position.quantity) * EXERCISE_FEE
                    option_cash += option_mark - fee
                    costs += fee
                option_mark = 0.0
                position = None
                realized = option_cash

        # For cash-modeled covered exercise, release enough owned ETF at the
        # regular close to pay any cash shortfall. Exposure then stays reduced.
        # A live covered option's inventory is never sold to fund a position.
        if cash + option_cash < -1e-8 and position is None:
            share_value = close_price * (1 - ETF_COMMISSION)
            sold = min(ceil(-(cash + option_cash) / (100 * share_value)) * 100, shares)
            cash += sold * share_value
            etf_sold += sold
            shares -= sold
        if cash + option_cash < -1e-8:
            raise ArithmeticError("The modeled cash obligation exceeds funded cash and released ETF inventory")
        path[i] = cash + option_cash + receivable + shares * close_price + option_mark
        for ex, pay, dividend_per_share in records.get(i, ()):
            earned = shares * dividend_per_share
            accruals[ex] = accruals.get(ex, 0.0) + earned
            payments[pay] = payments.get(pay, 0.0) + earned

    return path, {
        "contracts_opened": opened, "contracts_expired_worthless": expired_worthless,
        "contracts_forced_closed": forced_closed, "signals_skipped_for_size_or_price": skipped_size,
        "contracts_open_at_end": abs(position.quantity) if position else 0,
        "option_net_contribution": path[-1] - etf_nav[-1], "option_realized_net": realized,
        "option_model_transaction_cost": costs, "option_premium_turnover": gross_premium,
        "max_single_position_premium": peak_premium, "etf_shares_sold_for_cash_settlement": etf_sold,
    }


def _metrics(path, index):
    result = SimpleNamespace(nav=pd.Series(path, index=index), initial_cash=INITIAL_CASH, trades=pd.DataFrame())
    metrics = summarize(result)
    return {"final_asset": path[-1], **{name: metrics[name] for name in (
        "cagr", "max_drawdown", "volatility", "sharpe", "sortino", "calmar",
    )}}


def run_scenarios(market, signals, symbol, dividends=None, *, start=COMMON_START, end=None):
    """Run modeled overlays with identical total starting capital and static references."""
    index = market.loc[start:end].index
    if len(index) < 2:
        raise ValueError("Option scenarios require at least two common trading sessions")
    raw = market.loc[index]
    prices = raw.open.to_numpy(), raw.close.to_numpy(), market.close.shift().fillna(market.open).loc[index].to_numpy()
    realized_vol = market.signal_close.pct_change(fill_method=None).rolling(60).std().shift() * sqrt(252)
    events = signal_events(signals).shift(fill_value=False).loc[index]
    month = index.to_period("M")
    ex_cash, records = _actions(index, dividends)
    events["monthly"] = np.r_[True, month[1:] != month[:-1]]
    volatilities = {scale: realized_vol.loc[index].mul(scale).clip(0.08, 0.80).to_numpy()
                    for scale in (0.8, 1.0, 1.2)}
    etf = {weight: _etf_path(prices[0], prices[1], weight, records) for weight in (0.0, 0.80, 1.0)}
    baselines = {weight: _metrics(path[2], index) for weight, path in etf.items()}
    context = {"symbol": symbol, "data_kind": "theoretical_black_scholes", "start": index[0], "end": index[-1],
               "initial_cash": INITIAL_CASH}
    rows = [dict(context, strategy="static_cash_etf", etf_weight=weight, **metrics)
            for weight, metrics in baselines.items()]

    coarse = product(STRATEGIES, (21, 63), (0.95, 1.00, 1.05), (0.01, 0.02, 0.05, 0.10, 0.20), (1.0,))
    vol_sensitivity = product(STRATEGIES, (21, 63), (1.0,), (0.05, 0.20), (0.8, 1.2))
    capacity_sensitivity = product(STRATEGIES, (21, 63), (1.0,), (0.05, 0.20), (1.0,), (1, 20))
    coverage_diagnostic = [("covered_call", 21, 1.05, 0.50, 1.0), ("covered_call", 63, 1.05, 0.50, 1.0)]
    for parameters in (*coarse, *vol_sensitivity, *capacity_sensitivity, *coverage_diagnostic):
        scenario = Scenario(*parameters)
        side, trigger, weight = STRATEGIES[scenario.strategy]
        path, details = _simulate(
            scenario, prices, events[trigger].to_numpy(), volatilities[scenario.volatility_scale], ex_cash, records,
            etf[weight],
        )
        metrics = _metrics(path, index)
        baseline = baselines[weight]
        rows.append({
            **context, "strategy": scenario.strategy, "etf_weight": weight, "tenor_sessions": scenario.tenor,
            "strike_to_reference": scenario.moneyness, "budget_fraction": scenario.fraction,
            "budget_type": "covered_underlying_notional" if side == "short_call" else "gross_premium_and_fees",
            "volatility_scale": scenario.volatility_scale, "max_contracts_per_entry": scenario.contract_cap,
            "matched_static_asset": baseline["final_asset"], "matched_static_cagr": baseline["cagr"],
            "matched_static_sharpe": baseline["sharpe"], "matched_static_drawdown": baseline["max_drawdown"],
            "matched_static_cagr_excess": metrics["cagr"] - baseline["cagr"],
            "matched_static_sharpe_excess": metrics["sharpe"] - baseline["sharpe"],
            **metrics, **details,
        })
    return pd.DataFrame(rows)


def main():
    from .market import load_dividends, load_market

    symbols = ("510050", "510300")
    markets = {symbol: load_market(symbol) for symbol in symbols}
    end = min(market.index[-1] for market in markets.values())
    frames = []
    for symbol, market in markets.items():
        signals, _ = build_signals(market)
        frames.append(run_scenarios(market, signals, symbol, load_dividends(symbol), end=end))
    result = pd.concat(frames, ignore_index=True)
    destination = Path(__file__).with_name("options_theoretical_scenarios.csv")
    result.to_csv(destination, index=False, float_format="%.10g")
    print(f"{len(result)} scenarios written to {destination}")


if __name__ == "__main__":
    main()
