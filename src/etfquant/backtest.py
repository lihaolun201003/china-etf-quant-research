"""Daily event-driven simulation with a single next-open execution path."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math

import numpy as np
import pandas as pd

from .data import Market
from .strategies import Context, signal


@dataclass(frozen=True)
class Execution:
    initial_cash: float = 100_000.
    commission_bps: float = 3.
    minimum_commission: float = 5.
    slippage_bps: float = 5.
    participation: float = .01
    max_weight: float = 1.
    lot: int = 100

    def __post_init__(self):
        if (not 0 < self.initial_cash or not 0 <= self.slippage_bps < 10_000
                or not 0 <= self.participation <= 1 or not 0 < self.max_weight <= 1
                or min(self.commission_bps, self.minimum_commission) < 0 or self.lot <= 0):
            raise ValueError("Invalid execution parameters")


@dataclass(frozen=True)
class Universe:
    min_age: int = 60
    min_amount: float = 5_000_000.
    max_assets: int = 20
    defensive: str = "511010"

    def __post_init__(self):
        if self.min_age < 1 or self.min_amount < 0 or self.max_assets < 1:
            raise ValueError("Invalid universe parameters")


@dataclass
class Position:
    shares: float = 0.
    bought: float = 0.
    bought_date: pd.Timestamp | None = None

    def sellable(self, date, t0):
        restricted = self.bought if not t0 and self.bought_date == date else 0
        return self.shares - restricted

    def buy(self, shares, date):
        self.shares += shares
        self.bought = self.bought + shares if self.bought_date == date else shares
        self.bought_date = date


@dataclass(frozen=True)
class Rule:
    limit: float
    t0: bool
    tick: float = .001


@dataclass
class Result:
    nav: pd.Series
    trades: pd.DataFrame
    weights: pd.DataFrame
    targets: pd.DataFrame
    orders: pd.DataFrame
    cash: pd.Series
    dividends: pd.DataFrame
    initial_cash: float


TRADE_COLUMNS = ["date", "signal_date", "code", "side", "shares", "open", "price",
                 "gross", "commission", "slippage", "cash_after"]
ORDER_COLUMNS = ["date", "signal_date", "code", "side", "reason"]
DIVIDEND_COLUMNS = ["date", "code", "old_shares", "split", "cash_dividend", "cash_credit"]


def tick_round(value):
    return float(Decimal(str(value)).quantize(Decimal(".001"), rounding=ROUND_HALF_UP))


def band(reference, rule):
    if not np.isfinite(reference) or reference <= 0:
        return (0., np.inf)
    return tick_round(reference * (1 - rule.limit)), tick_round(reference * (1 + rule.limit))


def lot_floor(shares, lot):
    return max(0., math.floor((shares + 1e-9) / lot) * lot)


class Engine:
    def __init__(self, market: Market, execution=None, universe=None):
        self.market = market
        self.execution = execution or Execution()
        self.universe = universe or Universe()
        self.info = market.instruments
        self.open = market.fields["open"].where(market.fields["volume"].gt(0))
        self.close = market.fields["close"]
        liquidity = market.fields["liquidity"]
        volume = market.fields["volume"]
        self.adv = liquidity.rolling(20, min_periods=10).median()
        self.cap_volume = volume.rolling(20, min_periods=10).median()
        self.age = self.close.notna().cumsum()
        self.last_mark = self.close.ffill()
        self.rule_dates = {code: (pd.to_datetime(row.limit20_from, errors="coerce"),
                                  pd.to_datetime(row.t0_from, errors="coerce"))
                           for code, row in self.info.iterrows()}

    def rule(self, code, date):
        limit20, t0 = self.rule_dates[code]
        return Rule(.20 if pd.notna(limit20) and date >= limit20 else .10,
                    pd.notna(t0) and date >= t0)

    def context(self, idx, pool, model, on=None):
        sessions = self.market.sessions
        if not 0 < idx <= len(sessions):
            raise ValueError("A previous trading session is required")
        asof = sessions[idx - 1]
        on = sessions[idx] if on is None else pd.Timestamp(on)
        if on <= asof:
            raise ValueError("The execution date must follow the signal date")
        prior = self.close.loc[asof]
        vol = self.market.fields["volume"].loc[asof]
        eligible = prior.notna() & vol.gt(0) & self.age.loc[asof].ge(self.universe.min_age)
        eligible &= self.adv.loc[asof].ge(self.universe.min_amount)
        defensive = self.universe.defensive
        defensive = defensive if eligible.get(defensive, False) else None
        if model in {"etf300", "stock_bond"}:
            subset = ["510300"] if model == "etf300" else ["510300", "511010"]
            codes = [code for code in subset if eligible.get(code, False)]
        else:
            groups = {"A": ["A"], "B": ["B"], "C": ["A", "C"], "D": ["D"], "E": ["A", "B", "C", "D"]}
            if pool not in groups:
                raise ValueError(f"Unknown pool {pool}")
            eligible &= self.info.risk_group.isin(groups[pool])
            ranked = self.adv.loc[asof, eligible].sort_index().sort_values(ascending=False, kind="stable")
            exposures = self.info.loc[ranked.index, "index_id"]
            codes = exposures[~exposures.duplicated()].head(self.universe.max_assets).index.tolist()
        # No forward fill in the signal history. The as-of row is always the final row.
        history = self.market.fields["return_index"].iloc[:idx].copy()
        return Context(on, asof, history, codes, defensive)

    def _targets(self, strategy, context):
        raw = strategy(context).astype(float)
        if (not raw.index.is_unique or not np.isfinite(raw).all() or (raw < -1e-8).any()
                or raw.sum() > 1.000001):
            raise ValueError("Signal weights must be unique, finite, nonnegative and sum to at most one")
        allowed = set(context.eligible) | {context.defensive}
        if set(raw.index) - allowed:
            raise ValueError("Signal used a fund outside its as-of eligible universe")
        return raw.clip(lower=0., upper=self.execution.max_weight).reindex(self.info.index, fill_value=0.)

    def preview(self, model, pool, asof, next_session, params=None):
        idx = self.market.sessions.get_loc(pd.Timestamp(asof)) + 1
        context = self.context(idx, pool, model, next_session)
        return self._targets(signal(model, params), context)

    def index_result(self, model, dates):
        code = {"index300_price": "sh000300", "indexall_price": "sh000985"}[model]
        prices = self.market.indices[code].reindex(dates)
        if prices.close.isna().any() or not np.isfinite(prices.open.iloc[0]):
            raise ValueError(f"Price index {code} has missing sessions")
        capital = self.execution.initial_cash
        blank = pd.DataFrame(index=dates)
        return Result(prices.close / prices.open.iloc[0] * capital,
                      pd.DataFrame(columns=TRADE_COLUMNS), blank, blank,
                      pd.DataFrame(columns=ORDER_COLUMNS), pd.Series(np.nan, index=dates),
                      pd.DataFrame(columns=DIVIDEND_COLUMNS), capital)

    def run(self, model, pool, start, end, frequency="M", params=None, custom_signal=None):
        if frequency not in {"D", "W", "M"} or pd.Timestamp(start) > pd.Timestamp(end):
            raise ValueError("Invalid frequency or date range")
        sessions = self.market.sessions
        dates = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
        if dates.empty:
            raise ValueError("No trading sessions in the requested interval")
        if model.startswith("index"):
            return self.index_result(model, dates)
        strategy = custom_signal or signal(model, params)
        options = self.execution
        cash = options.initial_cash
        positions = {code: Position() for code in self.info.index}
        trades, orders, nav, weights, targets, cash_series, dividends = [], [], [], [], [], [], []
        pending, last_period, decision, buy_hold_latched = {}, None, None, False
        current_target = pd.Series(0., index=self.info.index)
        fixed = model in {"00", "etf300"}
        bars = self.market.fields
        for idx in range(sessions.get_loc(dates[0]), sessions.get_loc(dates[-1]) + 1):
            day = sessions[idx]
            open_ = self.open.iloc[idx]
            close_ = self.close.iloc[idx]
            splits = bars["split"].iloc[idx].fillna(1.)
            payout = bars["dividend"].iloc[idx].fillna(0.)
            corporate = splits.ne(1) | payout.ne(0)
            for code in corporate.index[corporate]:
                position = positions[code]
                credit = position.shares * payout[code]
                if position.shares > 0:
                    dividends.append((day, code, position.shares, splits[code], payout[code], credit))
                cash += credit
                position.shares *= splits[code]
                if code in pending and pending[code] is not None:
                    pending[code] *= splits[code]

            shares = pd.Series({code: p.shares for code, p in positions.items()})
            previous = self.last_mark.iloc[idx - 1] if idx else pd.Series(np.nan, index=self.info.index)
            opening_marks = open_.fillna((previous - payout) / splits)
            open_value = cash + float((shares * opening_marks).sum())
            period = day.to_period(frequency)
            if idx and period != last_period and not buy_hold_latched:
                ctx = self.context(idx, pool, model)
                current_target = self._targets(strategy, ctx)
                decision = ctx.asof
                pending = {code: None for code in self.info.index
                           if current_target[code] > 0 or positions[code].shares > 0}
                buy_hold_latched = fixed and current_target.sum() > 0
            last_period = period

            sell, buy = [], []
            for code in tuple(pending):
                price = open_[code]
                position = positions[code]
                if pending[code] is None:
                    if current_target[code] == 0:
                        pending[code] = 0.
                    elif np.isfinite(price):
                        alloc = open_value * current_target[code] / price
                        pending[code] = lot_floor(alloc, options.lot)
                    else:
                        orders.append((day, decision, code, "buy", "missing_open"))
                        continue
                delta = pending[code] - position.shares
                if abs(delta) <= 1e-8:
                    del pending[code]
                    continue
                side = "buy" if delta > 0 else "sell"
                if not np.isfinite(price):
                    orders.append((day, decision, code, side, "missing_open"))
                    continue
                # Today's end-of-day volume and range never set an opening fill's size.
                rule = self.rule(code, day)
                lower, upper = band(bars["reference"].iat[idx, self.info.index.get_loc(code)], rule)
                if side == "buy" and price >= upper - 1e-9 or side == "sell" and price <= lower + 1e-9:
                    orders.append((day, decision, code, side, "limit_at_open"))
                    continue
                prior_volume = self.cap_volume.iloc[idx - 1][code] if idx else np.nan
                capacity = lot_floor(prior_volume * options.participation, options.lot) if np.isfinite(prior_volume) else 0.
                if side == "buy":
                    qty = min(capacity, lot_floor(delta, options.lot))
                    fill = min(upper, price * (1 + options.slippage_bps / 10_000))
                    batch = buy
                else:
                    sellable = position.sellable(day, rule.t0)
                    available = min(capacity, sellable, -delta)
                    qty = available if pending[code] == 0 and available >= position.shares - 1e-8 else lot_floor(available, options.lot)
                    fill = max(lower, price * (1 - options.slippage_bps / 10_000))
                    batch = sell
                if qty:
                    batch.append((code, qty, fill, price))
                else:
                    orders.append((day, decision, code, side, "below_lot_or_capacity"))
                    if capacity > 0 and abs(delta) < options.lot and (side == "buy" or pending[code] > 0):
                        del pending[code]

            def commission(gross):
                return max(options.minimum_commission, gross * options.commission_bps / 10_000)

            def execute(batch, side, ratio=1.):
                nonlocal cash
                for code, requested, fill, price in batch:
                    if side == "buy":
                        max_available = min(
                            (cash - options.minimum_commission) / fill,
                            cash / (fill * (1 + options.commission_bps / 10_000)))
                        scaled = lot_floor(requested * ratio, options.lot)
                        qty = min(scaled, lot_floor(max_available, options.lot))
                    else:
                        qty = requested
                    if not qty:
                        orders.append((day, decision, code, side, "insufficient_cash"))
                        continue
                    gross = qty * fill
                    fee = commission(gross)
                    position = positions[code]
                    if side == "sell":
                        if cash + gross < fee:
                            orders.append((day, decision, code, side, "insufficient_cash_for_fee"))
                            continue
                        cash += gross - fee
                        position.shares -= qty
                    else:
                        cash -= gross + fee
                        position.buy(qty, day)
                    if cash < -1e-6 or position.shares < -1e-6:
                        raise RuntimeError("Cash or shares fell below zero")
                    trades.append((day, decision, code, side, qty, price, fill, gross, fee,
                                   qty * abs(fill - price), cash))
                    if abs(position.shares - pending[code]) <= 1e-8:
                        del pending[code]

            execute(sell, "sell")
            cost = sum(qty * fill + commission(qty * fill) for _, qty, fill, _ in buy)
            ratio = min(1., cash / cost) if cost else 1.
            execute(buy, "buy", ratio)
            # Spend room left over by proportional board-lot rounding only through later retries.
            holdings = pd.Series({code: p.shares for code, p in positions.items()})
            marks = close_.fillna(opening_marks)
            marked = (holdings * marks).fillna(0.)
            equity = cash + float(marked.sum())
            nav.append(equity)
            cash_series.append(cash)
            weights.append(marked / equity)
            targets.append(current_target.copy())

        return Result(pd.Series(nav, index=dates, name="nav"),
                      pd.DataFrame(trades, columns=TRADE_COLUMNS),
                      pd.DataFrame(weights, index=dates),
                      pd.DataFrame(targets, index=dates),
                      pd.DataFrame(orders, columns=ORDER_COLUMNS),
                      pd.Series(cash_series, index=dates, name="cash"),
                      pd.DataFrame(dividends, columns=DIVIDEND_COLUMNS), options.initial_cash)
