"""Daily research replay for the three virtual ETF accounts."""

from dataclasses import dataclass
from itertools import groupby
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from etfquant.backtest import Rule, band, lot_floor, tick_round
from etfquant.execution.phase9_metrics import money_weighted
from etfquant.metrics import ratios


LOT = 100
TICK = .001
MAX_ORDER = 1_000_000
EPS = 1e-8
GRID, LONG, BOTTOM = ACCOUNT_NAMES = ("grid", "long", "bottom")
BOTTOM_MODELS = {"none": (0, 0.), "D1": (1, .10), "D2": (1, .25),
                 "D3": (1, .50), "D4": (1, .75), "D5": (1, 1.),
                 "D6": (3, 1 / 3), "D7": (5, .20), "D8": (1, 1.)}
EXIT_MODES = {"hold", "target", "time", "trend", "trailing", "stop",
              "profit_transfer", "position_transfer"}
FREQUENCIES = {"trade", "daily", "weekly", "monthly", "quarterly", "lot"}
INCEPTION = {pd.Timestamp("2005-02-23"): .887, pd.Timestamp("2012-05-28"): 2.574}


@dataclass(frozen=True)
class PortfolioConfig:
    capital: float = 100_000.
    monthly: float = 0.
    allocation: tuple[float, float, float] = (0., 1., 0.)
    long_weight: float = 1.
    dca_months: int = 1
    grid_weight: float = .20
    grid_step: float = .01
    grid_qty: int = 2000
    grid_compound: bool = False
    grid_match: str = "open"
    dividend_reinvest: float = 0.
    dividend_low_only: bool = False
    grid_reinvest: bool = False
    profit_fraction: float = 0.
    profit_frequency: str = "trade"
    profit_to_bottom: float = 0.
    dividend_to_bottom: float = 0.
    bottom_model: str = "none"
    bottom_exit: str = "hold"
    exit_value: float = 0.
    bottom_keep: float = 0.
    bottom_profit_fraction: float = 0.
    dynamic: bool = False
    fee_bps: float = 1.5
    min_fee: float = 0.
    slippage_ticks: int = 0
    max_participation: float = .01
    fund: str = "510050"

    def __post_init__(self):
        fractions = (*self.allocation, self.long_weight, self.grid_weight,
                     self.dividend_reinvest, self.profit_fraction, self.profit_to_bottom,
                     self.dividend_to_bottom, self.bottom_keep, self.bottom_profit_fraction,
                     self.max_participation)
        if (len(self.allocation) != 3 or not all(0 <= v <= 1 for v in fractions)
                or not math.isclose(sum(self.allocation), 1., abs_tol=EPS)
                or not math.isfinite(self.capital) or self.capital <= 0
                or not math.isfinite(self.monthly) or self.monthly < 0
                or self.dca_months < 1 or not math.isfinite(self.grid_step) or self.grid_step < TICK
                or self.grid_qty < 0 or self.grid_qty % LOT
                or not 0 <= self.fee_bps < 10_000
                or not math.isfinite(self.min_fee) or self.min_fee < 0 or self.slippage_ticks < 0
                or not math.isfinite(self.exit_value) or self.exit_value < 0):
            raise ValueError(f"Invalid portfolio settings: {self}")
        if (self.grid_match not in {"open", "range_skip"}
                or self.bottom_model not in BOTTOM_MODELS
                or self.bottom_exit not in EXIT_MODES or self.profit_frequency not in FREQUENCIES):
            raise ValueError(f"Unknown portfolio settings: {self}")


@dataclass(frozen=True)
class Market:
    dates: pd.DatetimeIndex
    rows: tuple
    record: dict
    ex: dict
    pay: dict


def prepare_market(frame, dividends):
    """Validate historical inputs once for a matrix of experiments."""
    dates = pd.DatetimeIndex(frame.index, name="date")
    if not dates.is_unique or not dates.is_monotonic_increasing or len(dates) == 0:
        raise ValueError("Market must contain unique and ascending trading sessions")
    if not dates.equals(dates.normalize()):
        raise ValueError("Market timestamps must be normalized trading dates")
    prices = frame[["open", "high", "low", "close", "signal_open", "signal_close"]]
    tested = prices.to_numpy(dtype=float)
    volume = frame.volume.to_numpy(dtype=float)
    if (not np.isfinite(tested).all() or (tested <= 0).any()
            or not np.isfinite(volume).all() or (volume < 0).any()):
        raise ValueError("Invalid raw price, adjusted price or volume")
    session_index = {date: i for i, date in enumerate(dates)}
    record, ex, pay = {}, {}, {}
    for event, values in enumerate(dividends.itertuples(index=False)):
        registration = pd.Timestamp(values.record_date).normalize()
        effective = pd.Timestamp(values.ex_date).normalize()
        payment = pd.Timestamp(values.pay_date).normalize()
        cash = float(values.cash)
        release = getattr(values, "published", getattr(values, "published_date", None))
        if (not registration < effective <= payment or not math.isfinite(cash) or cash <= 0
                or (release is not None and not pd.Timestamp(release).normalize() < registration)
                or getattr(values, "split", 1.) != 1.):
            raise ValueError(f"Invalid or unsupported distribution: {values}")
        if effective < dates[0] or registration > dates[-1]:
            continue
        if dates[0] <= registration <= dates[-1] and registration not in session_index:
            raise ValueError(f"Missing raw record session: {registration}")
        if dates[0] <= effective <= dates[-1] and effective not in session_index:
            raise ValueError(f"Missing raw ex-dividend session: {effective}")
        if registration in session_index:
            record.setdefault(session_index[registration], []).append(event)
        if effective in session_index:
            ex.setdefault(session_index[effective], []).append((event, cash))
            payment_idx = int(dates.searchsorted(payment))
            if payment_idx < len(dates):
                pay.setdefault(payment_idx, []).append(event)
    liquidity = frame.volume.rolling(20, min_periods=10).median().shift(1).to_numpy()
    close = prices.close.to_numpy(dtype=float)
    references = np.r_[INCEPTION.get(dates[0], np.nan), close[:-1]]
    for idx, events in ex.items():
        references[idx] -= sum(cash for _, cash in events)
    # The source reference is the actual exchange reference after any ex-date adjustment.
    if "reference" in frame:
        quoted = frame.reference.to_numpy(dtype=float)
        references = np.where(np.isfinite(quoted) & (quoted > 0), quoted, references)
    limits = [band(reference, Rule(.10, False)) for reference in references]
    weeks = dates.isocalendar().week.to_numpy(dtype=int)
    months = dates.year.to_numpy() * 12 + dates.month.to_numpy() - 1
    quarters = months // 3
    rows = tuple(zip(tested.tolist(), volume.tolist(), liquidity.tolist(),
                     references.tolist(), limits, weeks.tolist(), months.tolist(), quarters.tolist()))
    return Market(dates, rows, record, ex, pay)


@dataclass
class Account:
    cash: float
    shares: int = 0
    unsettled: int = 0
    basis: float = 0.
    reference_basis: float = 0.
    receivable: float = 0.
    principal_budget: float = 0.
    dividend_budget: float = 0.
    passive_dividends: float = 0.
    from_grid: float = 0.
    from_bottom: float = 0.
    realized: float = 0.
    gross_realized: float = 0.
    transferred_profit: float = 0.

    @property
    def sellable(self):
        return self.shares - self.unsettled

    @property
    def tagged_cash(self):
        return (self.principal_budget + self.dividend_budget + self.passive_dividends
                + self.from_grid + self.from_bottom)

    def asset(self, close):
        return self.cash + self.receivable + self.shares * close

    def release_basis(self, qty):
        fraction = qty / self.shares
        basis = self.basis * fraction
        reference_basis = self.reference_basis * fraction
        self.shares -= qty
        self.basis -= basis
        self.reference_basis -= reference_basis
        return basis, reference_basis


@dataclass
class Campaign:
    start: int = -1
    last_buy: int = -1
    slices: int = 0
    budget: float = 0.
    basis: float = 0.
    peak: float = 0.
    exit_pending: bool = False


@dataclass(frozen=True)
class PortfolioResult:
    summary: dict
    ledger: pd.DataFrame | None = None
    trades: pd.DataFrame | None = None
    transfers: pd.DataFrame | None = None
    events: pd.DataFrame | None = None


@dataclass
class Session:
    i: int
    j: int
    date: pd.Timestamp
    asof: pd.Timestamp | None
    open: float
    high: float
    low: float
    close: float
    signal_open: float
    signal_close: float
    prior_signal_close: float
    prev_reference: float
    lower: float
    upper: float
    tradable: bool
    volume_cap: int
    liquidity_used: int = 0
    share_delta: int = 0
    cash_delta: float = 0.
    fees: float = 0.
    slippage: float = 0.
    payouts: float = 0.
    accruals: float = 0.


def available_profit(realized, already_transferred, fraction):
    return max(0., fraction * realized - already_transferred)


class Replay:
    def __init__(self, market, config, first, details):
        self.market, self.config, self.first, self.details = market, config, first, details
        opening = [config.capital * weight for weight in config.allocation]
        self.grid, self.long, self.bottom = self.accounts = tuple(Account(a) for a in opening)
        self.named = dict(zip(ACCOUNT_NAMES, self.accounts))
        self.initial_long = opening[1]
        self.grid_principal = opening[0]
        self.grid.principal_budget = opening[0] * config.grid_weight
        self.grid_anchor = None
        self.campaign = Campaign()
        self.bottom_count, self.bottom_fraction = BOTTOM_MODELS[config.bottom_model]
        self.bps = config.fee_bps / 10_000
        self.adverse = config.slippage_ticks * TICK
        self.fills, self.moves, self.events, self.rows, self.flows = [], [], [], [], []
        self.recorded, self.payments = {}, {}
        self.invested = config.capital
        self.dividends = self.dividends_paid = 0.
        self.reinvest_shares = self.grid_profit_shares = self.bottom_profit_shares = 0
        self.position_shares = self.trade_count = self.rejected = self.ambiguous = 0
        self.grid_sales = self.bottom_entries = self.bottom_exits = 0
        self.fees = self.slippage = self.audit = 0.
        self.bottom_share_sessions = self.grid_share_sessions = 0
        self.sequence = 0
        self.bottom_armed = True

    def next_sequence(self):
        self.sequence += 1
        return self.sequence

    def fee(self, gross):
        return max(self.config.min_fee, gross * self.bps)

    def affordable(self, cash, price):
        if cash <= 0:
            return 0
        return int(lot_floor(min(cash / (price * (1 + self.bps)),
                                 (cash - self.config.min_fee) / price), LOT))

    def price(self, day, side, reference, limit):
        if (not day.tradable or reference < day.lower - EPS or reference > day.upper + EPS
                or (side == 1 and reference >= day.upper - EPS)
                or (side == -1 and reference <= day.lower + EPS)):
            return None
        adverse = tick_round(reference + side * self.adverse)
        if side == 1:
            return min(adverse, day.upper, limit if limit is not None else day.upper)
        return max(adverse, day.lower, limit if limit is not None else day.lower)

    def fill(self, day, sleeve, side, reason, *, budget=None, quantity=None,
             reference=None, limit=None, exact=False):
        account = self.named[sleeve]
        reference = day.open if reference is None else reference
        price = self.price(day, side, reference, limit)
        if price is None:
            self.rejected += 1
            return 0, 0.
        capped = min(quantity if quantity is not None else MAX_ORDER,
                     MAX_ORDER, day.volume_cap - day.liquidity_used)
        if side == 1:
            budget = min(account.cash, budget if budget is not None else account.cash)
            capped = min(capped, self.affordable(budget, price))
        else:
            capped = min(capped, account.sellable)
        qty = int(lot_floor(capped, LOT))
        if qty == 0 or (exact and qty != quantity):
            self.rejected += 1
            return 0, 0.
        gross, fee = qty * price, self.fee(qty * price)
        slippage = qty * side * (price - reference)
        if side == 1:
            delta = -gross - fee
            account.shares += qty
            account.unsettled += qty
            account.basis += gross + fee
            account.reference_basis += qty * reference
            released = released_reference = net = 0.
        else:
            delta = gross - fee
            if account.cash + delta < -EPS:
                self.rejected += 1
                return 0, 0.
            released, released_reference = account.release_basis(qty)
            net = delta - released
            account.realized += net
            account.gross_realized += qty * reference - released_reference
        account.cash += delta
        day.cash_delta += delta
        day.share_delta += side * qty
        day.fees += fee
        day.slippage += slippage
        day.liquidity_used += qty
        self.trade_count += 1
        if self.details:
            self.fills.append(dict(sequence=self.next_sequence(), date=day.date, signal_date=day.asof, account=sleeve,
                                   side=side, reason=reason, shares=qty, price=price,
                                   open=day.open, gross=gross, commission=fee, slippage=slippage,
                                   reference=reference, lower=day.lower, upper=day.upper,
                                   limit=limit, release_basis=released,
                                   release_reference_basis=released_reference, net_realized=net))
        return qty, price

    def spend(self, day, sleeve, tag):
        account = self.named[sleeve]
        budget = getattr(account, tag)
        if budget <= EPS:
            return 0, 0.
        qty, price = self.fill(day, sleeve, 1, tag, budget=budget)
        if qty:
            remaining = budget - qty * price - self.fee(qty * price)
            setattr(account, tag, max(0., remaining))
        return qty, price

    def move(self, day, source, destination, reason, *, cash=0., shares=0):
        sender, receiver = self.named[source], self.named[destination]
        basis = reference_basis = 0.
        if cash < 0 or sender.cash + EPS < cash or sender.sellable < shares:
            raise ValueError(f"Insufficient settled holdings for {reason}")
        if shares:
            basis, reference_basis = sender.release_basis(shares)
            receiver.shares += shares
            receiver.basis += basis
            receiver.reference_basis += reference_basis
        sender.cash -= cash
        receiver.cash += cash
        if self.details:
            self.moves.append(dict(sequence=self.next_sequence(), date=day.date, source=source, destination=destination,
                                   reason=reason, cash=cash, shares=shares,
                                   basis=basis, reference_basis=reference_basis))

    def _event(self, day, event, kind, sleeve, amount, qty=None, per_share=None):
        if self.details:
            self.events.append(dict(sequence=self.next_sequence(), date=day.date, event=event, kind=kind, account=sleeve,
                                    amount=amount, shares=qty, per_share=per_share))

    def accrue(self, day):
        for event, cash in self.market.ex.get(day.i, ()):
            amounts = []
            entitled = self.recorded.pop(event, (0, 0, 0))
            for sleeve, account, qty in zip(ACCOUNT_NAMES, self.accounts, entitled):
                amount = qty * cash
                account.receivable += amount
                day.accruals += amount
                amounts.append(amount)
                self._event(day, event, "ex", sleeve, amount, qty, cash)
            self.payments[event] = amounts
            if self.grid_anchor is not None:
                self.grid_anchor = max(TICK, tick_round(self.grid_anchor - cash))

    def settle(self, day):
        for event in self.market.record.get(day.i, ()):
            self.recorded[event] = tuple(account.shares for account in self.accounts)
            for sleeve, account in self.named.items():
                self._event(day, event, "record", sleeve, 0., account.shares)
        for event in self.market.pay.get(day.i, ()):
            amounts = self.payments.pop(event, (0., 0., 0.))
            for sleeve, account, amount in zip(ACCOUNT_NAMES, self.accounts, amounts):
                account.receivable -= amount
                account.cash += amount
                day.payouts += amount
                self._event(day, event, "pay", sleeve, amount)
            grid, long, _ = amounts
            if self.config.grid_reinvest:
                self.grid.dividend_budget += grid
            else:
                self.grid.passive_dividends += grid
            routed = long * self.config.dividend_to_bottom
            if routed > EPS:
                self.move(day, LONG, BOTTOM, "dividend_to_bottom", cash=routed)
            leftover = long - routed
            self.long.dividend_budget += leftover * self.config.dividend_reinvest
            self.long.passive_dividends += leftover * (1 - self.config.dividend_reinvest)

    def contribution(self, day, month_changed, months_elapsed):
        cfg = self.config
        external = cfg.monthly if month_changed and day.j > 0 else 0.
        if external:
            for sleeve, weight in zip(ACCOUNT_NAMES, cfg.allocation):
                amount = external * weight
                self.named[sleeve].cash += amount
                self._event(day, None, "contribution", sleeve, amount)
            self.grid_principal += external * cfg.allocation[0]
            self.long.principal_budget += external * cfg.allocation[1] * cfg.long_weight
            self.invested += external
            self.flows.append({"date": day.date, "amount": external})
        scheduled = min(months_elapsed + 1, cfg.dca_months)
        if scheduled > self.long_instalments:
            self.long.principal_budget += (scheduled - self.long_instalments) * (
                self.initial_long * cfg.long_weight / cfg.dca_months)
            self.long_instalments = scheduled
        return external

    def grid_trade(self, day):
        cfg, account = self.config, self.grid
        if self.grid_anchor is None:
            qty, price = self.spend(day, GRID, "principal_budget")
            if self.price(day, 1, day.open, None) is not None:
                self.grid_anchor = price if qty else day.open
                account.principal_budget = 0.
            return False
        mark = day.prev_reference if math.isfinite(day.prev_reference) else self.grid_anchor
        equity = account.cash + account.receivable + account.shares * mark
        size = equity if cfg.grid_compound else self.grid_principal
        qty = int(lot_floor(size / 100_000 * cfg.grid_qty, LOT))
        if qty == 0 or not day.tradable:
            return False
        bid = tick_round(self.grid_anchor - cfg.grid_step)
        offer = tick_round(self.grid_anchor + cfg.grid_step)
        reserve = 0. if cfg.grid_compound else max(0., account.realized - account.transferred_profit)
        budget = account.cash - account.tagged_cash - reserve
        open_only = cfg.grid_match == "open"
        low, high = (day.open, day.open) if open_only else (day.low, day.high)
        buy_possible = day.lower - EPS <= bid < day.upper and low < bid - EPS
        sell_possible = day.upper + EPS >= offer > day.lower and high > offer + EPS
        if buy_possible and sell_possible:
            self.ambiguous += 1
            return False
        if buy_possible:
            touched = min(day.open, bid)
            filled, price = self.fill(day, GRID, 1, "grid", budget=budget, quantity=qty,
                                      reference=touched, limit=bid, exact=True)
        elif sell_possible:
            touched = max(day.open, offer)
            filled, price = self.fill(day, GRID, -1, "grid", quantity=qty,
                                      reference=touched, limit=offer, exact=True)
        else:
            return False
        if filled:
            self.grid_anchor = price
        sold = bool(filled and sell_possible)
        self.grid_sales += sold
        return sold

    def route_grid(self, day, sold, week, month, quarter):
        cfg, account = self.config, self.grid
        if not cfg.profit_fraction:
            return
        frequency = cfg.profit_frequency
        due = (frequency == "daily" or frequency == "lot" or (frequency == "trade" and sold)
               or (frequency == "weekly" and week) or (frequency == "monthly" and month)
               or (frequency == "quarterly" and quarter))
        if not due:
            return
        net_available = available_profit(account.realized, account.transferred_profit, cfg.profit_fraction)
        amount = min(account.cash - account.tagged_cash, net_available)
        if amount <= EPS:
            return
        to_bottom = amount * cfg.profit_to_bottom
        to_long = amount - to_bottom
        if frequency == "lot":
            gross = day.close * LOT
            one_lot = gross + self.fee(gross)
            if (to_long > EPS and to_long + self.long.from_grid < one_lot - EPS
                    or to_long <= EPS and to_bottom < one_lot - EPS):
                return
        if to_long > EPS:
            self.move(day, GRID, LONG, "grid_profit", cash=to_long)
            self.long.from_grid += to_long
        if to_bottom > EPS:
            self.move(day, GRID, BOTTOM, "grid_profit", cash=to_bottom)
        account.transferred_profit += amount

    def bottom_exit_signaled(self, day, trend):
        cfg, campaign = self.config, self.campaign
        mode = cfg.bottom_exit
        if day.j <= campaign.start or not math.isfinite(day.prior_signal_close):
            return False
        level = day.prior_signal_close
        campaign.peak = max(campaign.peak, level)
        change = level * self.bottom.shares / campaign.basis - 1
        if mode in {"target", "profit_transfer", "position_transfer"}:
            return change >= (cfg.exit_value or .10)
        if mode == "time":
            return day.j - campaign.start >= (cfg.exit_value or 60)
        if mode == "trend":
            return trend
        if mode == "trailing":
            return (campaign.peak * self.bottom.shares > campaign.basis and
                    level / campaign.peak - 1 <= -(cfg.exit_value or .10))
        if mode == "stop":
            return change <= -(cfg.exit_value or .10)
        return False

    def sell_bottom(self, day):
        cfg, account = self.config, self.bottom
        keep = cfg.bottom_keep or float(cfg.bottom_exit == "position_transfer")
        kept = int(lot_floor(account.sellable * keep, LOT))
        to_sell = account.sellable - kept
        if to_sell:
            qty, _ = self.fill(day, BOTTOM, -1, "bottom_exit", quantity=to_sell, exact=True)
            if not qty:
                return
        if kept:
            self.move(day, BOTTOM, LONG, "bottom_position", shares=kept)
            self.position_shares += kept
        self.bottom_exits += 1
        fraction = cfg.bottom_profit_fraction or float(cfg.bottom_exit == "profit_transfer")
        amount = min(account.cash, available_profit(account.realized, account.transferred_profit, fraction))
        if amount > EPS:
            self.move(day, BOTTOM, LONG, "bottom_profit", cash=amount)
            self.long.from_bottom += amount
            account.transferred_profit += amount
        self.campaign = Campaign()

    def bottom_trade(self, day, low, score, trend):
        account, campaign = self.bottom, self.campaign
        if not low:
            self.bottom_armed = True
        if account.shares and (campaign.exit_pending or self.bottom_exit_signaled(day, trend)):
            campaign.exit_pending = True
            if low:
                self.bottom_armed = False
            if day.tradable:
                self.sell_bottom(day)
            return
        if (not low or not self.bottom_count or account.cash <= EPS
                or campaign.slices >= self.bottom_count or not day.tradable):
            return
        if campaign.slices and day.j - campaign.last_buy < 5:
            return
        if not account.shares and not self.bottom_armed:
            return
        if not campaign.slices:
            campaign.budget = account.cash
        fraction = self.bottom_fraction
        if self.config.bottom_model == "D8":
            fraction = min(1., max(.10, (score - 50) / 50)) if math.isfinite(score) else .10
        qty, price = self.fill(day, BOTTOM, 1, "bottom_entry", budget=campaign.budget * fraction)
        if qty:
            if campaign.start < 0:
                campaign.start = day.j
                self.bottom_entries += 1
                self.bottom_armed = False
            campaign.last_buy = day.j
            campaign.slices += 1
            campaign.basis += (qty * price + self.fee(qty * price)) * (day.signal_open / day.open)

    def rebalance(self, day, low, quarter):
        if not self.config.dynamic or not quarter:
            return
        source, destination = (GRID, BOTTOM) if low else (BOTTOM, LONG)
        account = self.named[source]
        # Redeploy only untagged idle cash. No market orders or share transfers.
        equity = sum(a.asset(day.close) for a in self.accounts)
        untagged = account.cash - account.tagged_cash
        if source == GRID:
            untagged -= max(0., account.realized - account.transferred_profit)
        available = min(.05 * equity, .25 * untagged)
        if available > EPS:
            self.move(day, source, destination, "dynamic_cash", cash=available)
            if destination == LONG:
                self.long.principal_budget += available

    def long_trade(self, day, low):
        self.spend(day, LONG, "principal_budget")
        if not self.config.dividend_low_only or low:
            qty, _ = self.spend(day, LONG, "dividend_budget")
            self.reinvest_shares += qty
        qty, _ = self.spend(day, LONG, "from_grid")
        self.grid_profit_shares += qty
        qty, _ = self.spend(day, LONG, "from_bottom")
        self.bottom_profit_shares += qty

    def close(self, day, external, previous_asset, previous_cash, previous_shares, previous_receivable):
        grid, long, bottom = self.accounts
        self.fees += day.fees
        self.slippage += day.slippage
        self.dividends += day.accruals
        self.dividends_paid += day.payouts
        cash = grid.cash + long.cash + bottom.cash
        receivable = grid.receivable + long.receivable + bottom.receivable
        shares = grid.shares + long.shares + bottom.shares
        asset = cash + receivable + shares * day.close
        marked = shares * day.close - grid.reference_basis - long.reference_basis - bottom.reference_basis
        gross_realized = grid.gross_realized + bottom.gross_realized + long.gross_realized
        self.audit = max(
            self.audit, abs(cash - (previous_cash + external + day.payouts + day.cash_delta)),
            abs(receivable - (previous_receivable + day.accruals - day.payouts)),
            abs(shares - previous_shares - day.share_delta),
            abs(asset - self.invested - (marked + gross_realized + self.dividends - self.fees - self.slippage)),
            grid.tagged_cash - grid.cash, long.tagged_cash - long.cash, bottom.tagged_cash - bottom.cash,
            -grid.cash, -long.cash, -bottom.cash, -receivable,
        )
        if self.audit > 1e-5:
            raise ArithmeticError(f"Portfolio failed reconciliation on {self.market.dates[day.i].date()}: {self.audit}")
        self.bottom_share_sessions += bottom.shares > 0
        self.grid_share_sessions += grid.shares > 0
        daily_return = asset / (previous_asset + external) - 1
        if self.details:
            row = dict(date=day.date, signal_date=day.asof, open=day.open, close=day.close,
                       previous_reference=day.prev_reference, lower=day.lower, upper=day.upper,
                       cash=cash, receivable=receivable, shares=shares, asset=asset,
                       external_flow=external, invested_capital=self.invested, fees=day.fees,
                       slippage=day.slippage, dividend_accrual=day.accruals, dividend_payment=day.payouts,
                       dividends=self.dividends, dividends_paid=self.dividends_paid, daily_return=daily_return,
                       market_profit=marked, grid_realized=grid.realized, bottom_realized=bottom.realized,
                       grid_gross_realized=grid.gross_realized, bottom_gross_realized=bottom.gross_realized,
                       grid_profit_transferred=grid.transferred_profit,
                       bottom_profit_transferred=bottom.transferred_profit,
                       reinvest_shares=self.reinvest_shares, grid_profit_shares=self.grid_profit_shares,
                       bottom_profit_shares=self.bottom_profit_shares, bottom_position_shares=self.position_shares)
            for name, account in self.named.items():
                row.update({f"{name}_cash": account.cash, f"{name}_shares": account.shares,
                            f"{name}_basis": account.basis, f"{name}_reference_basis": account.reference_basis,
                            f"{name}_receivable": account.receivable, f"{name}_unsettled": account.unsettled,
                            f"{name}_asset": account.asset(day.close),
                            f"{name}_tagged_cash": account.tagged_cash,
                            f"{name}_dividend_budget": account.dividend_budget,
                            f"{name}_grid_profit_budget": account.from_grid,
                            f"{name}_bottom_profit_budget": account.from_bottom})
            self.rows.append(row)
        return daily_return, (shares * day.close / asset), asset, cash, shares, receivable, marked

    def run(self, start, end, trigger, score, reversal):
        market, cfg = self.market, self.config
        returns = np.empty(end - start)
        asset = cash = cfg.capital
        shares = receivable = utilization = 0
        start_month = market.rows[start][-2]
        previous_week, previous_month, previous_quarter = market.rows[start][-3:]
        self.long_instalments = 0
        bottom_position_utilization = 0.
        for j, i in enumerate(range(start, end)):
            prices, volume, liquidity, reference, limits, week, month, quarter = market.rows[i]
            day = Session(i, j, market.dates[i] if self.details or i == start or month != previous_month else None,
                          market.dates[i - 1] if i and self.details else None, *prices,
                          market.rows[i - 1][0][-1] if i else np.nan, reference, *limits, volume > 0,
                          int(lot_floor(liquidity * cfg.max_participation, LOT))
                          if math.isfinite(liquidity) else MAX_ORDER)
            for account in self.accounts:
                account.unsettled = 0
            new_week, new_month, new_quarter = week != previous_week, month != previous_month, quarter != previous_quarter
            external = self.contribution(day, new_month, month - start_month)
            self.accrue(day)
            low, points, trend = trigger[i], score[i], reversal[i]
            self.long_trade(day, low)
            self.bottom_trade(day, low, points, trend)
            sold = self.grid_trade(day) if self.grid_principal else False
            if cfg.grid_reinvest:
                qty, _ = self.spend(day, GRID, "dividend_budget")
                self.reinvest_shares += qty
            self.route_grid(day, sold, new_week, new_month, new_quarter)
            self.rebalance(day, low, new_quarter)
            self.settle(day)
            values = self.close(day, external, asset, cash, shares, receivable)
            returns[j], use, asset, cash, shares, receivable, marked = values
            utilization += use
            bottom_position_utilization += self.bottom.shares * day.close / asset
            previous_week, previous_month, previous_quarter = week, month, quarter
        nav = np.cumprod(1 + returns)
        dd = nav / np.maximum.accumulate(np.maximum(1., nav)) - 1
        annual = nav[-1] ** (252 / len(nav)) - 1
        volatility = returns.std(ddof=1) * np.sqrt(252) if len(nav) > 1 else np.nan
        downside = np.sqrt(np.square(np.minimum(returns, 0.)).mean() * 252)
        mean = returns.mean() * 252
        longest = max((sum(1 for _ in run) for loss, run in groupby(dd < -EPS) if loss), default=0)
        xirr_context = SimpleNamespace(capital=cfg.capital, flows=self.flows)
        last = market.dates[end - 1]
        xirr = money_weighted(xirr_context, self.first, last, asset)
        summary = dict(initial_capital=cfg.capital, external_contributions=self.invested - cfg.capital,
                       invested_capital=self.invested, final_asset=asset, net_profit=asset - self.invested,
                       start=self.first, end=last, sessions=len(nav), total_return=nav[-1] - 1,
                       annualized_return=annual, max_drawdown=dd.min(), sharpe=ratios(mean, volatility),
                       sortino=ratios(mean, downside), calmar=ratios(annual, -dd.min()),
                       annualized_volatility=volatility, avg_utilization=utilization / len(nav),
                       max_drawdown_sessions=longest, xirr=xirr, trades=self.trade_count,
                       fees=self.fees, slippage=self.slippage, final_shares=shares, final_cash=cash,
                       dividend_receivable=receivable, dividends=self.dividends, dividends_paid=self.dividends_paid,
                       reinvest_shares=self.reinvest_shares, grid_profit_shares=self.grid_profit_shares,
                       bottom_profit_shares=self.bottom_profit_shares, bottom_position_shares=self.position_shares,
                       grid_realized=self.grid.realized, bottom_realized=self.bottom.realized,
                       grid_gross_realized=self.grid.gross_realized, bottom_gross_realized=self.bottom.gross_realized,
                       grid_profit_transferred=self.grid.transferred_profit,
                       bottom_profit_transferred=self.bottom.transferred_profit,
                       market_profit=marked, options_profit=0., audit_error=self.audit,
                       bottom_avg_utilization=bottom_position_utilization / len(nav),
                       bottom_active_sessions=self.bottom_share_sessions, grid_active_sessions=self.grid_share_sessions,
                       grid_sales=self.grid_sales, bottom_entries=self.bottom_entries, bottom_exits=self.bottom_exits,
                       rejected_orders=self.rejected, ambiguous_grid_sessions=self.ambiguous)
        for name, account in self.named.items():
            weight = cfg.allocation[ACCOUNT_NAMES.index(name)]
            summary.update({f"{name}_asset": account.asset(day.close), f"{name}_cash": account.cash,
                            f"{name}_shares": account.shares, f"{name}_initial_cash": cfg.capital * weight})
        if not self.details:
            return PortfolioResult(summary)
        ledger = pd.DataFrame(self.rows).assign(twr_index=nav, drawdown=dd)
        return PortfolioResult(summary, ledger,
                               pd.DataFrame(self.fills, columns=TRADE_COLUMNS),
                               pd.DataFrame(self.moves, columns=TRANSFER_COLUMNS),
                               pd.DataFrame(self.events, columns=EVENT_COLUMNS))


TRADE_COLUMNS = ["sequence", "date", "signal_date", "account", "side", "reason", "shares", "price", "open",
                 "gross", "commission", "slippage", "reference", "lower", "upper", "limit",
                 "release_basis", "release_reference_basis", "net_realized"]
TRANSFER_COLUMNS = ["sequence", "date", "source", "destination", "reason", "cash", "shares", "basis", "reference_basis"]
EVENT_COLUMNS = ["sequence", "date", "event", "kind", "account", "amount", "shares", "per_share"]


def run_portfolio(market, config, start=None, end=None, trigger=None, score=None, reversal=None, details=False):
    """Use only the previous completed daily signal for execution decisions."""
    dates = market.dates
    first = int(dates.searchsorted(pd.Timestamp(start))) if start is not None else 0
    last = int(dates.searchsorted(pd.Timestamp(end), side="right")) if end is not None else len(dates)
    if first >= last:
        raise ValueError("No ETF sessions in requested replay interval")

    def lag(series, default, dtype):
        if series is None:
            return np.full(len(dates), default, dtype=dtype)
        values = series.reindex(dates).to_numpy(dtype=dtype, na_value=default)
        return np.r_[default, values[:-1]]

    replay = Replay(market, config, dates[first], details)
    return replay.run(first, last, lag(trigger, False, bool), lag(score, np.nan, float),
                      lag(reversal, False, bool))
