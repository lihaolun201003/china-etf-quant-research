"""Phase 9 policies on the Phase 4–8 order book, matcher and cash ledger."""
from dataclasses import replace
import math

import pandas as pd

from ..backtest import lot_floor, tick_round
from .matching import DAILY_OPEN_TO_CLOSE, Matcher
from .oms import EPS
from .phase4_grid import Case
from .phase5_sleeve import LongSleeve


GRID = {"S0", "S1", "S2", "S6", "S7"}
TARGET_COLLAR_BPS = 100


def grid_width(family, p, signal, anchor, side):
    if family == "S2":
        return max(.001, tick_round(anchor * p["step"]))
    if family == "S1" or (family == "S6" and p["mechanism"] == "E") or family == "S7":
        period = p.get("period", 14)
        prefix = "bar" if p.get("source") == "bar" and f"bar{period}" in signal else "atr"
        value = signal.get(f"{prefix}{period}")
        if value is not None and math.isfinite(value):
            multiple = p.get("multiple", p.get("variant", 1))
            base = tick_round(max(.005, min(.05, value * multiple / signal["raw_factor"])))
        else:
            return None
    else:
        base = .01
    if family == "S6" and p["mechanism"] == "C" and signal[p["indicator"]] == -side:
        return tick_round(base * p["variant"])
    return base


def confirmed_states(rows, confirmations):
    states = {}
    previous = state = count = 0
    for date, row in rows.items():
        candidate = row["state"] if pd.notna(row["state"]) else 0
        count = count + 1 if previous == candidate else 1
        if count >= confirmations:
            state = candidate
        states[date] = state
        previous = candidate
    return states


class Policy:
    """The policy receives a previous-session signal, then known ledger marks."""

    def __init__(self, strategy, signals, states):
        self.family = strategy.family
        self.p = strategy.parameters
        self.signals = signals
        self.states = states
        self.in_trade = False
        self.peak = None
        self.stop = None
        self.mode = None

    def open(self, day, first):
        p, family = self.p, self.family
        self.signal = signal = self.signals[day]
        self.state = self.states[day] if family == "S7" else None
        self.direction = signal[p["indicator"]] if family in {"S5", "S6"} else 0
        self.mode, self.target = ("grid", None) if family in GRID else ("target", None)
        if family == "S3":
            breached = self.stop is not None and signal["low"] <= self.stop
            if self.in_trade and (signal[f"exit{p['exit']}"] is True or breached):
                self.in_trade, self.peak, self.stop = False, None, None
            elif self.in_trade or signal[f"break{p['entry']}"] is True:
                self.in_trade = True
                self.peak = max(self.peak or 0, signal["high"])
                if p["stop"]:
                    self.stop = max(self.stop or 0, self.peak - p["stop"] * signal["atr14"])
            self.target = p["target"] if self.in_trade else 0
        elif family == "S4":
            self.target = p["target"]
        elif family == "S5":
            self.target = p["up"] if self.direction > 0 else p["down"]
        elif family == "S7" and not first:
            if self.state == 1 and p["up"] == "target":
                self.mode, self.target = "target", .8
            elif self.state == -1 and p["down"] != "grid":
                self.mode, self.target = "target", p["down"]

    def use_width(self, anchor, generation_time, side):
        family, p = self.family, self.p
        signal = self.signal
        if family == "S1" and p["refresh"] == "fill" and generation_time is not None:
            # Ex-date rebasing changes the raw scale without completing a grid leg.
            reference_day = generation_time.normalize()
            signal = {**self.signals[reference_day], "raw_factor": self.signal["raw_factor"]}
        if family == "S7" and (self.state != 0 or p["flat"] == "fixed"):
            return .01
        width = grid_width(family, p, signal, anchor, side)
        return grid_width(family, p, self.signal, anchor, side) if width is None else width

    def quota(self, side, total):
        if self.family == "S7":
            if (self.state == 1 and side == -1) or (self.state == -1 and side == 1):
                return 0
            return total
        if self.family != "S6":
            return total
        mechanism, variant = self.p["mechanism"], self.p["variant"]
        applies = (mechanism == "A" and self.direction < 0 and side == 1
                   or mechanism == "B" and self.direction > 0 and side == -1)
        if applies:
            return 0 if variant == "pause" else max(100, int(total // 200) * 100) if total else 0
        if mechanism == "E" and self.direction < 0 and side == 1:
            return 0
        return total

    def allows_buy(self, cash, shares, mark, qty, price, fee):
        if self.family == "S6" and self.p["mechanism"] == "D":
            cap = self.p["variant"] if self.direction < 0 else .8 if self.direction > 0 else .6
            asset = cash + shares * mark
            return (shares + qty) * mark <= cap * (asset + qty * (mark - price) - fee) + EPS
        return True


def target_order(target, cash, shares, sellable, mark, lower, upper, execution, fee):
    lot = execution.lot
    asset = cash + mark * shares
    desired = lot_floor(asset * target / mark, lot)
    side = 1 if desired > shares else -1
    price = tick_round(mark * (1 + side * TARGET_COLLAR_BPS / 10000))
    price = min(upper, price) if side == 1 else max(lower, price)
    qty = abs(desired - shares)
    if side == 1:
        budget = min(cash, target * asset - shares * mark)
        qty = min(qty, lot_floor(max(0, budget) / price, lot))
        while qty and qty * price + fee(qty * price) > budget + EPS:
            qty -= lot
    else:
        qty = lot_floor(min(qty, sellable), lot)
        while qty and cash + qty * price < fee(qty * price) - EPS:
            qty -= lot
    return side, price, qty


class StrategySleeve(LongSleeve):
    def __init__(self, eid, strategy, execution, capital, collar, monthly, costs, signals, states,
                 *, resize=False):
        grid = strategy.family in GRID
        weight = .2 if grid else strategy.parameters.get("target", 0) if strategy.family == "S8" else 0
        bps, minimum, ticks = costs
        qty = capital // 5000 * 100 if grid else 0
        case = Case(eid, strategy.key, "A", strategy.family, weight, .01, qty, "base", bps, minimum)
        super().__init__("510050", case, execution, capital, collar, ticks)
        self.policy = Policy(strategy, signals, states)
        self.monthly, self.resize = monthly, resize
        self.initial_grid_qty = qty
        self.total_contributed = capital
        self.flows = []
        self.width_clock = None
        self.generation_qty = dict(self.remainders)
        self.initial_hold_complete = False

    def reset_quotas(self):
        self.remainders = {side: self.policy.quota(side, self.case.qty) for side in (1, -1)}
        self.generation_qty = dict(self.remainders)

    def begin(self, session):
        previous = self.rows[-1] if self.rows else None
        new_month = bool(previous and previous["date"].to_period("M") != session.date.to_period("M"))
        self.external_flow = self.monthly if new_month else 0
        dca = self.policy.p.get("allocation") == "dca"
        self.allocation_day = (previous is None or bool(self.external_flow)) if dca else not self.initial_hold_complete
        if self.external_flow:
            self.flows.append(dict(date=session.date, amount=self.external_flow,
                                   at=session.open_at - pd.Timedelta(minutes=1)))
            self.book.cash += self.external_flow
            self.total_contributed += self.external_flow
        self.policy.open(session.date, previous is None)
        resized = False
        if new_month and self.resize and self.policy.family in GRID:
            equity = self.book.cash + previous["market_value"]
            qty = int(equity // 5000) * 100
            if qty != self.case.qty:
                self.case = replace(self.case, qty=qty)
                self.blocked.clear()
                resized = True
        super().begin(session)
        if (resized or previous is None or (session.ex_action and session.ex_action.split != 1)
                or self.remainders == self.generation_qty):
            self.reset_quotas()
        self.cash_floor = min(self.cash_floor, self.book.cash)
        self.last_eligible = previous["date"] if previous else None

    def seed(self, bar, observed, asof, *, submitted_at=None, budget=None):
        if self.policy.family == "S8":
            if self.allocation_day and self.case.weight:
                dca = self.policy.p.get("allocation") == "dca"
                principal = self.total_contributed if dca else self.capital
                if dca or not self.initial_hold_complete:
                    super().seed(bar, observed, asof, budget=principal * self.case.weight - self.seed_spent)
        elif self.policy.family in GRID and self.policy.mode == "grid":
            super().seed(bar, observed, asof)

    def finish_seed(self, at):
        if self.policy.family == "S8":
            self.seed_at = at
            self.initial_hold_complete = True
        else:
            super().finish_seed(at)
            if self.width_clock is None:
                self.width_clock = at

    def quotes(self, at, session):
        if self.policy.mode != "grid" or not self.case.qty or self.anchor is None:
            return
        if self.policy.family == "S0":
            super().quotes(at, session)
            return
        working = {o.side for o in self.book.working()}
        lower, upper = self.book.bands[self.code]
        for side, qty in self.remainders.items():
            if not qty or side in working or not self.policy.quota(side, self.case.qty):
                continue
            width = self.policy.use_width(self.anchor, self.width_clock, side)
            if width is None:
                continue
            price = tick_round(self.anchor - side * width)
            gross = price * qty
            position = self.book.positions.get(self.code)
            shares = position.shares if position else 0
            if side == 1 and not self.policy.allows_buy(self.book.cash, shares, self.mark, qty, price, self.book.fee(gross)):
                continue
            reason = ("outside_exchange_band" if not lower - EPS <= price <= upper + EPS or price <= 0
                      else "insufficient_cash" if side == 1 and gross + self.book.fee(gross) > self.book.free_cash + EPS
                      else "insufficient_sellable_or_t1" if side == -1 and qty > self.book.free_sellable(self.code) + EPS
                      else "")
            if reason and self.blocked.get(side) == reason:
                continue
            order = self.order(f"grid-{self.generation}-{side}", side, price, qty, at,
                               max(self.anchor_at, session.asof), session.close_at)
            self.labels[order.order_id] = tuple(sorted((self.anchor, price)))
            if order.reason != reason:
                raise RuntimeError("Quote precheck disagrees with the OMS")
            if reason:
                self.blocked[side] = reason
                self.shortages[reason] += 1
            else:
                self.blocked.pop(side, None)

    def target(self, session, bar, asof, first_bar):
        if self.policy.target is None:
            return
        position = self.book.positions.get(self.code)
        shares = position.shares if position else 0
        if self.policy.family == "S4":
            p = self.policy.p
            period = {"week": "W-FRI", "month": "M"}.get(p["frequency"])
            eligible = p["frequency"] == "bar" or first_bar and (
                period is None or self.last_eligible is None
                or session.date.to_period(period) != self.last_eligible.to_period(period))
            weight = shares * self.mark / (self.book.cash + shares * self.mark)
            if not eligible or abs(weight - self.policy.target) + EPS < p["band"]:
                return
        elif not first_bar:
            return
        lower, upper = self.book.bands[self.code]
        side, price, qty = target_order(self.policy.target, self.book.cash, shares,
                                       self.book.free_sellable(self.code), self.mark, lower, upper,
                                       self.book.execution, self.book.fee)
        if qty:
            self.order("target", side, price, qty, bar.start, asof, bar.end, active=True)

    def after_fill(self, fill, at):
        if fill["parent_id"] == "target":
            self.account(fill, pair=False)
            self.cash_floor = min(self.cash_floor, self.book.cash)
            return
        generation = self.generation
        super().after_fill(fill, at)
        if self.policy.family == "S8" and self.seed_remaining == 0:
            self.seed_remaining = None
        if generation != self.generation or (self.seed_at == at and self.width_clock is None):
            self.width_clock = at
            self.reset_quotas()

    def run(self, sessions):
        if sessions[0].bars[0].minutes == DAILY_OPEN_TO_CLOSE:
            self.matcher = Matcher(self.book, self.case.mode, skip_two_sided=True,
                                   adverse_ticks=self.matcher.adverse_ticks, daily=True)
        for session in sessions:
            self.begin(session)
            self.mark, asof = session.reference, session.asof
            refresh = True
            for i, bar in enumerate(session.bars):
                if self.anchor is None or self.policy.family == "S8":
                    self.seed(bar, self.mark, asof)
                if refresh:
                    self.quotes(bar.start, session)
                self.target(session, bar, asof, i == 0)
                previous = len(self.book.fills)
                if self.book.working():
                    self.matcher.on_bars((bar,))
                refresh = len(self.book.fills) > previous
                for fill in self.book.fills[previous:]:
                    self.after_fill(fill, bar.end)
                if bar.volume:
                    self.mark, asof = bar.close, bar.end
            pos = self.book.positions.get(self.code)
            shares = pos.shares if pos else 0
            self.end(session, dict(date=session.date, cash=self.book.cash, shares=shares,
                                   mark=self.mark, market_value=shares * self.mark,
                                   sellable=pos.sellable(session.date, False) if pos else 0,
                                   anchor=self.anchor, grid_generation=self.generation,
                                   realized=self.realized, unrealized=shares * self.mark - self.basis,
                                   external_flow=self.external_flow, grid_qty=self.case.qty,
                                   contributed_total=self.total_contributed, signal_asof=self.policy.signal["asof"],
                                   state=self.policy.state, mode=self.policy.mode, target=self.policy.target,
                                   cash_shortages=self.shortages["insufficient_cash"],
                                   sellable_shortages=self.shortages["insufficient_sellable_or_t1"]))
        return self

    def pair_count(self):
        return sum(int(volume // (self.initial_grid_qty or 100)) for volume in self.pairs.volume.values())
