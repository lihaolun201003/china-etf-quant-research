"""Independent account replay checks for Phase 9 strategy decisions and deposits."""
from fractions import Fraction
from math import floor

import pandas as pd

from .phase4_grid_audit import audit
from .phase9_replay import GRID, Policy, target_order


class Decisions:
    @staticmethod
    def round_price(value, tick):
        units = Fraction(str(value)) / Fraction(str(tick))
        return floor(units + Fraction(1, 2)) * tick

    def __init__(self, sleeve, strategy, signals, states):
        self.sleeve = sleeve
        self.policy = Policy(strategy, signals, states)
        self.previous = None
        self.width_clock = None
        self.initial = sleeve.capital
        self.principal = sleeve.capital
        self.old_full = dict.fromkeys((1, -1), sleeve.initial_grid_qty)
        self.deposits = iter(sleeve.flows)
        self.flow_errors = []
        self.last_global_qty = sleeve.initial_grid_qty

    def opening(self, session, cash, shares, qty):
        self.new_month = bool(self.previous is not None and self.previous.date.month != session.date.month)
        flow = self.sleeve.monthly if self.new_month else 0
        self.principal += flow
        if flow:
            expected = {"date": session.date, "amount": flow,
                        "at": session.open_at - pd.Timedelta(minutes=1)}
            if next(self.deposits, None) != expected:
                self.flow_errors.append("deposit_schedule")
        if self.new_month and self.sleeve.resize and self.policy.family in GRID:
            previous_mark = next((b.close for b in reversed(self.previous.bars) if b.volume), self.previous.reference)
            qty = int((cash + flow + shares * previous_mark) // 5000) * 100
        if self.policy.family in GRID:
            seed = self.initial * .2
        else:
            dca = self.policy.p.get("allocation") == "dca"
            allocation_day = self.previous is None or flow or not dca
            seed = (self.principal if dca else self.initial) * self.sleeve.case.weight if allocation_day else None
        return flow, qty, seed

    def reset(self, qty):
        self.old_full = {side: self.policy.quota(side, qty) for side in (1, -1)}
        return dict(self.old_full)

    def begin(self, session, quota, qty):
        self.policy.open(session.date, self.previous is None)
        if (self.previous is None or quota == self.old_full or self.last_global_qty != qty
                or (session.ex_action and session.ex_action.split != 1)):
            quota = self.reset(qty)
        self.last_global_qty = qty
        return quota

    def complete(self, at, qty):
        self.width_clock = at
        return self.reset(qty)

    def width(self, anchor, moved_at, side):
        return self.policy.use_width(anchor, self.width_clock or moved_at, side)

    def check_order(self, check, same, session, order, cash, shares, sellable, anchor, moved_at,
                    generation, quota, seed_cash, seed_shares, seed_gross, last_seed_fill,
                    marks, lower, upper):
        valid_signal = self.policy.signal["asof"] < session.open_at
        check(valid_signal, "completed_daily_signal")
        if order.parent_id == "seed":
            check(self.policy.family == "S8" or self.policy.mode == "grid", "seed_grid_state")
            return
        if not order.active:
            check(self.policy.mode == "grid" and self.policy.quota(order.side, self.last_global_qty) > 0,
                  "grid_filter")
            if self.width_clock is None:
                self.width_clock = last_seed_fill
            if order.side == 1:
                current_mark = next((value for at, value in reversed(marks.items()) if at <= order.created_at),
                                    session.reference)
                check(self.policy.allows_buy(cash, shares, current_mark, order.qty, order.limit,
                                             self.sleeve.book.fee(order.limit * order.qty)), "grid_weight_cap")
            return
        mark = marks.get(order.signal_at)
        check(order.parent_id == "target" and self.policy.target is not None and mark is not None,
              "active_target_signal")
        if mark is None or self.policy.target is None:
            return
        clocks = {bar.start: bar.end for bar in session.bars}
        first = order.created_at == session.open_at
        expected_mark_time = max(t for t in marks if t <= order.created_at)
        check(order.signal_at == expected_mark_time and order.expires_at == clocks.get(order.created_at),
              "target_execution_clock")
        if self.policy.family == "S4":
            p = self.policy.p
            period = {"week": "W-FRI", "month": "M"}.get(p["frequency"])
            check(p["frequency"] == "bar" or first and (
                period is None or self.previous is None
                or self.previous.date.to_period(period) != session.date.to_period(period)), "rebalance_check_date")
            check(abs(shares * mark / (cash + shares * mark) - self.policy.target) + 1e-7 >= p["band"],
                  "rebalance_threshold")
        else:
            check(first and order.signal_at == session.asof, "target_next_open")
        side, price, quantity = target_order(self.policy.target, cash, shares, sellable, mark, lower, upper,
                                             self.sleeve.book.execution, self.sleeve.book.fee)
        check(order.side == side, "target_side")
        same(order.limit, price, "target_limit")
        same(order.qty, quantity, "target_quantity")

    def snapshot(self, check, same, session, row, anchor, generation):
        check(row["mode"] == self.policy.mode and row["target"] == self.policy.target
              and row["state"] == self.policy.state, "state_transition")
        check(row["signal_asof"] == self.policy.signal["asof"] < session.open_at == session.bars[0].start,
              "daily_signal_asof")
        same(row["contributed_total"], self.principal, "contributed_total")
        same(row["grid_generation"], generation, "grid_generation")
        if anchor is not None:
            same(row["anchor"], anchor, "daily_anchor")
        self.previous = session


def verify_account(sleeve, strategy, sessions, signals, states, daily, performance):
    checker = Decisions(sleeve, strategy, signals, states)
    checked = audit(sleeve, sessions, opening=checker.opening, strategy=checker)
    units = float(sleeve.capital)
    value = peak = 1.
    max_error = 0.
    for row in daily.itertuples(index=False):
        units += row.external_flow / value
        value = (row.cash + row.shares * row.mark) / units
        peak = max(peak, value)
        max_error = max(max_error, abs(value - row.twr_index), abs(value / peak - 1 - row.drawdown))
    errors = checker.flow_errors
    if next(checker.deposits, None):
        errors.append("undeclared_deposit")
    if len({fill["at"] for fill in sleeve.book.fills}) != len(sleeve.book.fills):
        errors.append("multiple_fills_per_bar")
    if max_error > 1e-9 or abs(checked["audited_final_asset"] - checker.principal - performance["net_profit"]) > 1e-6:
        errors.append("flow_adjusted_return")
    if abs(sum(row.investment_pnl for row in daily.itertuples(index=False)) - performance["net_profit"]) > 1e-6:
        errors.append("investment_pnl_total")
    first, last = sessions[0].date, sessions[-1].date
    growth = 1 + performance["xirr"]
    if last > first:
        discounted = sum(flow["amount"] / growth ** ((flow["date"] - first).days / 365)
                         for flow in sleeve.flows)
        residual = checked["audited_final_asset"] / growth ** ((last - first).days / 365) - sleeve.capital - discounted
        if abs(residual) > 1e-6:
            errors.append("xirr_residual")
    else:
        residual = None
    return {**checked, "passed": checked["passed"] and not errors, "errors": checked["errors"] + len(errors),
            "details": "; ".join(filter(None, (checked["details"], *errors))),
            "audited_principal": checker.principal, "max_twr_error": max_error,
            "xirr_npv_residual": residual}
