"""Phase 5 uses the Phase 4 sleeve, with verified distribution handling."""
from collections import deque

import numpy as np

from ..backtest import tick_round
from .oms import EPS
from .phase4_grid import Sleeve


class LongSleeve(Sleeve):
    def __init__(self, code, case, execution, capital, collar, adverse_ticks):
        super().__init__(code, case, execution, capital, collar)
        self.matcher.adverse_ticks = adverse_ticks
        self.entitled = {}
        self.adjustments = []
        self.epoch = 0
        self.dividend_income = 0.
        self.charged = 0.

    def begin(self, session):
        event = session.ex_action
        position = self.book.positions.get(self.code)
        old_shares = position.shares if position else 0.
        splits = {self.code: (event.split, 0.)} if event else None
        self.book.begin(session.open_at, {self.code: session.rule}, {self.code: session.reference}, splits)
        if event:
            old_anchor = self.anchor
            self.epoch += 1
            self.lots = deque((qty * event.split, cost / event.split) for qty, cost in self.lots)
            if self.anchor is not None:
                self.anchor = tick_round((self.anchor - event.cash) / event.split)
                self.anchor_at = session.open_at
                if event.split != 1:
                    self.generation += 1
                    self.remainders = dict.fromkeys((1, -1), self.case.qty)
            self.adjustments.append(dict(type="ex", date=session.date, old_anchor=old_anchor,
                                         new_anchor=self.anchor, split=event.split, dividend=event.cash,
                                         shares=old_shares))
        if session.pay_action:
            event = session.pay_action
            shares = self.entitled.pop(event.ex, 0.)
            credit = shares * event.cash
            self.book.cash += credit
            self.dividend_income += credit
            self.adjustments.append(dict(type="payment", date=session.date, shares=shares, credit=credit))

    def pair_edge(self, order_id):
        return self.epoch, *super().pair_edge(order_id)

    def account(self, fill, *, pair=True):
        super().account(fill, pair=pair)
        self.charged += fill["commission"]

    def end(self, session, snapshot):
        if session.record_action:
            self.entitled[session.record_action.ex] = snapshot["shares"]
            self.adjustments.append(dict(type="record", date=session.date, shares=snapshot["shares"]))
        self.rows.append({**snapshot, "commission_cumulative": self.charged,
                          "dividend_income": self.dividend_income, "grid_profit_cumulative": self.pairs.profit})

    def sold_out_count(self):
        shares = np.array(self.share_path)
        return int(((shares[:-1] > EPS) & (shares[1:] <= EPS)).sum())

    def longest_block(self, sessions, side):
        code = "insufficient_cash" if side == 1 else "insufficient_sellable_or_t1"
        slots = {bar.start: i for i, bar in enumerate(bar for session in sessions for bar in session.bars)}
        started, longest = None, 0
        for order in self.book.orders.values():
            if order.side != side or order.active:
                continue
            slot = slots[order.submitted_at]
            if order.status == "rejected" and order.reason == code:
                if started is None:
                    started = slot
            elif started is not None:
                longest = max(longest, slot - started)
                started = None
        return max(longest, len(slots) - started) if started is not None else longest
