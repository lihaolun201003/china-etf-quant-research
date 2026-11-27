"""Paper order lifecycle, reservations, and atomic checkpoints."""
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import sqlite3

import pandas as pd

from ..backtest import Execution, Position, Rule, band, lot_floor

WORKING = frozenset({"pending", "partial"})
EPS = 1e-7


@dataclass
class Order:
    order_id: int
    parent_id: str
    strategy: str
    code: str
    side: int
    limit: float
    qty: float
    active: bool
    signal_at: pd.Timestamp
    created_at: pd.Timestamp
    expires_at: pd.Timestamp
    arrival_reference: float | None = None
    submitted_at: pd.Timestamp | None = None
    fill_at: pd.Timestamp | None = None
    cancelled_at: pd.Timestamp | None = None
    status: str = "created"
    filled: float = 0.
    gross: float = 0.
    commission: float = 0.
    reason: str = ""

    @property
    def remaining(self):
        return self.qty - self.filled

    def record(self):
        return {**asdict(self), "remaining": self.remaining,
                "average_price": self.gross / self.filled if self.filled else None}


class Book:
    """A single account and strictly forward order clock."""
    def __init__(self, execution: Execution):
        self.execution = execution
        self.cash = execution.initial_cash
        self.positions = {}
        self.orders = {}
        self.events = []
        self.fills = []
        self.actions = []
        self.rules: dict[str, Rule] = {}
        self.bands = {}
        self.day = None
        self.clock = None
        self.last_bar = None

    def begin(self, at, rules, references, actions=None):
        at = pd.Timestamp(at)
        if self.day is not None and at.normalize() <= self.day:
            raise ValueError("Session is not later than the previous session")
        if self.working():
            raise ValueError("Expire remaining orders before opening the next session")
        self.advance(at)
        self.day = at.normalize()
        self.rules = dict(rules)
        self.bands = {c: band(references.get(c, math.nan), r) for c, r in rules.items()}
        for code, (split, dividend) in (actions or {}).items():
            if not math.isfinite(split) or split <= 0 or not math.isfinite(dividend) or dividend < 0:
                raise ValueError("Invalid share or cash distribution")
            p = self.positions.get(code)
            if p and p.shares and (split != 1 or dividend):
                credit = p.shares * dividend
                self.actions.append({"at": at, "code": code, "old_shares": p.shares,
                                     "split": split, "dividend": dividend, "credit": credit})
                self.cash += credit
                p.shares *= split

    def advance(self, at):
        if self.clock is not None and at < self.clock:
            raise ValueError("Order clock cannot move backward")
        self.clock = at

    def working(self, code=None):
        return [o for o in self.orders.values()
                if o.status in WORKING and (code is None or o.code == code)]

    def fee(self, gross):
        if not gross:
            return 0.
        return max(self.execution.minimum_commission, self.execution.commission_bps / 10_000 * gross)

    def remaining_fee(self, order, worst_gross):
        return self.fee(order.gross + worst_gross) - order.commission

    @property
    def frozen_cash(self):
        return sum(o.remaining * o.limit + self.remaining_fee(o, o.remaining * o.limit)
                   for o in self.working() if o.side == 1)

    @property
    def free_cash(self):
        return self.cash - self.frozen_cash

    def frozen_shares(self, code):
        return sum(o.remaining for o in self.working(code) if o.side == -1)

    def free_sellable(self, code):
        position = self.positions.get(code, Position())
        return position.sellable(self.day, self.rules[code].t0) - self.frozen_shares(code)

    def event(self, order, status, at, reason=""):
        self.advance(at)
        order.status = status
        order.reason = reason
        self.events.append({"seq": len(self.events) + 1, "order_id": order.order_id,
                            "parent_id": order.parent_id, "code": order.code,
                            "at": at, "status": status, "reason": reason,
                            "filled": order.filled, "remaining": order.remaining,
                            "cash": self.cash, "frozen_cash": self.frozen_cash,
                            "frozen_shares": self.frozen_shares(order.code)})

    def new(self, parent_id, strategy, code, side, limit, qty, active, signal_at, at, expires,
            arrival_reference=None):
        at = pd.Timestamp(at)
        self.advance(at)
        o = Order(len(self.orders) + 1, parent_id, strategy, code, side, float(limit),
                  float(qty), active, pd.Timestamp(signal_at), at, pd.Timestamp(expires), arrival_reference)
        self.orders[o.order_id] = o
        self.event(o, "created", at)
        return o

    def submit(self, order, at):
        at = pd.Timestamp(at)
        if self.orders.get(order.order_id) is not order or order.status != "created":
            raise ValueError("Only a newly created order can be submitted")
        self.advance(at)
        order.submitted_at = at
        self.event(order, "submitted", at)
        code, qty = order.code, order.qty
        why = ""
        if self.day != at.normalize() or code not in self.rules or order.side not in (1, -1):
            why = "unknown_instrument_or_session"
        elif not order.signal_at <= order.created_at <= at < order.expires_at or order.expires_at.normalize() != self.day:
            why = "invalid_order_times"
        elif not math.isfinite(qty) or not math.isfinite(order.limit) or qty <= 0 or order.limit <= 0:
            why = "invalid_quantity_or_price"
        elif order.arrival_reference is not None and (
                not math.isfinite(order.arrival_reference) or order.arrival_reference <= 0):
            why = "invalid_arrival_reference"
        elif not self.bands[code][0] - EPS <= order.limit <= self.bands[code][1] + EPS:
            why = "outside_exchange_band"
        elif abs(order.limit / self.rules[code].tick - round(order.limit / self.rules[code].tick)) > EPS:
            why = "price_tick"
        else:
            shares = self.positions.get(code, Position()).shares
            odd_close = (order.side == -1 and not self.frozen_shares(code)
                         and abs(qty - shares) < EPS)
            gross = qty * order.limit
            if abs(lot_floor(qty, self.execution.lot) - qty) > EPS and not odd_close:
                why = "board_lot"
            elif order.side == -1 and qty > self.free_sellable(code) + EPS:
                why = "insufficient_sellable_or_t1"
            elif order.side == 1 and gross + self.fee(gross) > self.free_cash + EPS:
                why = "insufficient_cash"
        self.event(order, "rejected" if why else "pending", at, why)
        return order

    def finish(self, order, at, status="cancelled", reason="user_cancel"):
        at = pd.Timestamp(at)
        if self.orders.get(order.order_id) is not order or order.status not in WORKING:
            raise ValueError("Only a live order can be cancelled or expired")
        if status not in {"cancelled", "expired"}:
            raise ValueError("Invalid cancellation state")
        self.advance(at)
        if status == "cancelled":
            order.cancelled_at = at
        self.event(order, status, at, reason)

    def fill(self, order, candle, qty, price):
        if self.orders.get(order.order_id) is not order or order.status not in WORKING:
            raise ValueError("Order cannot receive fills")
        if (order.code != candle.code or order.submitted_at > candle.start
                or order.expires_at < candle.end or candle.end.normalize() != self.day):
            raise ValueError("Fill not within an eligible bar")
        lower, upper = self.bands[order.code]
        if (not math.isfinite(qty) or not math.isfinite(price) or qty <= 0
                or qty > order.remaining + EPS or order.side * (price - order.limit) > EPS
                or not max(candle.low, lower) - EPS <= price <= min(candle.high, upper) + EPS):
            raise ValueError("Invalid fill quantity or price")
        self.advance(candle.end)
        position = self.positions.setdefault(order.code, Position())
        if abs(lot_floor(qty, self.execution.lot) - qty) > EPS and not (
            order.side == -1 and abs(position.shares - qty) < EPS
        ):
            raise ValueError("Fill violates board lot")
        if order.side == -1 and qty > position.sellable(self.day, self.rules[order.code].t0) + EPS:
            raise ValueError("Fill violates sellable inventory")
        gross = price * qty
        fee = self.fee(order.gross + gross) - order.commission
        cash_after = self.cash - order.side * gross - fee
        if cash_after < -EPS or (order.side == -1 and cash_after < self.frozen_cash - EPS):
            return False
        self.cash = cash_after
        if order.side == 1:
            position.buy(qty, self.day)
        else:
            position.shares -= qty
        order.filled += qty
        order.gross += gross
        order.commission += fee
        order.fill_at = candle.end
        if self.free_cash < -EPS or position.shares < -EPS:
            raise RuntimeError("Negative cash reservation or holding")
        self.fills.append({"fill_id": len(self.fills) + 1, "order_id": order.order_id,
                           "parent_id": order.parent_id, "code": order.code, "side": order.side,
                           "bar_start": candle.start, "at": candle.end, "qty": qty, "price": price,
                           "commission": fee, "bar_open": candle.open, "cash_after": cash_after})
        status = "filled" if order.remaining <= EPS else "partial"
        self.event(order, status, candle.end)
        return True


class SQLiteCheckpoint:
    """Atomic JSON checkpoint in SQLite. One key per independent account."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, key, book):
        payload = dict(execution=asdict(book.execution), cash=book.cash,
                       positions={k: asdict(v) for k, v in book.positions.items()},
                       orders=[asdict(o) for o in book.orders.values()], events=book.events,
                       fills=book.fills, actions=book.actions, day=book.day, clock=book.clock,
                       last_bar=book.last_bar, bands=book.bands,
                       rules={k: asdict(v) for k, v in book.rules.items()})
        def dates(value):
            if isinstance(value, datetime):
                return value.isoformat()
            raise TypeError(type(value).__name__)
        with sqlite3.connect(self.path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            conn.execute("INSERT OR REPLACE INTO accounts VALUES (?, ?)", (key, json.dumps(payload, default=dates)))

    def load(self, key):
        with sqlite3.connect(self.path) as conn:
            row = conn.execute("SELECT payload FROM accounts WHERE id=?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        p = json.loads(row[0])
        book = Book(Execution(**p["execution"]))
        for name in ("day", "clock", "last_bar"):
            setattr(book, name, pd.Timestamp(p[name]) if p[name] is not None else None)
        for k, v in p["positions"].items():
            if v["bought_date"] is not None:
                v["bought_date"] = pd.Timestamp(v["bought_date"])
            book.positions[k] = Position(**v)
        for entry in p["orders"]:
            for field in ("signal_at", "created_at", "expires_at", "submitted_at", "fill_at", "cancelled_at"):
                if entry[field] is not None:
                    entry[field] = pd.Timestamp(entry[field])
            book.orders[entry["order_id"]] = Order(**entry)
        for field in ("events", "fills", "actions"):
            for row in p[field]:
                for date_field in ("at", "bar_start"):
                    if date_field in row:
                        row[date_field] = pd.Timestamp(row[date_field])
            setattr(book, field, p[field])
        book.cash = p["cash"]
        book.bands = {k: tuple(v) for k, v in p["bands"].items()}
        book.rules = {k: Rule(**v) for k, v in p["rules"].items()}
        return book
