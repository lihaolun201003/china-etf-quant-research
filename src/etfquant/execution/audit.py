"""Independent reconciliation of emitted OMS artifacts and market constraints."""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import math

from .matching import ASSUMPTIONS
from .oms import EPS

TRANSITIONS = {
    None: {"created"}, "created": {"submitted"}, "submitted": {"pending", "rejected"},
    "pending": {"partial", "filled", "cancelled", "expired"},
    "partial": {"partial", "filled", "cancelled", "expired"},
}


def verify(replay, tape, days, mode):
    book = replay.book
    last = None
    states = {}
    terminal = {}
    for index, event in enumerate(book.events, 1):
        order_id = event["order_id"]
        status = event["status"]
        assert event["seq"] == index
        assert last is None or last <= event["at"]
        assert status in TRANSITIONS.get(states.get(order_id), set())
        assert event["cash"] >= -EPS and 0 <= event["frozen_cash"] <= event["cash"] + EPS
        assert event["frozen_shares"] >= -EPS
        states[order_id] = status
        if status not in TRANSITIONS:
            terminal[order_id] = event["at"]
        last = event["at"]
    assert len(terminal) == len(book.orders) and not book.working()

    position = defaultdict(float)
    cash = book.execution.initial_cash
    fills_by_day = defaultdict(list)
    acc = defaultdict(lambda: [0., 0., 0.])
    limits = defaultdict(float)
    last_fill_stamp = None
    for index, fill in enumerate(book.fills, 1):
        assert fill["fill_id"] == index
        order = book.orders[fill["order_id"]]
        day = fill["at"].normalize()
        code = fill["code"]
        qty, price, fee = fill["qty"], fill["price"], fill["commission"]
        assert last_fill_stamp is None or last_fill_stamp <= fill["at"]
        last_fill_stamp = fill["at"]
        assert order.signal_at <= order.created_at <= order.submitted_at <= fill["bar_start"]
        assert fill["bar_start"] < fill["at"] <= order.expires_at and fill["at"] <= terminal[order.order_id]
        assert order.code == code and order.side == fill["side"] and qty > 0
        slot = fill["at"].hour * 60 + fill["at"].minute
        bar = tape.by_code[day][code].loc[slot]
        prev = days[day].references[code]
        rule = days[day].rules[code]
        rounded = [float(Decimal(str(prev * (1 + sign * rule.limit)))
                         .quantize(Decimal(".001"), rounding=ROUND_HALF_UP)) for sign in (-1, 1)]
        assert rounded[0] - EPS <= price <= rounded[1] + EPS
        assert bar.low - EPS <= price <= bar.high + EPS
        assert order.side * (price - order.limit) <= EPS
        assert math.isclose(fill["bar_open"], bar.open, abs_tol=EPS)
        limits[(fill["at"], code)] += qty
        assert limits[(fill["at"], code)] <= bar.volume * book.execution.participation * ASSUMPTIONS[mode].liquidity_scale + EPS
        acc[order.order_id][0] += qty
        acc[order.order_id][1] += qty * price
        acc[order.order_id][2] += fee
        fills_by_day[day].append(fill)

    for key, order in book.orders.items():
        qty, gross, paid = acc[key]
        expected_fee = max(book.execution.minimum_commission,
                           gross * book.execution.commission_bps / 10_000) if qty else 0.
        assert qty <= order.qty + EPS and abs(order.filled - qty) < EPS
        assert abs(order.gross - gross) < EPS and abs(order.commission - expected_fee) < EPS
        assert abs(paid - expected_fee) < EPS and order.status == states[key]
        assert (order.status == "filled") == (qty >= order.qty - EPS)

    shares_by_day = {day: table.set_index("code").shares.to_dict()
                     for day, table in replay.holdings.groupby("date")}
    max_nav_residual = 0.
    for day, info in days.items():
        for code, (split, dividend) in info.corporate.items():
            cash += position[code] * dividend
            position[code] *= split
        bought = defaultdict(float)
        for fill in fills_by_day[day]:
            code, qty, side = fill["code"], fill["qty"], fill["side"]
            if side == 1:
                bought[code] += qty
                assert abs(qty % book.execution.lot) < EPS
            else:
                ceiling = position[code] - (0 if info.rules[code].t0 else bought[code])
                assert qty <= ceiling + EPS
                if abs(qty % book.execution.lot) > EPS:
                    assert abs(position[code] - qty) < EPS
            position[code] += side * qty
            cash -= side * qty * fill["price"] + fill["commission"]
            assert cash >= -EPS and position[code] >= -EPS
            assert abs(cash - fill["cash_after"]) < EPS
        assert abs(cash - replay.daily.at[day, "cash"]) < EPS
        nav = cash + sum(shares * info.final_marks[code] for code, shares in position.items() if shares)
        max_nav_residual = max(max_nav_residual, abs(nav - replay.daily.at[day, "nav"]))
        assert max_nav_residual < 1e-6
        for code, qty in shares_by_day.get(day, {}).items():
            assert abs(qty - position[code]) < EPS
    return {"orders_checked": len(book.orders), "fills_checked": len(book.fills),
            "events_checked": len(book.events), "max_nav_error_cny": max_nav_residual}
