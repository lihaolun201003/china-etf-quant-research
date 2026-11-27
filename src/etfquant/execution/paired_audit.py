"""Reconcile each tested single-parent execution independently of Episode metrics."""
from collections import defaultdict

from .audit import TRANSITIONS
from .matching import ASSUMPTIONS
from .oms import EPS


def verify_task(ep):
    t, book = ep.task, ep.book
    state, closed_at = {}, {}
    observed_events = 0
    fill_events = []
    clock = t.submitted_at
    for e in book.events:
        key, status = e["order_id"], e["status"]
        assert e["seq"] == observed_events + 1 and clock <= e["at"] <= t.deadline
        assert status in TRANSITIONS.get(state.get(key), set())
        assert 0 <= e["frozen_cash"] <= e["cash"] + EPS and e["frozen_shares"] >= -EPS
        assert e["filled"] + e["remaining"] == book.orders[key].qty
        if status not in TRANSITIONS:
            closed_at[key] = e["at"]
        if status in {"partial", "filled"}:
            fill_events.append((key, e["at"], e["filled"]))
        state[key] = status
        observed_events += 1
        clock = e["at"]
    assert len(closed_at) == len(book.orders) and not book.working()
    assert t.reference_at <= t.submitted_at < t.deadline and book.clock == t.deadline

    refs = {b.end: b for b in ep.bars if b is not None}
    audited_volume = defaultdict(float)
    by_order = defaultdict(lambda: [0., 0., 0.])
    shares = t.qty if t.side == -1 else 0.
    cash = ep.execution.initial_cash - shares * t.reference
    gross_diff, execution_diff = 0., 0.
    retired_keys = set()
    lower, upper = book.bands[t.code]
    last_fill = t.submitted_at
    for i, f in enumerate(book.fills, 1):
        o = book.orders[f["order_id"]]
        b = refs[f["at"]]
        assert f["at"] >= last_fill and f["fill_id"] == i
        assert (o.order_id, f["at"]) not in retired_keys
        retired_keys.add((o.order_id, f["at"]))
        last_fill = f["at"]
        assert o.signal_at == t.reference_at <= t.submitted_at <= o.created_at <= o.submitted_at <= b.start
        assert b.start == f["bar_start"] < f["at"] <= min(o.expires_at, t.deadline, closed_at[o.order_id])
        assert f["code"] == o.code == t.code and f["side"] == o.side == t.side
        p, q = f["price"], f["qty"]
        assert lower - EPS <= p <= upper + EPS and b.low - EPS <= p <= b.high + EPS
        assert t.side * (p - o.limit) <= EPS and abs(q % ep.execution.lot) < EPS and q > 0
        assert f["bar_open"] == b.open and b.volume > 0
        assert (t.side == 1 and b.open < upper - EPS) or (t.side == -1 and b.open > lower + EPS)
        audited_volume[b.end] += q
        assert audited_volume[b.end] <= b.volume * ASSUMPTIONS[ep.mode].liquidity_scale * ep.execution.participation + EPS
        acc = by_order[o.order_id]
        acc[0] += q
        acc[1] += p * q
        acc[2] += f["commission"]
        assert acc[0] <= o.qty + EPS
        assert fill_events[i - 1] == (o.order_id, f["at"], acc[0])

        if t.side == -1:
            # Quantity was seeded as a carried position; no intra-day purchases fund sales.
            assert q <= shares + EPS
        shares += t.side * q
        cash -= t.side * p * q + f["commission"]
        assert shares >= -EPS and cash >= -EPS and abs(cash - f["cash_after"]) < EPS
        gross_diff += t.side * q * (p - t.reference)
        execution_diff += t.side * q * (p - b.open)

    assert len(fill_events) == len(book.fills)
    for order in book.orders.values():
        assert t.submitted_at <= order.submitted_at <= order.expires_at <= t.deadline
        assert order.status == state[order.order_id]
        qty, gross, commission = by_order[order.order_id]
        expected = max(ep.execution.minimum_commission, gross * ep.execution.commission_bps / 10_000) if qty else 0.
        assert abs(order.gross - gross) < EPS and abs(order.commission - expected) < EPS
        assert abs(commission - expected) < EPS and abs(qty - order.filled) < EPS
    asset = book.positions.get(t.code)
    assert abs((asset.shares if asset else 0.) - shares) < EPS
    quantity = sum(a[0] for a in by_order.values())
    assert abs(quantity - ep.filled) < EPS and quantity <= t.qty + EPS
    assert abs(ep.filled_shortfall - gross_diff) < EPS
    assert abs(ep.modeled_cost - execution_diff - sum(a[2] for a in by_order.values())) < EPS
    final_cash_error = abs(book.cash - cash)
    assert final_cash_error < EPS
    return {"orders": len(book.orders), "fills": len(book.fills),
            "events": observed_events, "max_cash_error": final_cash_error}
