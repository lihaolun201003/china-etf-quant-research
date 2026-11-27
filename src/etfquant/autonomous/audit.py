"""Independent Phase 2-style order and continuous portfolio reconciliation."""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import math

import numpy as np

from ..execution.audit import TRANSITIONS
from ..execution.matching import ASSUMPTIONS
from ..execution.oms import EPS


def audit(arena, mode):
    m, book = arena.market, arena.book
    prev, states, states_end, fill_events = None, {}, {}, []
    for seq, event in enumerate(book.events, 1):
        k, status, at = event["order_id"], event["status"], event["at"]
        assert event["seq"] == seq and (prev is None or prev <= at)
        assert status in TRANSITIONS.get(states.get(k), set())
        assert -EPS <= event["frozen_cash"] <= event["cash"] + EPS and event["frozen_shares"] >= -EPS
        states[k] = status
        if status not in TRANSITIONS:
            states_end[k] = at
        if status in {"filled","partial"}:
            fill_events.append((k, at, event["filled"]))
        prev = at
    assert len(states_end) == len(book.orders) and not book.working()

    by_day, totals, used = defaultdict(list), defaultdict(lambda: [0.,0.,0.]), defaultdict(float)
    seen = set()
    idx = {t: i for i,t in enumerate(m.ends)}
    for sequence, f in enumerate(book.fills, 1):
        key, at = f["order_id"], f["at"]
        o = book.orders[key]
        i = idx[at]
        assert sequence == f["fill_id"] and (key, at) not in seen
        seen.add((key, at))
        assert arena.start <= i < arena.stop
        assert o.signal_at < at and o.signal_at <= o.created_at <= o.submitted_at <= f["bar_start"]
        assert at <= min(o.expires_at, states_end[key])
        assert o.code == f["code"] and o.side == f["side"]
        b = next(b for b in m.bars[i] if b.code == o.code)
        assert b.start == f["bar_start"] and b.volume > 0
        price, qty = f["price"], f["qty"]
        assert b.low - EPS <= price <= b.high + EPS and o.side*(price-o.limit) <= EPS
        ref, rule = m.days[i//48].refs[o.code], m.days[i//48].rules[o.code]
        if math.isfinite(ref) and ref > 0:
            lo, hi = [float(Decimal(str(ref * (1+s*rule.limit))).quantize(
                       Decimal(".001"), rounding=ROUND_HALF_UP)) for s in (-1,1)]
            assert lo - EPS <= price <= hi + EPS
            assert (o.side==1 and b.open < hi-EPS) or (o.side==-1 and b.open > lo+EPS)
        used[at, o.code] += qty
        assert used[at, o.code] <= b.volume * book.execution.participation * ASSUMPTIONS[mode].liquidity_scale + EPS
        total = totals[key]
        total[0] += qty
        total[1] += qty*price
        total[2] += f["commission"]
        assert fill_events[sequence-1] == (key, at, total[0])
        by_day[i//48].append(f)
    assert len(fill_events) == len(book.fills)
    for key, o in book.orders.items():
        qty, gross, fee = totals[key]
        expected = max(book.execution.minimum_commission, gross*book.execution.commission_bps/10_000) if qty else 0.
        assert abs(qty-o.filled) < EPS and qty <= o.qty+EPS
        assert abs(gross-o.gross) < EPS and abs(fee-expected) < EPS and abs(fee-o.commission) < EPS
        assert o.status == states[key]

    assert len(arena.daily) == (arena.stop-arena.start)//48
    cash = book.execution.initial_cash
    shares = np.zeros(len(m.codes))
    largest = 0.
    for d, day in enumerate(arena.daily, arena.start//48):
        market_day = m.days[d]
        assert day["date"] == market_day.date
        for code, (split, dividend) in market_day.actions.items():
            j = m.lookup[code]
            cash += shares[j]*dividend
            shares[j] *= split
        bought = np.zeros_like(shares)
        for f in by_day[d]:
            c, q, s = f["code"], f["qty"], f["side"]
            j = m.lookup[c]
            if s == 1:
                bought[j] += q
                assert q % book.execution.lot <= EPS
            else:
                sellable = shares[j] if market_day.rules[c].t0 else shares[j] - bought[j]
                assert q <= sellable+EPS
                if q % book.execution.lot > EPS:
                    assert abs(q-shares[j]) < EPS
            shares[j] += s*q
            cash -= s*q*f["price"]+f["commission"]
            assert cash >= -EPS and shares[j] >= -EPS and abs(cash-f["cash_after"]) < 1e-6
        value = float(shares @ m.marks[(d+1)*48-1])
        largest = max(largest, abs(cash+value-day["nav"]))
        assert abs(day["cash"]-cash) < 1e-6 and abs(day["holdings"]-value) < 1e-6
        assert largest < 1e-6
    assert np.allclose(shares, arena.holdings, rtol=0, atol=EPS)
    return dict(sessions=len(arena.daily), fills=len(book.fills), orders=len(book.orders),
                events=len(book.events), maximum_nav_residual=largest)
