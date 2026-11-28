"""Independent reconciliation of Phase 4 exports against immutable source candles."""
from collections import Counter, defaultdict
import math

import pandas as pd


TOL = 1e-6
LIVE = {"pending", "partial"}
# Independently encode the experiment's liquidity and price eligibility assumptions.
RULES = {"base": (.65, 1, 0., True),
         "optimistic": (1., 0, .5, True),
         "conservative": (.30, 2, 0., False)}


def rounded(price, tick):
    return math.floor(price / tick + .50000001) * tick


def possible(order, bar, lower, upper, tick, mode, participation, remaining, adverse_ticks=0):
    scale, through, touch, improve = RULES[mode]
    lo, hi = max(lower, bar.low), min(upper, bar.high)
    if (not bar.volume or order.side * (bar.open - (upper if order.side == 1 else lower)) >= -1e-7
            or not lo - TOL <= bar.open <= hi + TOL or order.submitted_at > bar.start
            or order.expires_at < bar.end):
        return 0., 0.
    if order.active:
        price = bar.open
        queue = 1.
    else:
        penetration = order.limit - bar.low if order.side == 1 else bar.high - order.limit
        if penetration < -1e-7 or penetration + 1e-7 < (through + adverse_ticks) * tick:
            return 0., 0.
        queue = touch if penetration <= 1e-7 else 1.
        price = order.limit
        if order.side * (bar.open - order.limit) < -1e-7:
            if improve:
                price = bar.open
            elif not lo <= order.limit <= hi:
                price = hi if order.side == 1 else lo
    if not lo - TOL <= price <= hi + TOL or order.side * (price - order.limit) > TOL:
        return 0., 0.
    if adverse_ticks:
        shifted = rounded(price + order.side * adverse_ticks * tick, tick)
        price = min(order.limit, hi, shifted) if order.side == 1 else max(order.limit, lo, shifted)
    return price, min(remaining, bar.volume * participation * scale * queue)


def paired_totals(pair_legs, qty):
    count, net, gross = 0, 0., 0.
    for sides in pair_legs.values():
        matched = min(sum(x[0] for x in sides[1]), sum(x[0] for x in sides[-1]))
        count += int(matched // qty)
        for side, legs in sides.items():
            remaining = matched
            for shares, price, fee in legs:
                used = min(remaining, shares)
                gross -= side * used * price
                net -= (side * price + fee / shares) * used
                remaining -= used
                if not remaining:
                    break
    return count, net, gross


def audit(sleeve, sessions, *, opening=None, strategy=None):
    book = sleeve.book
    case = sleeve.case
    errors = Counter()

    def check(condition, label):
        if not condition:
            errors[label] += 1

    def same(left, right, label):
        check(abs(left - right) <= TOL, label)

    def fee(gross):
        return max(case.minimum, case.bps * gross / 10000) if gross else 0.

    cash, shares, today = sleeve.capital, 0., 0.
    principal = sleeve.capital
    trades = iter(book.fills)
    events = iter(book.events)
    event = next(events, None)
    states, executed, notionals, fees = {}, Counter(), Counter(), Counter()
    live = set()
    pair_legs = defaultdict(lambda: {1: [], -1: []})
    seen = set()
    seed_cash = seed_gross = seed_shares = 0.
    last_seed_fill = None
    anchor, moved_at, generation = None, None, 0
    initial_qty = grid_qty = getattr(sleeve, "initial_grid_qty", case.qty)
    quota = dict.fromkeys((1, -1), grid_qty)
    max_cash_error = max_nav_error = 0.
    cash_floor = cash
    dividends, entitled, adjustment_count, epoch = 0., {}, 0, 0
    shifts = iter(getattr(sleeve, "adjustments", ()))
    splits = iter(book.actions)
    adverse = sleeve.matcher.adverse_ticks
    for session, snapshot in zip(sessions, sleeve.rows, strict=True):
        today = 0.
        tick = session.rule.tick
        price_round = rounded if strategy is None else strategy.round_price
        seed_budget = sleeve.capital * case.weight
        if opening is not None:
            contribution, new_qty, seed_budget = opening(session, cash, shares, grid_qty)
            check(contribution >= 0 and not live, "invalid_opening_cash_flow")
            cash += contribution
            principal += contribution
            same(snapshot["external_flow"], contribution, "daily_external_flow")
            same(snapshot["grid_qty"], new_qty, "daily_grid_quantity")
            if new_qty != grid_qty:
                grid_qty = new_qty
                quota = dict.fromkeys((1, -1), grid_qty)
        if strategy is not None:
            quota = strategy.begin(session, quota, grid_qty)
        if session.ex_action:
            action = session.ex_action
            if anchor is None and seed_shares and (opening is None or initial_qty):
                anchor = rounded(seed_gross / seed_shares, tick)
            old_anchor = anchor
            prior_shares = shares
            shares *= action.split
            if anchor is not None:
                anchor = rounded((anchor - action.cash) / action.split, tick)
                moved_at = session.open_at
                if action.split != 1:
                    generation += 1
                    quota = dict.fromkeys((1, -1), grid_qty)
            epoch += 1
            item = next(shifts, {})
            check(item.get("type") == "ex" and item.get("date") == session.date, "distribution_ex_date")
            same(item.get("old_anchor") or 0., old_anchor or 0., "distribution_old_anchor")
            same(item.get("new_anchor") or 0., anchor or 0., "distribution_new_anchor")
            same(item.get("shares", float("inf")), prior_shares, "distribution_ex_shares")
            same(item.get("split", float("inf")), action.split, "distribution_split_ratio")
            if action.split != 1 and prior_shares:
                recorded = next(splits, {})
                check(recorded.get("at") == session.open_at, "split_oms_date")
                same(recorded.get("old_shares", float("inf")), prior_shares, "split_oms_shares")
                same(recorded.get("split", float("inf")), action.split, "split_oms_ratio")
                same(recorded.get("credit", float("inf")), 0., "split_oms_cash")
            adjustment_count += 1
        if session.pay_action:
            action = session.pay_action
            credit = entitled.pop(action.ex, 0.) * action.cash
            cash += credit
            dividends += credit
            item = next(shifts, {})
            check(item.get("type") == "payment" and item.get("date") == session.date,
                  "distribution_payment_date")
            same(item.get("credit", float("inf")), credit, "distribution_payment")
            adjustment_count += 1
        lower = price_round(session.reference * (1 - session.rule.limit), tick)
        upper = price_round(session.reference * (1 + session.rule.limit), tick)
        candles = {bar.end: bar for bar in session.bars}
        starts = {bar.start: bar.end for bar in session.bars}
        expected_seed_mark = {session.asof: session.reference}
        for bar in session.bars:
            if bar.volume:
                expected_seed_mark[bar.end] = bar.close
        while event and event["at"] <= session.close_at:
            oid, status, at = event["order_id"], event["status"], event["at"]
            o = book.orders[oid]
            preceding = states.get(oid)
            if status == "created":
                check(preceding is None, "duplicate_creation")
                check(at == o.created_at and o.signal_at <= at and at in starts, "future_or_off_clock_order")
                check(o.expires_at.normalize() == session.date and at < o.expires_at, "invalid_day_order")
                if strategy is not None:
                    strategy.check_order(check, same, session, o, cash, shares, shares - today,
                                         anchor, moved_at, generation, quota, seed_cash, seed_shares,
                                         seed_gross, last_seed_fill, expected_seed_mark, lower, upper)
                if o.active and (strategy is None or o.parent_id == "seed"):
                    mark = expected_seed_mark.get(o.signal_at)
                    check(o.parent_id == "seed" and o.side == 1 and o.signal_at <= at
                          and mark is not None and o.expires_at == starts.get(at),
                          "invalid_seed_signal")
                    if mark:
                        same(o.limit, min(upper, price_round(mark * (1 + sleeve.collar / 10000), tick)),
                             "seed_price")
                    check(seed_budget is not None and seed_cash + o.qty * o.limit + fee(o.qty * o.limit)
                          <= seed_budget + TOL, "seed_budget")
                elif not o.active:
                    if anchor is None and seed_shares:
                        anchor = rounded(seed_gross / seed_shares, tick)
                        moved_at = o.signal_at
                        check(last_seed_fill <= moved_at <= at, "seed_anchor_timing")
                    signal_at = moved_at
                    if moved_at is not None and strategy is not None and case.kind != "S0":
                        signal_at = max(moved_at, session.asof)
                    check(anchor is not None and str(o.parent_id) == f"grid-{generation}-{o.side}"
                          and signal_at == o.signal_at and grid_qty > 0, "grid_signal")
                    if anchor is not None:
                        spacing = case.spacing if strategy is None else strategy.width(anchor, moved_at, o.side)
                        check(spacing is not None, "grid_width_warmup")
                        if spacing is not None:
                            same(o.limit, rounded(anchor - o.side * spacing, tick), "grid_spacing")
                    same(o.qty, quota[o.side], "grid_order_remaining")
            elif status == "submitted":
                check(preceding == "created" and at == o.submitted_at, "invalid_submission")
            elif status in {"pending", "rejected"}:
                check(preceding == "submitted", "invalid_acceptance")
                if status == "pending":
                    check(lower - TOL <= o.limit <= upper + TOL and o.limit > 0
                          and o.qty > 0 and o.qty % 100 == 0, "invalid_limit_or_lot")
                    check(o.side in {-1, 1}, "invalid_side")
            elif status in {"partial", "filled"}:
                check(preceding in LIVE, "fill_without_live_order")
                f = next(trades, None)
                if f is None:
                    raise ValueError("Execution event without a fill record")
                qty, price = f["qty"], f["price"]
                key = (at, oid)
                check(key not in seen and (f["code"], f["order_id"], f["at"], f["side"])
                      == (sleeve.code, oid, at, o.side), "duplicate_or_unlinked_fill")
                seen.add(key)
                bar = candles.get(at)
                check(bar is not None and o.signal_at <= o.submitted_at <= f["bar_start"]
                      and o.expires_at >= at, "future_or_off_clock_fill")
                if bar:
                    check(f["bar_start"] == bar.start and f["bar_open"] == bar.open, "wrong_market_bar")
                    expected_price, capacity = possible(o, bar, lower, upper, tick, case.mode,
                                                        book.execution.participation, o.qty - executed[oid], adverse)
                    same(price, expected_price, "unsupported_fill_price")
                    same(qty, math.floor((capacity + 1e-9) / 100) * 100, "unsupported_fill_quantity")
                    for other_id in live - {oid}:
                        other = book.orders[other_id]
                        if other.side != o.side:
                            _, other_capacity = possible(other, bar, lower, upper, tick, case.mode,
                                                         book.execution.participation,
                                                         other.qty - executed[other_id], adverse)
                            check(other_capacity < 100, "ambiguous_two_sided_fill")
                check(qty > 0 and qty % 100 == 0 and executed[oid] + qty <= o.qty + TOL, "overfill_or_bad_lot")
                old_fee = fees[oid]
                executed[oid] += qty
                notionals[oid] += qty * price
                fees[oid] = fee(notionals[oid])
                charged = fees[oid] - old_fee
                same(f["commission"], charged, "incorrect_commission")
                check(status == ("filled" if executed[oid] == o.qty else "partial"), "incorrect_completion")
                if o.side == -1:
                    check(qty <= shares - today + TOL, "t1_or_short_sale")
                else:
                    today += qty
                shares += o.side * qty
                cash -= o.side * qty * price + charged
                cash_floor = min(cash_floor, cash)
                same(f["cash_after"], cash, "incorrect_fill_cash")
                if o.active and (strategy is None or o.parent_id == "seed"):
                    last_seed_fill = at
                    seed_shares += qty
                    seed_gross += qty * price
                    seed_cash += qty * price + charged
                elif not o.active:
                    edge = tuple(sorted((rounded(anchor, tick), rounded(o.limit, tick))))
                    # Integer tick keys avoid grouping artifacts from floating-point arithmetic.
                    edge = tuple(round(x / tick) for x in edge)
                    pair_legs[(epoch, *edge)][o.side].append((qty, price, charged))
                    quota[o.side] -= qty
                    if quota[o.side] == 0:
                        anchor, moved_at = o.limit, at
                        generation += 1
                        quota = dict.fromkeys((1, -1), grid_qty)
                        if strategy is not None:
                            quota = strategy.complete(at, grid_qty)
            elif status in {"expired", "cancelled"}:
                check(preceding in LIVE, "cancel_without_live_order")
                if status == "expired":
                    check(at == o.expires_at, "wrong_expiry")
                else:
                    check(at == o.cancelled_at == moved_at and event["reason"] == "grid_anchor_moved",
                          "incorrect_sibling_cancellation")
            else:
                check(False, "unknown_order_status")

            states[oid] = status
            if status in LIVE:
                live.add(oid)
            else:
                live.discard(oid)
            frozen_cash = frozen_shares = 0.
            for i in live:
                pending = book.orders[i]
                remaining = pending.qty - executed[i]
                if pending.side == 1:
                    reserve = remaining * pending.limit
                    frozen_cash += reserve + fee(notionals[i] + reserve) - fees[i]
                else:
                    frozen_shares += remaining
            check(cash >= -TOL and cash - frozen_cash >= -TOL, "cash_overdraft")
            check(shares >= -TOL and shares - today - frozen_shares >= -TOL, "share_overdraft")
            same(event["cash"], cash, "cash_ledger_mismatch")
            same(event["frozen_cash"], frozen_cash, "cash_freeze_mismatch")
            same(event["frozen_shares"], frozen_shares, "share_freeze_mismatch")
            same(event["filled"], executed[oid], "event_fill_total")
            same(event["remaining"], o.qty - executed[oid], "event_remaining_total")
            event = next(events, None)
        check(not live, "live_overnight_order")
        check(snapshot["date"] == session.date, "daily_session")
        mark = next((bar.close for bar in reversed(session.bars) if bar.volume), session.reference)
        marked = shares * mark
        same(snapshot["shares"], shares, "daily_share_mismatch")
        same(snapshot["sellable"], shares - today, "daily_sellable_mismatch")
        same(snapshot["mark"], mark, "daily_mark_mismatch")
        same(snapshot["market_value"], marked, "daily_market_value_mismatch")
        same(snapshot["cash"], cash, "daily_cash_mismatch")
        same(snapshot["realized"] + snapshot["unrealized"] + dividends,
             cash + marked - principal, "pnl_identity")
        same(snapshot.get("dividend_income", 0.), dividends, "dividend_accumulation")
        if session.record_action:
            entitled[session.record_action.ex] = shares
            item = next(shifts, {})
            check(item.get("type") == "record" and item.get("date") == session.date, "record_date")
            same(item.get("shares", float("inf")), shares, "record_shares")
            adjustment_count += 1
        if strategy is not None:
            strategy.snapshot(check, same, session, snapshot, anchor, generation)
        max_cash_error = max(max_cash_error, abs(snapshot["cash"] - cash))
        max_nav_error = max(max_nav_error, abs(snapshot["market_value"] + snapshot["cash"] - marked - cash))
    check(event is None and next(trades, None) is None, "unconsumed_order_events_or_fills")
    check(next(shifts, None) is None, "unexpected_distribution_event")
    check(next(splits, None) is None, "unexpected_oms_distribution")
    check(set(states) == set(book.orders), "order_export_mismatch")
    for oid, order in book.orders.items():
        check(states.get(oid) == order.status, "order_final_status")
        same(order.filled, executed[oid], "order_filled_quantity")
        same(order.gross, notionals[oid], "order_gross")
        same(order.commission, fees[oid], "order_fee")
    count, net, gross = paired_totals(pair_legs, initial_qty or 100)
    check(count == sleeve.pair_count(), "pair_count")
    same(net, sleeve.pairs.profit, "pair_net_profit")
    same(gross, sleeve.pairs.gross_profit, "pair_gross_profit")
    same(cash_floor, sleeve.cash_floor, "cash_minimum")
    if case.weight and strategy is None:
        check(sleeve.seed_at is not None and seed_shares > 0, "missing_initial_allocation")
    result = dict(sleeve=sleeve.code, passed=not errors, errors=sum(errors.values()),
                  details="; ".join(f"{name}={n}" for name, n in sorted(errors.items())),
                  orders=len(book.orders), fills=len(book.fills), sessions=len(sessions),
                  audited_cash=cash, audited_shares=shares, audited_final_asset=cash + marked,
                  audited_fee=sum(fees.values()), audited_grid_pairs=count, audited_grid_profit=net)
    if hasattr(sleeve, "adjustments"):
        result.update(audited_dividends=dividends, distribution_events=adjustment_count)
    return dict(result, max_cash_error=max_cash_error, max_nav_error=max_nav_error)
