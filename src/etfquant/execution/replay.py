"""Apply frozen Phase 1 monthly signals to independent minute paper accounts."""
from dataclasses import dataclass, field
import math

import pandas as pd

from ..backtest import Position, Result, lot_floor
from .algorithms import quote, released
from .data import SLOTS
from .matching import Matcher
from .oms import Book, EPS, WORKING


@dataclass(frozen=True)
class Target:
    day: pd.Timestamp
    asof: pd.Timestamp
    weights: dict[str, float]


def targets_for(daily, dates, pool, model):
    """Reuse Phase 1's monthly trigger, including initialization at the first session."""
    previous = None
    schedule = {}
    for day in dates:
        month = day.to_period("M")
        if month == previous:
            continue
        previous = month
        idx = daily.market.sessions.get_loc(day)
        if not idx:
            continue
        asof = daily.market.sessions[idx - 1]
        weights = daily.preview(model, pool, asof, day)
        schedule[day] = Target(day, asof + pd.Timedelta(hours=15), weights.to_dict())
        if model == "00" and weights.sum() > 0:
            break
    return schedule


@dataclass
class Parent:
    parent_id: str
    code: str
    side: int
    requested: float
    reference: float
    signal_at: pd.Timestamp
    started_at: pd.Timestamp
    filled: float = 0.
    observed_volume: float = 0.
    last: float = 0.
    marks: list[float] = field(default_factory=list)
    working: int | None = None
    cancel_slot: int = 0
    volume: float = 0.
    vwap_numerator: float = 0.
    amount_complete: bool = True
    curve: object = None


@dataclass(frozen=True)
class MarketDay:
    day: pd.Timestamp
    rules: dict
    references: dict
    corporate: dict
    final_marks: dict

    @property
    def open(self):
        return self.day + pd.Timedelta(hours=9, minutes=30)


def get_market_days(daily, tape, dates, pool):
    groups = {"A": {"A"}, "B": {"B"}, "C": {"A", "C"}, "D": {"D"}, "E": {"A", "B", "C", "D"}}
    required = set(daily.info.index[daily.info.risk_group.isin(groups[pool])])
    if daily.universe.defensive in daily.info.index:
        required.add(daily.universe.defensive)
    result = {}
    for day in dates:
        actual = tape.by_code.get(day, {})
        missing = required - set(actual)
        if missing:
            raise ValueError(f"No minute bars for {sorted(missing)} on {day.date()}")
        idx = daily.market.sessions.get_loc(day)
        ref = daily.last_mark.iloc[idx - 1] if idx else daily.last_mark.iloc[idx] * math.nan
        data = daily.market.fields
        splits = data["split"].loc[day].fillna(1.)
        payout = data["dividend"].loc[day].fillna(0.)
        references = ((ref - payout) / splits).to_dict()
        actions = {code: (float(splits[code]), float(payout[code])) for code in references
                   if splits[code] != 1 or payout[code]}
        last = {code: float(rows.close.iloc[-1]) for code, rows in actual.items()}
        result[day] = MarketDay(day, {c: daily.rule(c, day) for c in references}, references, actions, last)
    return result


def parents_for(book, day, target, strategy):
    intended = target.weights
    marks = day.references
    positions = {code: p.shares for code, p in book.positions.items()}
    value = book.cash + sum(shares * marks[code] for code, shares in positions.items() if shares)
    result = []
    for code in sorted(set(intended) | set(positions)):
        w = intended.get(code, 0.)
        held = positions.get(code, 0.)
        if not held and not w:
            continue
        ref = marks[code]
        if not math.isfinite(ref) or ref <= 0:
            raise ValueError(f"Cannot price target at as-of, {code} {day.day.date()}")
        target_qty = lot_floor(value * w / ref, book.execution.lot)
        delta = target_qty - held
        if abs(delta) <= EPS:
            continue
        side = 1 if delta > 0 else -1
        qty = abs(delta) if target_qty == 0 else lot_floor(abs(delta), book.execution.lot)
        if qty:
            result.append(Parent(f"{strategy}_{day.day:%Y%m%d}_{code}", code, side, qty,
                                 ref, target.asof, day.open, last=ref))
    return sorted(result, key=lambda parent: (parent.side, parent.code))


def clock_end(day, slot):
    return day + pd.Timedelta(minutes=SLOTS[slot])


def submit_child(book, parent, algo, settings, slot, start):
    if parent.working is not None:
        old = book.orders[parent.working]
        if old.status in WORKING and slot < parent.cancel_slot:
            return
        if old.status in WORKING:
            book.finish(old, start, "cancelled", "cancel_replace")
        parent.working = None
    quantity = released(algo, parent.requested, parent.filled, slot, parent.observed_volume,
                        settings, book.execution.lot, parent.curve)
    if quantity <= EPS:
        return
    lower, upper = book.bands[parent.code]
    price, active, ttl = quote(algo, parent.side, parent.reference, parent.last,
                               parent.marks, quantity, parent.requested, slot, settings, lower, upper)
    if parent.side == 1:
        available = book.free_cash
        rate = book.execution.commission_bps / 10_000
        max_qty = min((available - book.execution.minimum_commission) / price,
                      available / (price * (1 + rate)))
        affordable = lot_floor(max_qty, book.execution.lot)
        # A board lot that cannot be funded is explicitly rejected by the OMS.
        if affordable > 0:
            quantity = min(quantity, affordable)
    order = book.new(parent.parent_id, parent.parent_id.split("_", 1)[0], parent.code, parent.side,
                     price, quantity, active, parent.signal_at, start,
                     clock_end(book.day, slot if active else settings.window - 1),
                     arrival_reference=parent.last)
    book.submit(order, start)
    if order.status in WORKING:
        parent.working = order.order_id
        parent.cancel_slot = slot + ttl


def run_window(tape, day, book, parents, algo, settings, mode, trace=None):
    """Each placement happens before reading the corresponding completed candle batch."""
    matcher = Matcher(book, mode)
    for p in parents:
        if algo == "03":
            p.curve = tape.curve(day.day, p.code, settings.vwap_days)
    parent_map = {p.code: p for p in parents}
    batches = dict(tape.days[day.day])
    last_window = clock_end(day.day, settings.window - 1)
    for slot in range(settings.window):
        end = clock_end(day.day, slot)
        start = end - pd.Timedelta(minutes=5)
        for p in parents:
            if p.filled < p.requested - EPS:
                submit_child(book, p, algo, settings, slot, start)
        before = len(book.fills)
        candles = batches.get(end, ())
        if candles:
            matcher.on_bars(candles)
        else:
            # No candle permits no fill; deadlines still pass.
            book.advance(end)
            for order in book.working():
                if order.expires_at <= end:
                    book.finish(order, end, "expired", "deadline_no_bar")
        for fill in book.fills[before:]:
            parent_map[fill["code"]].filled += fill["qty"]
        for bar in candles:
            if bar.code not in parent_map:
                continue
            p = parent_map[bar.code]
            p.last = bar.close
            p.marks.append(bar.close)
            p.observed_volume += bar.volume
            p.volume += bar.volume
            if bar.volume:
                p.amount_complete &= bar.amount is not None
                # Accumulate a consistent estimated VWAP whenever any amount is unavailable.
                p.vwap_numerator += (bar.high + bar.low + bar.close) / 3 * bar.volume
        if trace is not None:
            trace(end, book, candles)
    by_parent = {}
    for fill in book.fills:
        by_parent.setdefault(fill["parent_id"], []).append(fill)
    records = []
    for p in parents:
        fs = by_parent.get(p.parent_id, [])
        vwap = p.vwap_numerator / p.volume if p.volume else math.nan
        if p.amount_complete and p.volume:
            vwap = sum(b.amount or 0 for stamp, group in batches.items() if stamp <= last_window
                       for b in group if b.code == p.code) / p.volume
        cost = sum(f["commission"] + p.side * f["qty"] * (f["price"] - f["bar_open"]) for f in fs)
        slip = sum(p.side * f["qty"] * (f["price"] - p.reference) for f in fs)
        fee = sum(f["commission"] for f in fs)
        opp = (p.requested - p.filled) * p.side * (p.last - p.reference)
        gross = sum(f["qty"] * f["price"] for f in fs)
        records.append(dict(parent_id=p.parent_id, date=day.day, code=p.code, side=p.side,
                            signal_at=p.signal_at, submitted_at=p.started_at, cutoff=last_window,
                            requested=p.requested, filled=p.filled, remaining=p.requested - p.filled,
                            reference=p.reference, end_mark=p.last, filled_gross=gross, commission=fee,
                            timed_cost=cost, filled_slippage=slip, opportunity_cost=opp,
                            implementation_shortfall=slip + fee + opp,
                            vwap=vwap, vwap_kind=("actual" if p.amount_complete else "hlc3_proxy") if p.volume else "unavailable",
                            vwap_deviation=sum(p.side * f["qty"] * (f["price"] - vwap) for f in fs),
                            child_arrival_slippage=sum(p.side * f["qty"] * (
                                f["price"] - book.orders[f["order_id"]].arrival_reference) for f in fs),
                            vwap_schedule_source=("prior_volume" if p.curve is not None else "twap_fallback")
                            if algo == "03" else "",
                            waiting_qty_seconds=sum(f["qty"] * (f["at"] - p.started_at).total_seconds() for f in fs)))
    return records


@dataclass
class Replay:
    book: Book
    parents: pd.DataFrame
    daily: pd.DataFrame
    holdings: pd.DataFrame
    intraday: pd.DataFrame

    def result(self):
        positions = self.holdings.pivot(index="date", columns="code", values="weight")
        targets = self.holdings.pivot(index="date", columns="code", values="target")
        trades = pd.DataFrame([dict(date=f["at"].normalize(), gross=f["price"] * f["qty"],
                                    commission=f["commission"],
                                    slippage=f["side"] * f["qty"] * (f["price"] - f["bar_open"]))
                              for f in self.book.fills], columns=["date", "gross", "commission", "slippage"])
        return Result(self.daily.nav, trades, positions, targets, pd.DataFrame(self.book.events),
                      self.daily.cash, pd.DataFrame(self.book.actions), self.book.execution.initial_cash)


def run(tape, market_days, engine, schedule, model, algo, settings, mode):
    book = Book(engine.execution)
    summaries, weights, path, records = [], [], [], []
    relevant = set().union(*(set(c for c, w in target.weights.items() if w > 0)
                             for target in schedule.values()))
    active_target = {code: 0. for code in relevant}
    for day, info in market_days.items():
        book.begin(info.open, info.rules, info.references, info.corporate)
        if day in schedule:
            active_target = {code: schedule[day].weights[code] for code in relevant}
            parents = parents_for(book, info, schedule[day], model)

            def trace(stamp, book, bars):
                prices = {b.code: b.close for b in bars}
                values = sum(p.shares * prices.get(code, info.references[code])
                             for code, p in book.positions.items() if p.shares)
                path.append(dict(date=day, at=stamp, cash=book.cash, frozen=book.frozen_cash,
                                 equity=book.cash + values, holdings_value=values))

            records.extend(run_window(tape, info, book, parents, algo, settings, mode, trace))
        closing_date = clock_end(day, 47)
        book.advance(closing_date)
        values = {code: float(p.shares * info.final_marks.get(code, info.references[code]))
                  for code, p in book.positions.items() if p.shares}
        nav = book.cash + sum(values.values())
        deviations = [abs(values.get(code, 0.) / nav - w) for code, w in active_target.items()]
        deviation = (sum(deviations) + abs(book.cash / nav - (1 - sum(active_target.values())))) / 2
        summaries.append(dict(date=day, cash=book.cash, nav=nav, deviation=deviation))
        for code, w in sorted(active_target.items()):
            weights.append(dict(date=day, code=code, weight=values.get(code, 0.) / nav, target=w,
                                shares=book.positions.get(code, Position()).shares))
    columns = ["date", "code", "weight", "target", "shares"]
    return Replay(book, pd.DataFrame(records), pd.DataFrame(summaries).set_index("date"),
                  pd.DataFrame(weights, columns=columns), pd.DataFrame(path))
