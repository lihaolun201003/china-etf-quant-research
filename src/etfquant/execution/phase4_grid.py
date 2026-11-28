"""Phase 4 mechanical grid on the pinned minute tape and existing paper OMS."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from hashlib import file_digest
from itertools import product
from pathlib import Path
import math
import tomllib

import pandas as pd

from ..autonomous.arena import IndexedBook
from ..backtest import Engine, Execution, band, lot_floor, tick_round
from ..data import DB, Market
from ..experiments import read_config
from .data import PARQUET, RAW, SLOTS, Tape
from .matching import Matcher
from .oms import EPS


OUT = Path("results/phase4_grid")
CONFIG = Path("configs/phase4_grid.toml")
NAMES = {"510050": "上证50 ETF", "510300": "沪深300 ETF"}
PORTFOLIOS = {"A": ("510050",), "B": ("510300",), "C": tuple(NAMES), "cash": ()}
FIFTEEN = pd.Timedelta(hours=15)


def digest(path):
    with open(path, "rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class Session:
    date: pd.Timestamp
    asof: pd.Timestamp
    open_at: pd.Timestamp
    close_at: pd.Timestamp
    rule: object
    reference: float
    bars: tuple
    ex_action: object = None
    record_action: object = None
    pay_action: object = None


def load():
    with CONFIG.open("rb") as handle:
        cfg = tomllib.load(handle)
    setup = cfg["experiment"]
    tape_hash = digest(PARQUET)
    if tape_hash != setup["tape_sha256"]:
        raise ValueError("Unexpected five-minute snapshot hash")
    tape = pd.read_parquet(PARQUET)
    frame = tape[tape.code.isin(NAMES) & tape.date.between(setup["start"], setup["end"])].copy()
    market = Market.load()
    execution = Execution(**read_config()["execution"])
    daily = Engine(market, execution)
    days = market.sessions[(market.sessions >= setup["start"]) & (market.sessions <= setup["end"])]
    if not len(days) or str(days[0].date()) != setup["start"] or str(days[-1].date()) != setup["end"]:
        raise ValueError("Calendar does not cover the requested dates")
    expected = pd.MultiIndex.from_product([days, NAMES, SLOTS], names=["date", "code", "slot"])
    observed = pd.MultiIndex.from_frame(frame[["date", "code", "slot"]])
    actual_slot = frame.end.dt.hour * 60 + frame.end.dt.minute
    if (observed.has_duplicates or len(expected.difference(observed)) or len(observed.difference(expected))
            or not frame.source.eq("tencent_mkline").all() or not actual_slot.eq(frame.slot).all()
            or not frame.end.dt.normalize().eq(frame.date).all()):
        raise ValueError("Incomplete or invalid five-minute source coverage")
    # The current window contains no effective actions. Fail closed if a future snapshot
    # introduces any action until its announcement and settlement dates are verified.
    for field, neutral in (("split", 1), ("dividend", 0)):
        if market.fields[field].loc[days, list(NAMES)].fillna(neutral).ne(neutral).any().any():
            raise ValueError(f"Verify effective, publication and settlement dates for {field}")
    source = Tape(frame.sort_values(["end", "code"]))
    clocks = {code: [] for code in NAMES}
    for day in days:
        prior = market.sessions[market.sessions.get_loc(day) - 1]
        by_code = defaultdict(list)
        for _, bars in source.days[day]:
            for bar in bars:
                by_code[bar.code].append(bar)
        for code, bars in by_code.items():
            rule = daily.rule(code, day)
            ref = float(daily.last_mark.at[prior, code])
            close = market.fields["close"].at[day, code]
            volume = market.fields["volume"].at[day, code]
            if (rule.t0 or not math.isfinite(ref) or ref <= 0 or not math.isfinite(close)
                    or abs(bars[-1].close - close) > .00101
                    or not math.isclose(sum(b.volume for b in bars), volume, rel_tol=.0001, abs_tol=100)):
                raise ValueError(f"Source reconciliation failed for {code} on {day.date()}")
            clocks[code].append(Session(day, prior + FIFTEEN, bars[0].start, day + FIFTEEN,
                                        rule, ref, tuple(bars)))
    snap_path = RAW / f"snapshot_{days[0]:%Y%m%d}_{days[-1]:%Y%m%d}.json"
    manifest = {
        "minute_sha256": tape_hash, "database_sha256": digest(DB),
        "source_manifest_sha256": digest(snap_path), "experiment_config_sha256": digest(CONFIG),
        "base_config_sha256": digest(Path("configs/experiment.toml")),
        "sessions": len(days), "bars_per_etf": len(days) * 48,
        "zero_volume_bars": frame.groupby("code").volume.apply(lambda x: int(x.eq(0).sum())).to_dict(),
    }
    return cfg, replace(execution, slippage_bps=0., commission_bps=0., minimum_commission=0.), clocks, manifest


@dataclass(frozen=True)
class Case:
    experiment_id: str
    parameter_id: str
    portfolio: str
    kind: str
    weight: float
    spacing: float = 0.
    qty: int = 0
    mode: str = "base"
    bps: float = 0.
    minimum: int = 0

    @property
    def scenario(self):
        return f"{self.mode}-{self.bps:g}-{self.minimum}"


def cases(cfg):
    grid = cfg["grid"]
    fees = cfg["sensitivity"]
    scenarios = [(mode, 0., 0) for mode in fees["matching"]]
    scenarios += [("base", bps, minimum)
                  for bps, minimum in product(fees["commission_bps"], fees["minimum_commission"])]
    benchmarks = [Case("cash", "cash", "cash", "cash", 0.)]
    trials = []
    for mode, bps, minimum in scenarios:
        tag = f"{mode}-{bps:g}-{minimum}"
        for portfolio in "ABC":
            benchmarks.append(Case(f"hold-{portfolio}-{tag}", f"hold-{portfolio}", portfolio,
                                   "direct_hold", 1., mode=mode, bps=bps, minimum=minimum))
            if tag == "base-0-0":
                benchmarks.extend(Case(f"hold-{portfolio}-{int(w * 100)}", f"hold-{portfolio}-{int(w * 100)}",
                                       portfolio, "same_weight_hold", w) for w in grid["initial_weight"])
        for portfolio, (spacing, qty, weight) in product(
                "ABC", product(grid["spacing"], grid["shares"], grid["initial_weight"])):
            key = f"{portfolio}-{round(spacing * 1000):02d}-{qty:04d}-{round(weight * 100):02d}"
            trials.append(Case(f"{key}-{tag}", key, portfolio, "grid", weight,
                               spacing, qty, mode, bps, minimum))
    return benchmarks, trials


class GridPairs:
    """Match opposing executions FIFO on the same edge, with fees assigned pro rata."""
    def __init__(self):
        self.waiting = defaultdict(deque)
        self.volume = Counter()
        self.profit = 0.
        self.gross_profit = 0.

    def add(self, edge, side, qty, price, fee):
        pending = self.waiting[edge]
        fee_per_share = fee / qty
        while qty and pending and pending[0][0] == -side:
            old_side, old_qty, old_price, old_fee = pending.popleft()
            paired = min(qty, old_qty)
            self.volume[edge] += paired
            gross = side * (old_price - price) * paired
            self.gross_profit += gross
            self.profit += gross - paired * (old_fee + fee_per_share)
            qty -= paired
            if old_qty > paired:
                pending.appendleft((old_side, old_qty - paired, old_price, old_fee))
        if qty:
            pending.append((side, qty, price, fee_per_share))


class Sleeve:
    def __init__(self, code, case, execution, capital, collar):
        self.code, self.case, self.capital = code, case, capital
        self.collar = collar
        self.book = IndexedBook(replace(execution, initial_cash=capital,
                                        commission_bps=case.bps, minimum_commission=case.minimum))
        self.matcher = Matcher(self.book, case.mode, skip_two_sided=True)
        self.anchor = None
        self.anchor_at = None
        self.generation = 0
        self.remainders = dict.fromkeys((1, -1), case.qty)
        self.blocked = {}
        self.shortages = Counter()
        self.labels = {}
        self.seed_at = None
        self.seed_qty = self.seed_gross = self.seed_spent = 0.
        self.seed_remaining = None
        self.lots = deque()
        self.basis = self.realized = 0.
        self.pairs = GridPairs()
        self.cash_floor = capital
        self.sold_out = False
        self.cash_zero = False
        self.rows = []
        self.cash_path = []
        self.share_path = []

    def order(self, label, side, price, qty, at, asof, deadline, active=False):
        order = self.book.new(label, self.case.parameter_id, self.code, side, price, qty,
                              active, asof, at, deadline)
        return self.book.submit(order, at)

    def seed(self, bar, observed, asof, *, submitted_at=None, budget=None):
        _, upper = self.book.bands[self.code]
        limit = min(upper, tick_round(observed * (1 + self.collar / 10_000)))
        if budget is None:
            budget = self.capital * self.case.weight - self.seed_spent
        budget = min(budget, self.book.free_cash)
        qty = lot_floor(budget / limit, self.book.execution.lot)
        while qty and qty * limit + self.book.fee(qty * limit) > budget + EPS:
            qty -= self.book.execution.lot
        if self.seed_remaining is not None:
            qty = min(qty, self.seed_remaining)
        if qty:
            self.order("seed", 1, limit, qty, bar.start if submitted_at is None else submitted_at,
                       asof, bar.end, active=True)
        elif self.seed_qty:
            self.finish_seed(asof)

    def finish_seed(self, at):
        self.anchor = tick_round(self.seed_gross / self.seed_qty)
        self.seed_at = self.anchor_at = at

    def quotes(self, at, session):
        if not self.case.qty or self.anchor is None:
            return
        live_sides = {o.side for o in self.book.working()}
        lower, upper = self.book.bands[self.code]
        for side in (1, -1):
            if side in live_sides:
                continue
            price = tick_round(self.anchor - side * self.case.spacing)
            qty = self.remainders[side]
            reason = ""
            if not lower - EPS <= price <= upper + EPS or price <= 0:
                reason = "outside_exchange_band"
            elif side == 1 and qty * price + self.book.fee(qty * price) > self.book.free_cash + EPS:
                reason = "insufficient_cash"
            elif side == -1 and qty > self.book.free_sellable(self.code) + EPS:
                reason = "insufficient_sellable_or_t1"
            if reason and self.blocked.get(side) == reason:
                continue
            label = f"grid-{self.generation}-{side}"
            order = self.order(label, side, price, qty, at, self.anchor_at, session.close_at)
            edge = tuple(sorted((self.anchor, price)))
            self.labels[order.order_id] = edge
            if order.reason != reason:
                raise RuntimeError("Quote precheck disagrees with the OMS")
            if reason:
                self.blocked[side] = reason
                self.shortages[reason] += 1
            else:
                self.blocked.pop(side, None)

    def account(self, fill, *, pair=True):
        qty, price, fee = fill["qty"], fill["price"], fill["commission"]
        if fill["side"] == 1:
            cost = price + fee / qty
            self.basis += cost * qty
            self.lots.append((qty, cost))
        else:
            cost = 0.
            remaining = qty
            while remaining:
                old_qty, old_cost = self.lots.popleft()
                used = min(remaining, old_qty)
                cost += used * old_cost
                remaining -= used
                if old_qty > used:
                    self.lots.appendleft((old_qty - used, old_cost))
            self.basis -= cost
            self.realized += qty * price - fee - cost
        if pair and fill["parent_id"] != "seed":
            self.pairs.add(self.pair_edge(fill["order_id"]), fill["side"], qty, price, fee)

    def pair_edge(self, order_id):
        return self.labels[order_id]

    def after_fill(self, fill, at):
        self.account(fill)
        order = self.book.orders[fill["order_id"]]
        if order.parent_id == "seed":
            if self.seed_remaining is None:
                self.seed_remaining = order.qty
            self.seed_remaining -= fill["qty"]
            self.seed_qty += fill["qty"]
            self.seed_gross += fill["qty"] * fill["price"]
            self.seed_spent += fill["qty"] * fill["price"] + fill["commission"]
            if not self.seed_remaining:
                self.finish_seed(at)
        else:
            self.remainders[order.side] -= fill["qty"]
            if not self.remainders[order.side]:
                for sibling in self.book.working():
                    self.book.finish(sibling, at, reason="grid_anchor_moved")
                self.anchor, self.anchor_at = order.limit, at
                self.generation += 1
                self.remainders = dict.fromkeys((1, -1), self.case.qty)
        self.cash_floor = min(self.cash_floor, self.book.cash)
        self.cash_zero |= self.book.cash <= EPS
        self.sold_out |= self.seed_at is not None and self.book.positions[self.code].shares <= EPS

    def begin(self, session):
        self.book.begin(session.open_at, {self.code: session.rule}, {self.code: session.reference})

    def observe_bar(self, bar):
        pass

    def end(self, session, snapshot):
        self.rows.append(snapshot)

    def run(self, sessions):
        for session in sessions:
            self.begin(session)
            observed, asof = session.reference, session.asof
            refresh = True
            pos = self.book.positions.get(self.code)
            shares = pos.shares if pos else 0.
            for bar in session.bars:
                if self.anchor is None:
                    self.seed(bar, observed, asof)
                if refresh:
                    self.quotes(bar.start, session)
                previous = len(self.book.fills)
                self.matcher.on_bars((bar,))
                refresh = len(self.book.fills) > previous
                for fill in self.book.fills[previous:]:
                    self.after_fill(fill, bar.end)
                    shares += fill["side"] * fill["qty"]
                self.cash_path.append(self.book.cash)
                self.share_path.append(shares)
                self.observe_bar(bar)
                if bar.volume:
                    observed, asof = bar.close, bar.end
            pos = self.book.positions.get(self.code)
            shares = pos.shares if pos else 0.
            self.end(session, dict(date=session.date, cash=self.book.cash, shares=shares,
                                   mark=observed, market_value=shares * observed,
                                   sellable=pos.sellable(session.date, False) if pos else 0.,
                                   anchor=self.anchor, grid_generation=self.generation,
                                   realized=self.realized, unrealized=shares * observed - self.basis))
        return self

    def pair_count(self):
        return sum(int(qty // self.case.qty) for qty in self.pairs.volume.values())
