"""Continuous portfolio accounts driven by the existing Phase 2 OMS."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import math

import numpy as np

from ..backtest import Position, lot_floor
from ..execution.algorithms import Parameters, quote
from ..execution.matching import Matcher
from ..execution.oms import Book, EPS, WORKING


class IndexedBook(Book):
    """Use the same transitions with an index over outstanding orders."""
    def __init__(self, execution):
        super().__init__(execution)
        self.live = {}

    def working(self, code=None):
        return [o for o in self.live.values() if code is None or o.code == code]

    def event(self, order, status, at, reason=""):
        self.advance(at)
        if status in WORKING:
            self.live[order.order_id] = order
        else:
            self.live.pop(order.order_id, None)
        super().event(order, status, at, reason)


@dataclass
class Lot:
    qty: float
    cost: float
    bought_at: object


class Arena:
    def __init__(self, market, interval, *, model="", execution=None, matching="base",
                 cap=1., pool="all", style="active", band=.025, trace=False):
        self.market = market
        self.start, self.stop = interval
        if not 0 <= self.start < self.stop <= len(market.ends) or self.start % 48 or self.stop % 48:
            raise ValueError("Replay boundaries must be complete exchange sessions")
        self.i = self.start
        self.model = model
        self.book = IndexedBook(execution or market.inputs.daily.execution)
        self.matcher = Matcher(self.book, matching)
        self.cap, self.style, self.band, self.trace = cap, style, band, trace
        self.eligible = market.allowed(pool)
        self.holdings = np.zeros(len(market.codes))
        self.cost_basis = np.zeros(len(market.codes))
        self.target = np.zeros(len(market.codes))
        self.goal = np.zeros(len(market.codes))
        self.anchor = np.zeros(len(market.codes))
        self.attempts = np.zeros(len(market.codes), dtype=int)
        self.lots = defaultdict(deque)
        self.sold = []
        self.peak = self.nav = self.book.cash
        self.recent_nav = deque([self.nav], maxlen=48)
        self.lowest = 0.
        self.max_exposure = 0.
        self.daily, self.decisions, self.positions = [], [], []
        self.action_counts = Counter()
        self.params = Parameters(window=4)
        self.signal_at = None
        self._begin()

    @property
    def day(self):
        return self.market.days[self.i // 48]

    @property
    def asof(self):
        if self.i == 0:
            return self.day.asof
        return self.market.ends[self.i - 1]

    def _begin(self):
        day = self.day
        self.book.begin(self.market.starts[self.i], day.rules, day.refs, day.actions)
        for code, (split, dividend) in day.actions.items():
            j = self.market.lookup[code]
            self.holdings[j] *= split
            self.goal[j] *= split
            if self.anchor[j] > 0:
                self.anchor[j] = (self.anchor[j] - dividend) / split
            self.cost_basis[j] -= dividend * self.holdings[j] / split
            for lot in self.lots[code]:
                lot.qty *= split
                lot.cost = (lot.cost - dividend) / split

    def available(self):
        shares = self.holdings.copy()
        for code, pos in self.book.positions.items():
            shares[self.market.lookup[code]] = pos.sellable(self.day.date, self.day.rules[code].t0)
        return shares

    def weights(self):
        marked = self.holdings * self.market.mark_before[self.i]
        return marked / (self.book.cash + marked.sum())

    def observation(self):
        i, m = self.i, self.market
        last = i - 1
        prices = m.mark_before[i]
        weights = self.weights()
        held = self.holdings > EPS
        basis = np.divide(self.cost_basis, self.holdings, out=np.zeros_like(prices), where=held)
        relative = np.divide(prices, basis, out=np.ones_like(prices), where=basis > 0) - 1
        features = m.features[last] if last >= 0 else np.zeros_like(m.features[0])
        per_asset = np.column_stack([features, weights, self.available() * prices / self.nav,
                                     np.clip(relative * 10., -10., 10.), self.eligible])
        global_state = [self.book.cash / self.nav, self.book.free_cash / self.nav,
                        math.log(self.nav / self.book.execution.initial_cash),
                        self.nav / max(self.recent_nav) - 1., (i % 48) / 48.,
                        m.market_return[last] * 10. if last >= 0 else 0.,
                        m.breadth[last] if last >= 0 else .5]
        return np.concatenate([per_asset.ravel(), global_state]).astype(np.float32)

    def allocation(self, action):
        """HOLD, cash, or change one ETF while retaining other holdings when funded."""
        action = int(action)
        if action == 0:
            return None
        if action == 1:
            return np.zeros_like(self.target)
        j, level = divmod(action - 2, 5)
        if j >= len(self.eligible) or not self.eligible[j] or self.i < 1 or self.market.age[self.i - 1, j] > 12:
            return None
        # Rotate gradually. Other targets survive unless the new weight requires funding.
        w = self.weights()
        w = np.minimum(w, self.cap)
        amount = min(self.cap, (0., .25, .50, .75, 1.)[level])
        w[j] = 0.
        if w.sum() > 1 - amount:
            w *= (1 - amount) / w.sum()
        w[j] = amount
        return w

    def _set_target(self, target, refresh):
        if target is None:
            return False
        target = np.asarray(target, dtype=float)
        if target.shape != self.target.shape or not np.isfinite(target).all() or np.min(target) < -EPS:
            raise ValueError("Invalid portfolio target weights")
        target = np.where(self.eligible, np.clip(target, 0., self.cap), 0.)
        if target.sum() > 1. + EPS:
            raise ValueError("Portfolio weights exceed 100%")
        if not refresh and np.max(np.abs(target - self.target)) <= .002:
            return False
        self.target = target
        self.anchor = self.market.mark_before[self.i].copy()
        nav = self.book.cash + self.holdings @ self.anchor
        qty = np.divide(target * nav, self.anchor, out=np.zeros_like(target), where=self.anchor > 0)
        lot = self.book.execution.lot
        self.goal = np.floor((qty + 1e-9) / lot) * lot
        self.signal_at = self.asof
        self.attempts.fill(0)
        for o in self.book.working():
            self.book.finish(o, self.market.starts[self.i], "cancelled", "target_changed")
        return True

    def _orders(self):
        if self.signal_at is None:
            return
        prices = self.market.mark_before[self.i]
        nav = self.book.cash + self.holdings @ prices
        options = self.book.execution
        desired = self.goal
        delta = desired - self.holdings
        meaningful = (np.abs(delta) * prices >= self.band * nav) | ((desired == 0) & (delta < 0))
        idx = np.flatnonzero(meaningful & (np.abs(delta) > EPS) & (prices > 0))
        if not len(idx):
            return
        book = self.book
        start = self.market.starts[self.i]
        active_codes = {o.code for o in book.working()}
        for j in sorted(idx, key=lambda a: (delta[a] > 0, -abs(delta[a]) * prices[a], a)):
            code = self.market.codes[j]
            if code in active_codes:
                continue
            side = 1 if delta[j] > 0 else -1
            algo = {"active": "00", "fixed_limit": "01", "dynamic_limit": "06"}[self.style]
            lower, upper = book.bands[code]
            ref = self.anchor[j] if self.anchor[j] > 0 else prices[j]
            recent = self.market.marks[max(0, self.i - 6):self.i, j]
            slot = int(self.attempts[j] % self.params.window)
            price, active, ttl = quote(algo, side, ref, prices[j], recent,
                                       abs(delta[j]), abs(delta[j]), slot, self.params, lower, upper)
            if side == 1:
                funds = book.free_cash
                rate = options.commission_bps / 10_000
                capacity = min((funds - options.minimum_commission) / price, funds / (price * (1 + rate)))
                qty = lot_floor(min(delta[j], capacity), options.lot)
            else:
                capacity = book.free_sellable(code)
                qty = abs(delta[j]) if desired[j] == 0 and capacity >= self.holdings[j] - EPS else lot_floor(
                    min(abs(delta[j]), capacity), options.lot)
            if qty <= EPS:
                continue
            end = self.market.ends[min(self.i + ttl - 1, self.i // 48 * 48 + 47, self.stop - 1)]
            order = book.new(f"{self.model}_{self.i}", self.model, code, side, price, qty,
                             active, self.signal_at, start, end, arrival_reference=prices[j])
            book.submit(order, start)
            self.attempts[j] += 1

    def _account_fill(self, f):
        code, traded = f["code"], f["qty"]
        j = self.market.lookup[code]
        fee, price = f["commission"], f["price"]
        lots = self.lots[code]
        if f["side"] == 1:
            basis = traded * price + fee
            self.holdings[j] += traded
            self.cost_basis[j] += basis
            lots.append(Lot(traded, basis / traded, f["at"]))
            return
        outstanding, realized, age = traded, traded * price - fee, 0.
        while outstanding > EPS:
            lot = lots[0]
            qty = min(lot.qty, outstanding)
            realized -= qty * lot.cost
            self.cost_basis[j] -= qty * lot.cost
            age += qty * (f["at"] - lot.bought_at).total_seconds() / 60.
            lot.qty -= qty
            outstanding -= qty
            if lot.qty <= EPS:
                lots.popleft()
        self.holdings[j] -= traded
        if abs(self.holdings[j]) < EPS:
            self.holdings[j] = self.cost_basis[j] = 0.
        self.sold.append({"fill_id": f["fill_id"], "at": f["at"], "code": code, "qty": traded,
                          "realized_pnl": realized, "holding_minutes": age / traded})

    def step(self, target=None, action="hold", reason="", refresh=False):
        i = self.i
        if i >= self.stop:
            raise ValueError("Account is already complete")
        prev = self.nav
        changed = self._set_target(target, refresh)
        if self.trace:
            self.decisions.append(dict(at=self.market.starts[i], asof=self.asof, action=action, reason=reason,
                                       target_changed=changed, target_total=self.target.sum(),
                                       targets=";".join(f"{c}={w:.6f}" for c,w in zip(
                                           self.market.codes, self.target) if w > 0) if changed else ""))
        self.action_counts[str(action)] += 1
        self._orders()
        n = len(self.book.fills)
        bars = self.market.bars[i]
        if bars:
            self.matcher.on_bars(bars)
        else:
            end = self.market.ends[i]
            self.book.advance(end)
            for order in self.book.working():
                if order.expires_at <= end:
                    self.book.finish(order, end, "expired", "no_bar")
        dollars = 0.
        for f in self.book.fills[n:]:
            self._account_fill(f)
            dollars += f["qty"] * f["price"]
        marks = self.market.marks[i]
        positions = self.holdings * marks
        self.nav = self.book.cash + float(positions.sum())
        self.peak = max(self.peak, self.nav)
        self.recent_nav.append(self.nav)
        self.max_exposure = max(self.max_exposure, float(positions.max()/self.nav))
        self.lowest = min(self.lowest, self.nav / self.peak - 1.)
        if i % 48 == 47:
            self.daily.append(dict(date=self.day.date, nav=self.nav, cash=self.book.cash,
                                   holdings=float(positions.sum()), drawdown=self.nav/self.peak - 1.,
                                   intraday_max_drawdown=self.lowest, max_weight=float(positions.max()/self.nav)))
            if self.trace:
                self.positions.extend(dict(date=self.day.date, code=c, qty=self.holdings[j],
                                           mark=marks[j], weight=positions[j]/self.nav, target=self.target[j])
                                      for j,c in enumerate(self.market.codes))
        self.i += 1
        if self.i < self.stop and self.i % 48 == 0:
            self._begin()
        return math.log(self.nav / prev), dollars / prev
