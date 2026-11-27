"""Phase 2B single-parent tasks on the Phase 2 paper OMS and matcher."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import Engine, Execution, Position, lot_floor
from ..data import Market
from ..experiments import read_config
from .algorithms import Parameters, quote, released
from .data import PARQUET, Tape
from .matching import Matcher
from .oms import Book, EPS
from .replay import clock_end

OUT = Path("results/phase2b")
NAMES = {"00": "Immediate", "01": "TWAP", "02": "VWAP", "03": "POV",
         "04": "Almgren-Chriss", "05": "PPO"}
PHASE2 = {"00": "00", "01": "02", "02": "03", "03": "04", "04": "05"}
ACTION = (0., .5, 1., 2., 4., math.inf)
FIVE = pd.Timedelta(minutes=5)


@dataclass(frozen=True)
class Task:
    task_id: str
    split: str
    date: pd.Timestamp
    code: str
    side: int
    target_cny: int
    window: int
    start_slot: int
    submitted_at: pd.Timestamp
    deadline: pd.Timestamp
    reference: float
    reference_at: pd.Timestamp
    qty: float
    daily_liquidity: float

    @property
    def notional(self):
        return self.reference * self.qty

    def row(self):
        return {**asdict(self), "notional": self.notional, "minutes": self.window * 5,
                "liquidity_bucket": ("low" if self.daily_liquidity < 50e6 else
                                     "mid" if self.daily_liquidity < 500e6 else "high")}


class TaskMarket:
    def __init__(self, tape, daily):
        self.tape, self.daily = tape, daily
        self.codes = tuple(sorted(daily.market.instruments.index))
        self.grid = {}
        self.ends = {}
        self.references = {}
        self.liquidity = {}
        self.curves = {}
        sessions = daily.market.sessions
        for day, batches in tape.days.items():
            self.ends[day] = tuple(clock_end(day, i) for i in range(48))
            slot_maps = {code: {} for code in self.codes}
            mapping = dict(batches)
            for i, end in enumerate(self.ends[day]):
                for bar in mapping.get(end, ()):
                    slot_maps[bar.code][i] = bar
            self.grid[day] = {code: tuple(slots.get(i) for i in range(48))
                              for code, slots in slot_maps.items()}
            idx = sessions.get_loc(day)
            if idx == 0:
                raise ValueError("Missing preceding daily session")
            prior = sessions[idx - 1]
            bars = daily.market.fields
            refs = (daily.last_mark.loc[prior] - bars["dividend"].loc[day].fillna(0)) / bars[
                "split"].loc[day].fillna(1)
            self.references[day] = (prior + pd.Timedelta(hours=15), refs.to_dict())
            self.liquidity[day] = daily.adv.loc[prior].fillna(0.).to_dict()

    @classmethod
    def load(cls, expected_hash):
        digest = sha256(PARQUET.read_bytes()).hexdigest()
        if digest != expected_hash:
            raise ValueError(f"Minute tape hash mismatch: {digest}")
        config = read_config()
        tape = Tape.load()
        if len(tape.frame) != 147_720 or tape.frame.code.nunique() != 25 or len(tape.days) != 125:
            raise ValueError("Expected the Phase 2 minute snapshot (147,720 bars, 25 ETFs, 125 sessions)")
        return cls(tape, Engine(Market.load(), Execution(**config["execution"])))

    def curve(self, task, count):
        key = task.date, task.code, count
        if key not in self.curves:
            self.curves[key] = self.tape.curve(*key)
        full = self.curves[key]
        return None if full is None else full[task.start_slot:task.start_slot + task.window]


def create_tasks(market, config):
    """Stratify by code, capital, side and window before seeing the price path."""
    options = config["tasks"]
    rng = np.random.default_rng(options["seed"])
    tasks, invalid = {}, []
    execution = market.daily.execution
    for split, bounds in config["splits"].items():
        days = [day for day in market.ends if pd.Timestamp(bounds[0]) <= day <= pd.Timestamp(bounds[1])]
        if not days:
            raise ValueError(f"No source sessions for {split}")
        grid = [(code, amount, window, side) for code in market.codes for amount in options["amounts"]
                for window in options["windows"] for side in (1, -1)]
        # Every date receives nearly the same number of task assignments.
        day_idx = np.tile(rng.permutation(len(days)), 1 + len(grid) // len(days))[:len(grid)]
        rng.shuffle(day_idx)
        valid = []
        for i, ((code, amount, minutes, side), date_idx) in enumerate(zip(grid, day_idx), 1):
            day, window = days[date_idx], minutes // 5
            choices = [j for j in options["start_slots"] if j + window <= 48]
            first = int(rng.choice(choices))
            stamp = market.ends[day][first] - FIVE
            deadline = market.ends[day][first + window - 1]
            previous = next((b for b in reversed(market.grid[day][code][:first])
                             if b is not None and b.volume > 0), None)
            prior, daily_refs = market.references[day]
            ref = float(previous.close if previous is not None else daily_refs[code])
            ref_at = previous.end if previous is not None else prior
            qty = lot_floor(amount / ref, execution.lot) if ref > 0 and math.isfinite(ref) else 0.
            task = Task(f"{split}-{i:04d}", split, day, code, side, amount, window, first, stamp,
                        deadline, ref, ref_at, qty, float(market.liquidity[day][code]))
            fee = max(execution.minimum_commission, task.notional * execution.commission_bps / 10_000)
            if not qty or task.notional + fee > execution.initial_cash:
                invalid.append({**task.row(), "reason": "below_one_board_lot" if not qty else "unfunded_at_arrival"})
            else:
                valid.append(task)
        tasks[split] = tuple(valid)
    return tasks, invalid


class Episode:
    """Order policy sees observations, with the next closed bar consumed only after placement."""
    def __init__(self, market, task, mode, params=None):
        self.task = task
        self.mode = mode
        self.execution = market.daily.execution
        self.params = replace(params or Parameters(), window=task.window)
        self.book = Book(self.execution)
        self.book.begin(task.submitted_at, {task.code: market.daily.rule(task.code, task.date)},
                        {task.code: market.references[task.date][1][task.code]})
        if task.side == -1:
            self.book.positions[task.code] = Position(task.qty)
            self.book.cash -= task.notional
        self.matcher = Matcher(self.book, mode)
        self.ends = market.ends[task.date][task.start_slot:task.start_slot + task.window]
        self.bars = market.grid[task.date][task.code][task.start_slot:task.start_slot + task.window]
        begin = task.start_slot
        self.history = [b for b in market.grid[task.date][task.code][max(0, begin - 6):begin]
                        if b is not None and b.volume > 0]
        self.step_num = 0
        self.last = task.reference
        self.observed_volume = 0.
        self.filled = 0.
        self.actual_amount = 0.
        self.proxy_amount = 0.
        self.amount_complete = True
        self.market_trade_bars = 0
        self.vwap_curve = None
        self.schedule_kind = ""
        self.modeled_cost = 0.
        self.filled_shortfall = 0.
        self.slippage = 0.
        self.wait = 0.
        self.gross = 0.
        self.fee = 0.
        self.used_actions = Counter()

    @property
    def remaining(self):
        return self.task.qty - self.filled

    @property
    def done(self):
        return self.step_num == self.task.window

    def observation(self):
        task = self.task
        recent = self.history[-6:]
        returns = [math.log(b.close / a.close) for a, b in zip(recent, recent[1:])]
        recent_return = returns[-1] if returns else 0.
        recent_risk = math.sqrt(sum(x*x for x in returns) / len(returns)) if returns else 0.
        recent_volume = recent[-1].volume if recent else 0.
        return np.array([
            self.remaining / task.qty, self.step_num / task.window, task.window / 48.,
            (task.start_slot + self.step_num) / 48., task.side,
            np.clip(task.side * (self.last / task.reference - 1) * 100, -10., 10.),
            np.clip(task.side * recent_return * 100, -10., 10.),
            np.clip(recent_risk * 100, 0., 10.),
            math.log1p(recent_volume / task.qty),
            math.log1p(self.observed_volume / task.qty),
            self.execution.lot / task.qty,
            task.notional / self.execution.initial_cash,
            math.log10(1 + task.daily_liquidity) / 10,
            self.book.free_cash / self.execution.initial_cash,
            float(bool(recent)),
        ], dtype=np.float32)

    def classic(self, code):
        return released(PHASE2[code], self.task.qty, self.filled, self.step_num,
                        self.observed_volume, self.params, self.execution.lot, self.vwap_curve)

    def ppo_quantity(self, action):
        multiple = ACTION[int(action)]
        if math.isinf(multiple):
            return self.remaining
        ideal = max(self.execution.lot, self.remaining / (self.task.window - self.step_num))
        return min(self.remaining, lot_floor(ideal * multiple, self.execution.lot))

    def step(self, quantity, model, limit=None, ttl=1):
        """Optional passive limit rests for ttl bars. A new child cancels the previous live child."""
        if self.done or not math.isfinite(quantity) or quantity < 0 or ttl < 1:
            raise ValueError("Invalid or finished execution step")
        t, book = self.task, self.book
        end = self.ends[self.step_num]
        start = end - FIVE
        quantity = lot_floor(min(self.remaining, quantity), self.execution.lot)
        if quantity:
            for working in book.working():
                book.finish(working, start, "cancelled", "cancel_replace")
            lower, upper = book.bands[t.code]
            active = limit is None
            if active:
                limit, _, _ = quote("00", t.side, t.reference, self.last, (), self.remaining,
                                    t.qty, self.step_num, self.params, lower, upper)
            if t.side == 1 and limit > 0 and math.isfinite(limit):
                budget = book.free_cash
                rate = book.execution.commission_bps / 10_000
                affordable = lot_floor(min((budget - book.execution.minimum_commission) / limit,
                                           budget / (limit * (1 + rate))), self.execution.lot)
                if affordable > 0:
                    quantity = min(affordable, quantity)
            order = book.new(t.task_id, model, t.code, t.side, limit, quantity, active,
                             t.reference_at, start, self.ends[min(self.step_num + ttl - 1, len(self.ends) - 1)],
                             arrival_reference=self.last)
            book.submit(order, start)
        before = len(book.fills)
        bar = self.bars[self.step_num]
        if bar is None:
            book.advance(end)
            for working in book.working():
                if working.expires_at <= end:
                    book.finish(working, end, "expired", "deadline_no_bar")
        else:
            self.matcher.on_bars((bar,))
            if bar.volume > 0:
                self.last = bar.close
                self.history.append(bar)
                self.observed_volume += bar.volume
                self.amount_complete &= bar.amount is not None
                self.actual_amount += bar.amount or 0.
                self.proxy_amount += (bar.high + bar.low + bar.close) / 3 * bar.volume
                self.market_trade_bars += 1
        delta = 0.
        for fill in book.fills[before:]:
            qty, price, fee = fill["qty"], fill["price"], fill["commission"]
            self.filled += qty
            self.gross += qty * price
            self.fee += fee
            self.modeled_cost += fee + t.side * qty * (price - fill["bar_open"])
            realized = t.side * qty * (price - t.reference)
            self.filled_shortfall += realized
            self.slippage += t.side * qty * (price - book.orders[fill["order_id"]].arrival_reference)
            self.wait += qty * (fill["at"] - t.submitted_at).total_seconds() / 60
            delta += realized + fee
        self.step_num += 1
        return delta

    @property
    def opportunity(self):
        return self.remaining * self.task.side * (self.last - self.task.reference)

    @property
    def shortfall(self):
        return self.filled_shortfall + self.fee + self.opportunity

    def score(self, penalty):
        guarded = self.filled_shortfall + self.fee + max(self.opportunity, 0.)
        return guarded * 10_000 / self.task.notional + penalty * self.remaining / self.task.qty

    def summary(self, model, penalty):
        t, book = self.task, self.book
        n = len(book.orders)
        ratio = lambda a, b: a / b if b else math.nan
        vwap = ratio(self.actual_amount if self.amount_complete else self.proxy_amount, self.observed_volume)
        vwap_gap = (t.side * (self.gross - self.filled * vwap)) if self.filled else math.nan
        return {**t.row(), "model": model, "mode": self.mode, "filled": self.filled,
                "completion": self.filled / t.qty, "children": n,
                "filled_children": sum(o.filled > 0 for o in book.orders.values()),
                "child_fill_rate": ratio(sum(o.filled > 0 for o in book.orders.values()), n),
                "avg_fill_price": ratio(self.gross, self.filled), "wait_minutes": ratio(self.wait, self.filled),
                "commission": self.fee, "arrival_slippage": self.slippage,
                "execution_cost": self.modeled_cost, "implementation_shortfall": self.shortfall,
                "is_bps": self.shortfall * 10_000 / t.notional,
                "completion_adjusted_bps": self.score(penalty),
                "opportunity_cost": self.opportunity, "vwap": vwap,
                "vwap_kind": ("actual" if self.amount_complete else "hlc3_proxy") if self.observed_volume else "unavailable",
                "vwap_schedule": self.schedule_kind, "vwap_deviation": vwap_gap,
                "cancelled": sum(o.status == "cancelled" for o in book.orders.values()),
                "rejected": sum(o.status == "rejected" for o in book.orders.values()),
                "trade_bars": self.market_trade_bars, "cash_end": book.cash,
                "shares_end": book.positions.get(t.code, Position()).shares}


def replay(market, task, mode, model, params=None, policy=None, trace=False):
    ep = Episode(market, task, mode, params)
    if model == "02":
        ep.vwap_curve = market.curve(task, ep.params.vwap_days)
        ep.schedule_kind = "prior_volume" if ep.vwap_curve is not None and ep.vwap_curve.sum() else "twap_fallback"
    if (model == "05") != (policy is not None):
        raise ValueError("PPO requires a loaded, trained policy")
    history = []
    while not ep.done:
        if policy is None:
            quantity = ep.classic(model)
        elif ep.remaining > 0:
            action = policy(ep.observation())
            ep.used_actions[action] += 1
            quantity = ep.ppo_quantity(action)
        else:
            quantity = 0.
        ep.step(quantity, model)
        if trace:
            stamp = ep.ends[ep.step_num - 1]
            history.append({"task_id": task.task_id, "model": model, "at": stamp,
                            "filled": ep.filled, "remaining": ep.remaining, "requested_child": quantity,
                            "cash": ep.book.cash, "frozen_cash": ep.book.frozen_cash})
    return ep, history
