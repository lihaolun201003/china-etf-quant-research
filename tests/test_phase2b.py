from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from etfquant.backtest import Execution, Rule
from etfquant.execution.matching import Candle
from etfquant.execution.paired import Episode, Task, create_tasks, replay
from etfquant.execution.paired_audit import verify_task
from etfquant.execution.replay import clock_end

DAY = pd.Timestamp("2026-05-28")
CODE = "510300"


def case(first=0, prices=(10.001, 10.002, 10.003), side=1, volumes=(100_000.,) * 3, split="train"):
    ends = tuple(clock_end(DAY, i) for i in range(48))
    before = [Candle(CODE, end, 10., 10., 10., 10., 100_000., 1_000_000.)
              for end in ends[:first]]
    candles = [None if p is None else Candle(CODE, ends[first + i], p, p + .003, p - .003,
                                             p, vols, vols * p)
               for i, (p, vols) in enumerate(zip(prices, volumes))]
    all_bars = tuple(before + candles + [None] * (48 - first - len(candles)))
    market = SimpleNamespace(codes=(CODE,), ends={DAY: ends}, grid={DAY: {CODE: all_bars}},
                             references={DAY: (DAY - pd.Timedelta(hours=9), {CODE: 10.})},
                             liquidity={DAY: {CODE: 50e6}},
                             daily=SimpleNamespace(execution=Execution(), rule=lambda *_: Rule(.1, False)))
    submitted = ends[first] - pd.Timedelta(minutes=5)
    ref = before[-1].end if before else market.references[DAY][0]
    task = Task("task", split, DAY, CODE, side, 10000, 3, first, submitted,
                ends[first + 2], 10., ref, 1000., 50e6)
    return market, task


def test_future_bar_cannot_change_observation_or_first_quote():
    x, t = case(prices=(10.001, 10.002, 10.003))
    y, _ = case(prices=(10.045, 10.080, 10.200), volumes=(2_000., 500_000., 200.))
    a, b = Episode(x, t, "base"), Episode(y, t, "base")
    np.testing.assert_array_equal(a.observation(), b.observation())
    for ep in (a, b):
        ep.step(200, "05")
    oa, ob = a.book.orders[1], b.book.orders[1]
    assert (oa.qty, oa.limit, oa.created_at) == (ob.qty, ob.limit, ob.created_at)


def test_pov_waits_for_finished_bar_and_never_sees_next_volume():
    market, task = case()
    ep = Episode(market, task, "base")
    assert ep.classic("03") == 0.
    ep.step(0, "03")
    assert ep.classic("03") == 1000.
    assert ep.book.orders == {}


def test_lunch_splits_one_clock_without_an_order_at_unobserved_time():
    market, task = case(first=23)
    ep, trace = replay(market, task, "base", "00", trace=True)
    assert [p["at"].strftime("%H:%M") for p in trace] == ["11:30", "13:05", "13:10"]
    orders = list(ep.book.orders.values())
    assert [o.submitted_at.strftime("%H:%M") for o in orders] == ["11:25", "13:00"]
    assert verify_task(ep)["fills"] == 2


def test_missing_open_expires_orders_and_consumes_no_liquidity():
    market, task = case(prices=(None, 10.03, 10.04))
    ep, _ = replay(market, task, "base", "00")
    assert ep.book.orders[1].reason == "deadline_no_bar"
    assert ep.book.fills[0]["at"] == ep.ends[1]
    assert verify_task(ep)["orders"] == 3


def test_sell_proceeds_and_held_shares_reconcile():
    market, task = case(side=-1)
    ep, _ = replay(market, task, "conservative", "00")
    assert ep.filled == 900 and ep.book.positions[CODE].shares == 100
    assert verify_task(ep)["max_cash_error"] < 1e-7


def test_score_charges_unfilled_instead_of_collecting_favorable_skip():
    market, task = case(prices=(9.98, 9.97, 9.96))
    ep = Episode(market, task, "base")
    for _ in range(3):
        ep.step(0, "05")
    assert ep.shortfall < 0
    assert ep.score(120) == 120


def test_limit_repost_uses_same_oms_and_releases_frozen_cash():
    market, task = case()
    ep = Episode(market, task, "base")
    ep.step(500, "05", limit=9.90, ttl=3)
    assert ep.book.frozen_cash > 0
    ep.step(500, "05", limit=10.010, ttl=1)
    assert ep.book.orders[1].status == "cancelled"
    ep.step(0, "05")
    assert ep.book.frozen_cash == 0
    assert verify_task(ep)["orders"] == 2


def test_missing_amount_never_reported_as_exact():
    market, task = case()
    from dataclasses import replace
    bars = list(market.grid[DAY][CODE])
    bars[1] = replace(bars[1], amount=None)
    market.grid[DAY][CODE] = tuple(bars)
    ep, _ = replay(market, task, "base", "00")
    assert ep.summary("00", 120)["vwap_kind"] == "hlc3_proxy"


def test_training_env_has_split_guard_and_no_untrained_fallback():
    pytest.importorskip("stable_baselines3")
    from etfquant.execution.phase2b import tune
    from etfquant.execution.ppo import OrderEnv, train
    market, task = case(split="test")
    with pytest.raises(ValueError, match="training tasks only"):
        OrderEnv(market, (task,), 80.)
    with pytest.raises(ValueError, match="validation tasks only"):
        train(market, (), (task,), {})
    with pytest.raises(ValueError, match="validation tasks only"):
        tune(market, (task,), {})
    with pytest.raises(ValueError, match="trained"):
        replay(market, task, "base", "05")


def test_task_sizing_uses_last_observed_price_and_excludes_sub_lot():
    market, _ = case(first=3)
    config = {"tasks": {"seed": 5, "amounts": [1, 10000], "windows": [15], "start_slots": [3]},
              "splits": {"train": ["2026-05-28", "2026-05-28"]}}
    tasks, invalid = create_tasks(market, config)
    assert len(invalid) == 2 and all(x["reason"] == "below_one_board_lot" for x in invalid)
    assert all(t.qty == 1000 and t.reference_at == t.submitted_at
               for t in tasks["train"])
