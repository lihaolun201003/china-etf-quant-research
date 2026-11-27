from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from etfquant.backtest import Execution, Rule
from etfquant.execution.matching import Candle
from etfquant.execution.replay import clock_end
from etfquant.autonomous.arena import Arena
from etfquant.autonomous.audit import audit
from etfquant.autonomous.market import Day

CODE = "510300"


def fixture(second=10., first_open=10., corporate=None, t0=False):
    dates = pd.DatetimeIndex(["2026-07-01", "2026-07-02"])
    ends = tuple(clock_end(d,slot) for d in dates for slot in range(48))
    raw = np.repeat([10.,second],48).reshape(-1,1)
    bars = tuple((Candle(CODE, end, first_open if i==0 else raw[i,0],
                         max(raw[i,0],first_open) if i==0 else raw[i,0],
                         min(raw[i,0],first_open) if i==0 else raw[i,0], raw[i,0], 10e6),)
                 for i,end in enumerate(ends))
    days = [Day(d, d-pd.Timedelta(hours=9), {CODE:Rule(.1,t0)}, {CODE:(10. if i==0 else second)},
                corporate if i==1 and corporate else {}) for i,d in enumerate(dates)]
    costs = Execution(commission_bps=0,minimum_commission=0,slippage_bps=0)
    prior = raw.copy()
    return SimpleNamespace(codes=(CODE,),lookup={CODE:0},dates=dates,ends=ends,days=days,bars=bars,
          starts=tuple(end-pd.Timedelta(minutes=5) for end in ends),mark_before=prior,marks=raw,
          inputs=SimpleNamespace(daily=SimpleNamespace(execution=costs)),
          allowed=lambda pool:np.array([True]), age=np.zeros_like(raw), features=np.zeros((96,1,14)),
          market_return=np.zeros(96),breadth=np.zeros(96), interval=lambda bounds:(0,48))


def finish(arena, target=None):
    while arena.i<arena.stop:
        arena.step(target)


def test_first_order_is_invariant_to_next_open_and_timestamp_is_legal():
    a,b = (Arena(fixture(first_open=p),(0,96),model="ma") for p in (10.,10.05))
    np.testing.assert_array_equal(a.observation(),b.observation())
    for env in (a,b):
        env.step([.5],"target")
        finish(env)
        assert audit(env,"base")["sessions"] == 2
    x,y = a.book.orders[1],b.book.orders[1]
    assert x.limit==y.limit and x.qty==y.qty and x.created_at==y.created_at
    assert x.created_at<x.fill_at


def test_t1_sell_waits_across_session_and_account_does_not_reset():
    m=fixture(second=10.75)
    a=Arena(m,(0,96),model="rsi")
    a.step([.5],"target")
    a.step([0],"exit")
    while a.i<48:
        a.step()
    assert all(f["side"]==1 for f in a.book.fills)
    finish(a)
    sell=next(f for f in a.book.fills if f["side"]==-1)
    assert sell["at"].normalize()==m.dates[1]
    assert a.book.cash > a.book.execution.initial_cash
    assert audit(a,"base")["maximum_nav_residual"] < 1e-6


def test_split_and_cash_dividend_redrive_raw_position_and_nav():
    a=Arena(fixture(second=4.95,corporate={CODE:(2.,.10)}),(0,96),model="etf")
    a.step([.5])
    finish(a)
    assert a.holdings[0]==10000 and a.goal[0]==10000
    assert a.nav==pytest.approx(100000)
    assert a.book.actions[0]["credit"]==500
    assert audit(a,"base")["fills"]==1


def test_cash_and_hold_distinct_and_per_asset_target_limit():
    a=Arena(fixture(),(0,96),cap=.25)
    assert a.allocation(0) is None
    np.testing.assert_array_equal(a.allocation(1),[0.])
    a.step()
    np.testing.assert_array_equal(a.allocation(6),[.25])


def test_allocators_do_not_train_on_validation_or_test():
    pytest.importorskip("stable_baselines3")
    from etfquant.autonomous.rl import TradingEnv
    m=fixture()
    cfg={"splits":{"train":["2026-07-01","2026-07-01"]}}
    with pytest.raises(ValueError,match="restricted to training"):
        TradingEnv(m,(48,96),cfg,.5)
