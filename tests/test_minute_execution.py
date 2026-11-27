from dataclasses import replace

import pandas as pd
import pytest

from etfquant.backtest import Execution, Rule
from etfquant.execution.algorithms import Parameters, released, scheduled_fraction
from etfquant.execution.data import Tape, SLOTS
from etfquant.execution.matching import Candle, Matcher
from etfquant.execution.oms import Book, SQLiteCheckpoint
from etfquant.execution.replay import MarketDay, Parent, run_window

DAY = pd.Timestamp("2026-11-27")
OPEN = DAY + pd.Timedelta(hours=9, minutes=30)
DEADLINE = OPEN + pd.Timedelta(hours=1)
CODE = "510300"


def candle(i=1, open=152., low=151., high=153., volume=100_000.):
    return Candle(CODE, OPEN + pd.Timedelta(minutes=5 * i), open, high, low, open, volume)


def account(t0=False, cash=100_000., rate=.01):
    book = Book(Execution(initial_cash=cash, participation=rate))
    book.begin(OPEN, {CODE: Rule(.10, t0)}, {CODE: 152.})
    return book


def submit(book, price, qty=200, side=1, at=OPEN, active=False):
    order = book.new("p", "01", CODE, side, price, qty, active, OPEN, at, DEADLINE)
    return book.submit(order, at)


@pytest.mark.parametrize("mode", ["optimistic", "base", "conservative"])
def test_limit_buy_never_executes_above_limit(mode):
    book = account()
    order = submit(book, 150.)
    Matcher(book, mode).on_bars([candle()])
    assert order.filled == 0


@pytest.mark.parametrize("mode, expected", [("optimistic", 200), ("base", 0), ("conservative", 0)])
def test_touch_and_queue_capacity_are_explicit(mode, expected):
    book = account()
    order = submit(book, 150., 400)
    Matcher(book, mode).on_bars([candle(low=150., volume=40_000)])
    assert order.filled == expected
    assert not book.fills or book.fills[0]["price"] == 150.


def test_gap_improvement_and_partial_volume_conservation():
    book = account()
    first = submit(book, 150., 300)
    second = submit(book, 150., 300)
    m = Matcher(book, "base")
    b = candle(open=149., low=148., high=150., volume=50_000.)
    m.on_bars([b])
    assert first.filled == 300 and second.filled == 0
    assert book.fills[0]["price"] == 149.
    with pytest.raises(ValueError, match="Duplicate"):
        m.on_bars([b])
    assert len(book.fills) == 1


def test_cancel_releases_cash_and_prevents_followup_fill():
    book = account()
    first = submit(book, 150.)
    assert book.frozen_cash == 30_009
    book.finish(first, OPEN)
    assert first.cancelled_at == OPEN and book.frozen_cash == 0
    Matcher(book).on_bars([candle(open=149., low=148.)])
    assert first.status == "cancelled" and first.filled == 0


def test_t1_rejects_sell_t0_inventory_is_frozen():
    for t0 in (False, True):
        book = account(t0)
        buy = submit(book, 150.)
        m = Matcher(book)
        m.on_bars([candle(open=149., low=148.)])
        assert buy.filled == 200
        sell = submit(book, 150., side=-1, at=buy.fill_at)
        assert sell.status == ("pending" if t0 else "rejected")
        if t0:
            assert book.frozen_shares(CODE) == 200
            extra = submit(book, 150., side=-1, qty=100, at=buy.fill_at)
            assert extra.reason == "insufficient_sellable_or_t1"
            m.on_bars([candle(i=2, open=151., low=150.)])
            assert sell.filled == 200
        else:
            assert sell.reason == "insufficient_sellable_or_t1"
            next_day = OPEN + pd.Timedelta(days=3)
            book.begin(next_day, {CODE: Rule(.1, False)}, {CODE: 152.})
            assert book.free_sellable(CODE) == 200


def test_minimum_fee_applied_once_per_child_and_cash_can_never_be_overdrawn():
    book = account(cash=35_000.)
    order = submit(book, 150.)
    assert submit(book, 150., 100).status == "rejected"
    matcher = Matcher(book)
    matcher.on_bars([candle(low=149., volume=17_000)])
    assert order.status == "partial" and order.commission == 5
    matcher.on_bars([candle(i=2, low=149., volume=17_000)])
    assert order.status == "filled" and order.commission == 9
    assert book.cash == 4991
    assert sum(f["commission"] for f in book.fills) == 9 and book.frozen_cash == 0


def test_closed_bar_cannot_fill_order_created_inside_it():
    book = account()
    at = OPEN + pd.Timedelta(minutes=2)
    order = submit(book, 150., at=at)
    m = Matcher(book)
    m.on_bars([candle(low=149.)])
    assert order.filled == 0
    m.on_bars([candle(i=2, low=149.)])
    assert order.fill_at == OPEN + pd.Timedelta(minutes=10)


def test_prices_respect_band_and_invalid_lot_rejects():
    book = account()
    assert submit(book, 168.).reason == "outside_exchange_band"
    assert submit(book, 150., qty=157).reason == "board_lot"
    order = submit(book, 167.2, active=True)
    Matcher(book).on_bars([candle(open=167.2, low=167.2, high=167.2)])
    assert order.filled == 0


def test_expiry_blocks_future_fills_and_releases_reservation():
    book = account()
    expiry = OPEN + pd.Timedelta(minutes=5)
    o = book.new("p", "01", CODE, 1, 150., 100, False, OPEN, OPEN, expiry)
    book.submit(o, OPEN)
    m = Matcher(book)
    m.on_bars([candle()])
    assert o.status == "expired" and book.frozen_cash == 0
    m.on_bars([candle(i=2, low=148.)])
    assert not book.fills


def test_checkpoint_resumes_active_order_and_duplicate_boundary(tmp_path):
    book = account()
    o = submit(book, 150.)
    first = candle(low=149., volume=17_000)
    Matcher(book).on_bars([first])
    checkpoint = SQLiteCheckpoint(tmp_path / "oms.sqlite")
    checkpoint.save("account", book)
    restored = checkpoint.load("account")
    assert restored.frozen_cash == book.frozen_cash and restored.cash == book.cash
    with pytest.raises(ValueError, match="Duplicate"):
        Matcher(restored).on_bars([first])
    Matcher(restored).on_bars([candle(i=2, low=149., volume=17_000)])
    assert restored.orders[o.order_id].status == "filled"
    assert restored.orders[o.order_id].commission == 9


def test_twap_vwap_pov_and_ac_schedules_are_distinct():
    p = Parameters(window=4, ac_kappa=.4, pov_rate=.01)
    assert scheduled_fraction("02", 0, p) == .25
    assert scheduled_fraction("03", 0, p, [7, 1, 1, 1]) == .7
    assert scheduled_fraction("05", 0, p) > .25
    assert scheduled_fraction("05", 0, replace(p, ac_kappa=0)) == .25
    assert released("04", 500, 0, 0, 0, p, 100) == 0
    assert released("04", 500, 0, 1, 22_000, p, 100) == 200


def tape_for(frames):
    points = []
    for day, close, volume in frames:
        for slot in SLOTS:
            stamp = day + pd.Timedelta(minutes=slot)
            points.append(dict(code=CODE, date=day, slot=slot, end=stamp,
                               open=close, high=close + 1, low=close - 1,
                               close=close, volume=volume, amount=None))
    return Tape(pd.DataFrame(points))


def test_vwap_profile_is_unchanged_by_today_or_future_volume():
    prior = DAY - pd.Timedelta(days=1)
    future = DAY + pd.Timedelta(days=3)
    initial = tape_for([(prior, 152, 20_000), (DAY, 152, 30_000)])
    altered = tape_for([(prior, 152, 20_000), (DAY, 152, 1), (future, 152, 300_000)])
    assert (initial.curve(DAY, CODE, 10) == altered.curve(DAY, CODE, 10)).all()


def test_pov_cannot_use_current_bar_volume_and_first_quote_ignores_current_candle():
    first = tape_for([(DAY, 152, 20_000)])
    second = tape_for([(DAY, 151, 50_000)])
    options = Parameters(window=3)
    info = MarketDay(DAY, {CODE: Rule(.10, False)}, {CODE: 152.}, {}, {CODE: 151.})
    for tape in (first, second):
        book = account()
        p = Parent("01_20261127_510300", CODE, 1, 300, 152., OPEN, OPEN, last=152.)
        run_window(tape, info, book, [p], "04", options, "base")
        assert min(o.submitted_at for o in book.orders.values()) == OPEN + pd.Timedelta(minutes=5)
    book = account()
    p = Parent("01_20261127_510300", CODE, 1, 300, 152., OPEN, OPEN, last=152.)
    run_window(second, info, book, [p], "06", options, "base")
    assert book.orders[1].limit == 151.894
