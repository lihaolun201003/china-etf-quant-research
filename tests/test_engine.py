import numpy as np
import pandas as pd
import pytest

from etfquant.backtest import Engine, Execution, Position, Universe
from etfquant.data import Market
from etfquant.metrics import daily_returns, drawdown, summarize


def fixture():
    sessions = pd.bdate_range("2024-01-01", periods=40)
    codes = ["510300", "159919", "OTHER"]
    fields = {name: pd.DataFrame(value, index=sessions, columns=codes) for name, value in
              {"open": 10., "close": 10., "volume": 50_000., "liquidity": 500_000.,
               "reference": 10., "return_index": 1., "split": 1., "dividend": 0.}.items()}
    fields["liquidity"]["159919"] = 400_000.
    inst = pd.DataFrame({"risk_group": ["A", "A", "A"], "index_id": ["300", "300", "X"],
                         "limit20_from": ["", "2024-01-01", ""], "t0_from": ["", "2024-01-01", ""]},
                        index=codes)
    return Market(sessions, fields, inst, {})


def engine(market, **options):
    return Engine(market, Execution(**{
        "initial_cash": 10_000., "commission_bps": 0., "slippage_bps": 0.,
        "minimum_commission": 0., "participation": 1., **options}), Universe(3, 100., 20))


def test_close_signal_executes_only_after_asof_and_future_changes_do_not_alter_previous_fills():
    market = fixture()
    dates = market.sessions
    first = dates[21]

    def allocator(ctx):
        assert ctx.history.index[-1] == ctx.asof < ctx.date
        assert not ctx.history.index.isin(dates[24:]).any() or ctx.date > dates[24]
        return pd.Series({"510300": 1.}) if ctx.history.at[ctx.asof, "510300"] > 1 else pd.Series(dtype=float)

    market.fields["return_index"].loc[first, "510300"] = 2
    baseline = engine(market).run("01", "A", first, dates[24], "D", custom_signal=allocator)
    trade = baseline.trades.iloc[0]
    assert trade.signal_date == first
    assert trade.date == dates[22]
    for name in ("open", "close", "return_index", "volume", "liquidity"):
        market.fields[name].loc[dates[25]:] *= 100
    rerun = engine(market).run("01", "A", first, dates[24], "D", custom_signal=allocator)
    pd.testing.assert_frame_equal(baseline.trades, rerun.trades)
    pd.testing.assert_series_equal(baseline.nav, rerun.nav)


def test_listing_and_duplicate_tracking_index_use_prior_observations():
    market = fixture()
    dates = market.sessions
    market.fields["close"].loc[:dates[25], "OTHER"] = np.nan
    market.fields["liquidity"]["159919"] = 20_000.
    market.fields["liquidity"].loc[dates[23]:, "159919"] = 10_000_000.
    sim = engine(market)
    assert sim.context(23, "A", "01").eligible == ["510300"]
    assert sim.context(27, "A", "01").eligible == ["510300"]
    assert "OTHER" in sim.context(29, "A", "01").eligible


def test_open_limits_suspension_retry_prior_liquidity_and_min_commission():
    market = fixture()
    d1, d2, d3, d4 = market.sessions[21:25]
    market.fields["open"].loc[d1, "510300"] = 11.
    market.fields["open"].loc[d2, "510300"] = np.nan
    market.fields["volume"].loc[d3, "510300"] = 30.
    sim = engine(market, participation=.01, minimum_commission=5., slippage_bps=10.)
    result = sim.run("00", "A", d1, d4, "M")
    assert result.orders.reason.iloc[:2].tolist() == ["limit_at_open", "missing_open"]
    first = result.trades.iloc[0]
    assert first.date == d3 and first.signal_date == market.sessions[20]
    assert first.shares == 500 and first.commission == 5
    assert first.slippage == pytest.approx(5)
    assert result.cash.min() >= 0.


def test_cash_split_and_dividend_preserve_nav_then_price_pnl():
    market = fixture()
    first, action, last = market.sessions[21:24]
    market.fields["split"].loc[action, "510300"] = 2.
    market.fields["dividend"].loc[action, "510300"] = 1.
    market.fields["open"].loc[action, "510300"] = 4.5
    market.fields["reference"].loc[action, "510300"] = 4.5
    market.fields["close"].loc[action, "510300"] = 4.5
    market.fields["close"].loc[last, "510300"] = 5.
    result = engine(market).run("00", "A", first, last)
    assert result.nav.tolist() == [10_000., 10_000., 11_000.]
    assert result.dividends.cash_credit.iloc[0] == 1_000.
    assert result.cash.iloc[-1] == 1_000.
    assert result.weights.iloc[-1]["510300"] == pytest.approx(10 / 11)
    assert summarize(result)["cumulative"] == pytest.approx(.1)


def test_trading_rule_effective_dates_and_inventory():
    market = fixture()
    sim = engine(market)
    day = market.sessions[1]
    assert sim.rule("510300", day).limit == .10
    assert sim.rule("159919", day).limit == .20
    pos = Position(100.)
    pos.buy(300., day)
    assert pos.sellable(day, sim.rule("510300", day).t0) == 100.
    assert pos.sellable(day, sim.rule("159919", day).t0) == 400.
    assert pos.sellable(market.sessions[2], False) == 400.


def test_initial_mark_is_used_for_drawdown_and_cost():
    market = fixture()
    first = market.sessions[21]
    sim = engine(market, minimum_commission=5., slippage_bps=5.)
    result = sim.run("00", "A", first, first)
    assert result.nav.iloc[0] == pytest.approx(9990.5)
    assert daily_returns(result).iloc[0] == pytest.approx(-.00095)
    assert drawdown(result).iloc[0] == pytest.approx(-.00095)
    assert summarize(result)["cost"] == pytest.approx(9.5)


def test_custom_strategy_rejects_asset_outside_historical_set():
    market = fixture()
    first = market.sessions[21]
    with pytest.raises(ValueError, match="outside"):
        engine(market).run("01", "A", first, first,
                          custom_signal=lambda ctx: pd.Series({"not-listed": 1.}))


def test_limit_open_down_blocks_sale_and_missing_price_uses_last_mark():
    market = fixture()
    first, down, halted, later = market.sessions[21:25]
    market.fields["open"].loc[down, "510300"] = 9.
    market.fields["close"].loc[down, "510300"] = 9.
    market.fields["open"].loc[halted, "510300"] = np.nan
    market.fields["close"].loc[halted, "510300"] = np.nan
    result = engine(market).run("01", "A", first, later, "D", custom_signal=lambda ctx:
                               pd.Series({"510300": 1.}) if ctx.date == first else pd.Series(dtype=float))
    assert result.nav.loc[halted] == 9000
    assert result.trades.query("side == 'sell'").date.iloc[0] == later
