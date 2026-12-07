import pandas as pd
import pytest

from phase2_dividend_accumulation_extrema.audit import audit_portfolio
from phase2_dividend_accumulation_extrema.engine import (
    GRID,
    PortfolioConfig,
    Replay,
    Session,
    available_profit,
    prepare_market,
    run_portfolio,
)


def market(prices, dates=None, payouts=(), ranges=None, signal_prices=None):
    dates = pd.bdate_range("2024-01-02", periods=len(prices)) if dates is None else pd.DatetimeIndex(dates)
    lows, highs = zip(*ranges) if ranges else (prices, prices)
    frame = pd.DataFrame(dict(open=prices, high=highs, low=lows, close=prices, volume=10_000_000,
                              signal_open=signal_prices or prices,
                              signal_close=signal_prices or prices), index=dates)
    actions = pd.DataFrame(payouts, columns=["published", "record_date", "ex_date", "pay_date", "cash"])
    return frame, prepare_market(frame, actions)


def test_record_ex_payment_and_reinvestment():
    frame, tape = market([1., 1., .9, .9, .9, .9], payouts=[
        ("2024-01-01", "2024-01-03", "2024-01-04", "2024-01-05", .1)
    ], signal_prices=[1.] * 6)
    result = run_portfolio(tape, PortfolioConfig(capital=5000, fee_bps=0, dividend_reinvest=1),
                           details=True)
    daily = result.ledger
    assert list(daily.dividend_accrual) == [0, 0, 500, 0, 0, 0]
    assert list(daily.receivable) == [0, 0, 500, 0, 0, 0]
    assert list(daily.dividend_payment) == [0, 0, 0, 500, 0, 0]
    assert list(daily.shares) == [5000, 5000, 5000, 5000, 5500, 5500]
    assert result.summary["final_asset"] == pytest.approx(5000)
    assert result.summary["reinvest_shares"] == 500
    assert audit_portfolio(result)["max_error"] < 1e-9
    ex_buyer = run_portfolio(tape, PortfolioConfig(capital=5000, fee_bps=0, dividend_reinvest=1),
                             start=frame.index[2], details=True)
    assert ex_buyer.summary["dividends"] == 0


def test_dividend_low_trigger_uses_prior_day_and_keeps_fraction():
    frame, tape = market([1., 1., .9, .9, .9, .9], payouts=[
        ("2024-01-01", "2024-01-03", "2024-01-04", "2024-01-05", .1)
    ], signal_prices=[1.] * 6)
    signal = pd.Series([False, False, False, False, True, False], index=frame.index)
    result = run_portfolio(tape, PortfolioConfig(capital=5000, fee_bps=0, dividend_reinvest=.5,
                                                 dividend_low_only=True), trigger=signal, details=True)
    assert result.ledger.shares.tolist() == [5000, 5000, 5000, 5000, 5000, 5200]
    assert result.summary["final_cash"] == pytest.approx(320)
    assert audit_portfolio(result)["max_error"] < 1e-9


def test_explicit_ex_date_reference_is_already_adjusted():
    start_dates = pd.bdate_range("2024-01-04", periods=3)
    frame, _ = market([.9, .91, .92], start_dates)
    frame["reference"] = [.9, .9, .91]
    dividends = pd.DataFrame([dict(record_date=start_dates[0] - pd.Timedelta(days=1),
                                   ex_date=start_dates[0], pay_date=start_dates[1], cash=.1)])
    tape = prepare_market(frame, dividends)
    result = run_portfolio(tape, PortfolioConfig(capital=5000), details=True)
    assert result.ledger.previous_reference.iloc[0] == .9
    assert result.ledger.upper.iloc[0] == .99
    assert result.ledger.shares.iloc[0] > 0
    assert result.summary["dividends"] == 0


def test_grid_routes_only_net_realization_and_waits_before_buying_long():
    _, tape = market([1., 1.08, 1.16, 1.24])
    result = run_portfolio(tape, PortfolioConfig(allocation=(1., 0., 0.),
                                                 fee_bps=1.5, profit_fraction=1), details=True)
    sells = result.trades.query("side == -1")
    assert len(sells) == 3
    assert (sells.net_realized < sells.gross).all()
    assert result.transfers.cash.sum() == pytest.approx(sells.net_realized.sum())
    long = result.trades.query("account == 'long'").iloc[0]
    assert long.date > sells.date.iloc[0]
    assert long.reason == "from_grid"
    assert audit_portfolio(result)["max_error"] < 1e-8
    assert available_profit(700, 500, .5) == 0
    assert available_profit(1200, 500, .5) == 100
    assert available_profit(-600, 0, 1) == 0


def test_grid_skips_ambiguous_bar_and_never_executes_too_expensive_bid():
    _, tape = market([2., 2., 1.98], ranges=[(2., 2.), (1.95, 2.05), (1.95, 2.)])
    result = run_portfolio(tape, PortfolioConfig(allocation=(1., 0., 0.), slippage_ticks=2,
                                                 grid_match="range_skip"), details=True)
    assert result.summary["ambiguous_grid_sessions"] == 1
    assert len(result.trades) == 2
    buy = result.trades.iloc[-1]
    assert buy.price <= buy.limit
    assert buy.price >= buy.reference
    assert audit_portfolio(result)["max_error"] < 1e-8


def test_bottom_single_entry_and_settled_share_transfer():
    frame, tape = market([2., 2.01, 2.07, 2.15, 2.18, 2.19, 2.20, 2.20])
    trigger = pd.Series(True, index=frame.index)
    result = run_portfolio(tape, PortfolioConfig(capital=5000, fee_bps=0, allocation=(0., 0., 1.),
                                                 bottom_model="D5", bottom_exit="position_transfer",
                                                 exit_value=.05), trigger=trigger, details=True)
    assert result.summary["bottom_entries"] == 1
    assert result.summary["bottom_position_shares"] > 0
    assert result.summary["bottom_shares"] == 0
    assert result.summary["bottom_realized"] == 0
    assert result.summary["long_asset"] > 0
    assert result.summary["external_contributions"] == 0
    assert result.trades.iloc[0].date == frame.index[1]
    assert result.transfers.iloc[0].date > result.trades.iloc[0].date
    assert audit_portfolio(result)["max_error"] < 1e-9


def test_board_lot_t1_and_cash_limits():
    frame, tape = market([1., 1.])
    day = Session(0, 0, frame.index[0], None, 1., 1., 1., 1.,
                  1., 1., 1., 1., .9, 1.1, True, 1_000)
    replay = Replay(tape, PortfolioConfig(capital=500, allocation=(1., 0., 0.), min_fee=5),
                    frame.index[0], details=True)
    assert replay.fill(day, GRID, 1, "test")[0] == 400
    assert replay.fill(day, GRID, -1, "test")[0] == 0
    assert replay.grid.cash == pytest.approx(95)
    replay.grid.unsettled = 0
    assert replay.fill(day, GRID, -1, "next")[0] == 400
    assert replay.grid.realized == pytest.approx(-10)


def test_equal_initial_instalments_and_external_contributions():
    _, tape = market([1., 1., 1., 1., 1., 1.],
                     dates=["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-29",
                            "2024-03-01", "2024-03-04"])
    result = run_portfolio(tape, PortfolioConfig(capital=3000, monthly=1000, fee_bps=0, dca_months=3),
                           details=True)
    assert [1000, 1000, 3000, 3000, 5000, 5000] == result.ledger.shares.tolist()
    assert [0, 0, 1000, 0, 1000, 0] == result.ledger.external_flow.tolist()
    assert result.summary["invested_capital"] == 5000
    assert result.summary["total_return"] == pytest.approx(0)
    assert result.summary["xirr"] == pytest.approx(0, abs=1e-10)
    assert audit_portfolio(result)["max_error"] < 1e-9
    result.ledger.loc[0, "long_cash"] += 1.
    with pytest.raises(ArithmeticError, match="Independent reconciliation"):
        audit_portfolio(result)
