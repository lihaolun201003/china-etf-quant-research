import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from phase2_dividend_accumulation_extrema.extrema import build_signals, evaluate_signals
from phase2_dividend_accumulation_extrema.options import (
    INITIAL_CASH, MULTIPLIER, Scenario, _etf_path, _simulate, adjust_contract, black_scholes,
)


def _market(close):
    index = pd.bdate_range("2020-01-01", periods=len(close))
    frame = pd.DataFrame({"open": close, "high": close + 0.01, "low": close - 0.01, "close": close,
                          "volume": np.linspace(5000, 3000, len(close))}, index=index)
    return frame.join(frame[["open", "high", "low", "close"]].add_prefix("signal_"))


def test_signals_are_invariant_to_truncation_and_changed_future():
    days = np.arange(450)
    market = _market(3.0 + 0.35 * np.sin(days / 11) + 0.002 * days)
    full_signals, full_score = build_signals(market)
    for boundary in (25, 60, 252, 315):
        limited_signals, limited_score = build_signals(market.iloc[:boundary])
        assert_frame_equal(limited_signals, full_signals.iloc[:boundary])
        assert_series_equal(limited_score, full_score.iloc[:boundary])

    changed = market.copy()
    changed.loc[changed.index[260]:, "signal_close"] *= 5
    changed_signals, changed_score = build_signals(changed)
    assert_frame_equal(changed_signals.iloc[:260], full_signals.iloc[:260])
    assert_series_equal(changed_score.iloc[:260], full_score.iloc[:260])
    assert full_score.dropna().between(0, 100).all()


def test_hindsight_labels_are_one_to_one_and_enter_next_session():
    market = _market(np.array([4.0, 3.9, 3.8, 3.7, 3.6, 3.0, 2.9, 3.1, 3.4, 3.6, 3.5,
                               3.4, 3.4, 3.5, 4.0, 4.2, 4.4, 4.5, 4.6, 4.7]))
    flags = pd.DataFrame({"event": False}, index=market.index)
    flags.iloc[[4, 5, 7, 8, 11], 0] = True
    results = evaluate_signals(market, flags, windows=(2,), tolerances=(1, 2))
    assert results.signal_count.tolist() == [3, 3]
    assert results.true_positives.tolist() == [2, 2]
    assert results.false_entry_count.tolist() == [1, 1]
    assert results.recall.tolist() == [1.0, 1.0]
    assert results.forward_5_count.tolist() == [3, 3]
    expected_returns = np.array([3.6 / 3.0, 3.4 / 3.4, 4.4 / 3.4]) - 1
    assert results.iloc[0].forward_5_mean == pytest.approx(expected_returns.mean())


def test_black_scholes_parity_expiry_and_exchange_adjustment_example():
    call = black_scholes(2.361, 2.30, 0.25, 0.22, "call")
    put = black_scholes(2.361, 2.30, 0.25, 0.22, "put")
    assert call - put == pytest.approx(2.361 - 2.30 * np.exp(-0.02 * 0.25))
    assert black_scholes(2.5, 2.3, 0, 0.22, "call") == pytest.approx(0.2)
    assert black_scholes(2.5, 2.3, 0, 0.22, "put") == 0
    strike, multiplier = adjust_contract(2.3, 10_000, 2.361, 0.053)
    assert multiplier == 10_230
    assert strike == pytest.approx(2.248)


def test_model_financing_and_covered_limit():
    opens = np.array([3.0, 3.05, 3.2, 3.4, 3.7, 4.0])
    closes = opens.copy()
    prices = (opens, closes, np.r_[opens[0], closes[:-1]])
    ex_dividend = np.zeros(len(opens))
    vol = np.full(len(opens), 0.25)
    events = np.r_[True, np.zeros(len(opens) - 1, dtype=bool)]
    baseline = _etf_path(opens, closes, 0.80, {})
    common = prices, events, vol, ex_dividend, {}, baseline
    path, details = _simulate(Scenario("covered_call", 5, 1.00, 0.20, 1.0), *common)
    np.testing.assert_allclose(path, baseline[2])
    assert details["contracts_opened"] == 0

    path, details = _simulate(Scenario("covered_call", 5, 1.00, 0.50, 1.0), *common)
    assert details["contracts_opened"] == 1
    assert details["contracts_open_at_end"] == 0
    assert path[-1] < baseline[2][-1]
    assert baseline[0] >= MULTIPLIER

    cash_baseline = _etf_path(opens, closes, 0.0, {})
    path, details = _simulate(Scenario("extrema_call", 5, 0.95, 0.01, 1.0, 1),
                              prices, events, vol, ex_dividend, {}, cash_baseline)
    assert details["contracts_opened"] == 0
    np.testing.assert_allclose(path, INITIAL_CASH)


def test_option_etf_underlay_protects_entitlement_and_does_not_double_count_payment():
    opens = np.array([3.0, 3.0, 2.9, 2.9, 2.9, 2.9])
    prices = (opens, opens, np.r_[opens[0], opens[:-1]])
    records = {1: [(2, 4, 0.10)]}
    baseline = _etf_path(opens, opens, 0.8, records)
    path, details = _simulate(Scenario("covered_call", 5, 1.0, 0.2, 1.0), prices,
                              np.zeros(len(opens), dtype=bool), np.full(len(opens), 0.25),
                              np.array([0, 0, 0.1, 0, 0, 0]), records, baseline)
    assert details["contracts_opened"] == 0
    np.testing.assert_allclose(path, baseline[2])
    np.testing.assert_allclose(path, INITIAL_CASH - baseline[0] * 3 * 0.00015)
