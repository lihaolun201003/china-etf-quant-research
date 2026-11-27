import numpy as np
import pandas as pd
import pytest

from etfquant.data import validate
from etfquant.metrics import block_inference
from etfquant.portfolio import (black_litterman, efficient_frontier, hrp, inverse_volatility,
                                optimize, risk_contributions, risk_parity)
from etfquant.strategies import Context, faber, dual_momentum


def test_quality_quarantines_duplicates_and_ohlc_errors():
    frame = pd.DataFrame({"date": ["2022-01-01", "2022-01-02", "2022-01-02", "2022-01-03"],
                          "open": [10, 10, 10, 11], "close": [10]*4, "high": [10]*4,
                          "low": [9]*4, "volume": [0, 3, 5, 9], "amount": [0, 30, 50, 90]})
    clean, stats = validate(frame)
    assert len(clean) == 1 and clean.volume.iloc[0] == 0
    assert stats["duplicates"] == 2 and stats["bad_price"] == 1


def covariance():
    return pd.DataFrame([[.04, .01, .009], [.01, .02, .002], [.009, .002, .01]],
                        index=list("ABC"), columns=list("ABC"))


def test_true_risk_parity_is_not_inverse_volatility():
    cov = covariance()
    erc = risk_parity(cov)
    rc = risk_contributions(erc, cov)
    assert np.allclose(rc, [1/3]*3, atol=1e-7)
    assert not np.allclose(erc, inverse_volatility(cov))
    assert erc.sum() == pytest.approx(1.)


def test_constrained_frontier_and_hrp():
    cov = covariance()
    mu = pd.Series([.16, .08, .03], index=cov.index)
    frontier = efficient_frontier(mu, cov, cap=.6)
    assert len(frontier) == 20 and frontier.expected_return.is_monotonic_increasing
    for mode in ("min_var", "max_sharpe", "utility"):
        w = optimize(mu, cov, mode=mode, cap=.6)
        assert w.sum() == pytest.approx(1.)
        assert w.max() <= .6000001
    weights, tree = hrp(cov)
    assert weights.sum() == pytest.approx(1.)
    assert tree.shape == (2, 4)


def test_black_litterman_no_view_equilibrium_and_confidence():
    cov = covariance()
    w = pd.Series(1/3, index=cov.index)
    prior, _ = black_litterman(cov, w)
    q = pd.Series({"A": .4})
    low, _ = black_litterman(cov, w, q, confidence=.10)
    high, _ = black_litterman(cov, w, q, confidence=.80)
    assert prior.A < low.A < high.A < q.A


def test_faber_uses_only_complete_calendar_months():
    dates = pd.bdate_range("2022-01-01", "2022-11-17")
    history = pd.DataFrame({"A": np.linspace(1, 2, len(dates)), "B": 1.}, index=dates)
    ctx = Context(pd.Timestamp("2022-11-18"), dates[-1], history, ["A"], "B")
    expected = faber(ctx)
    history.loc["2022-11", "A"] = .01
    pd.testing.assert_series_equal(faber(ctx), expected)
    assert expected.A == 1.


def test_dual_momentum_relative_ranking_and_absolute_defense():
    dates = pd.bdate_range("2023-01-01", periods=30)
    history = pd.DataFrame({"A": np.linspace(1, .8, len(dates)),
                            "B": np.linspace(1, 1.2, len(dates)), "D": 1.}, index=dates)
    ctx = Context(dates[-1] + pd.Timedelta(days=1), dates[-1], history, ["A", "B"], "D")
    assert dual_momentum(ctx, lookback=15).to_dict() == {"B": 1.}
    assert dual_momentum(ctx, lookback=15, top_k=2).to_dict() == {"B": .5, "D": .5}


def test_multiple_testing_adjustment_and_reproducibility():
    active = pd.DataFrame(np.random.default_rng(12).normal(size=(100, 3)))
    first = block_inference(active, block=10, draws=59, seed=3)
    pd.testing.assert_frame_equal(first, block_inference(active, block=10, draws=59, seed=3))
    assert first.p_max_adjusted.ge(first.p_uncorrected).all()
