import numpy as np
import pandas as pd
import pytest

from .data_audit import exhibits
from .market import PRICES, SAMPLE_END, load_dividends, load_market, signal_prices


def test_distribution_removes_mechanical_ex_gap_without_changing_history():
    quotes = pd.DataFrame([[10., 10., 10., 10.], [9., 10., 8., 9.], [10., 10., 10., 10.]],
                          columns=PRICES)
    distributions = pd.Series([0., 1., 0.])
    prefix = signal_prices(quotes.iloc[:2], distributions.iloc[:2])
    result = signal_prices(quotes, distributions)
    pd.testing.assert_frame_equal(prefix, result.iloc[:2])
    assert result.signal_open.iloc[1] == pytest.approx(10.)
    assert result.signal_close.iloc[1] == pytest.approx(10.)
    assert result.signal_high.iloc[1] == pytest.approx(11.)
    assert result.signal_low.iloc[1] == pytest.approx(9.)
    assert result.signal_close.iloc[2] / result.signal_close.iloc[1] == pytest.approx(10 / 9)


def test_frozen_sample_and_announced_post_cutoff_distribution():
    market, events = load_market("510050"), load_dividends("510050")
    assert market.index[-1] == SAMPLE_END
    assert len(market) == 5290
    assert events.cash.sum() == pytest.approx(.849)
    assert events.loc[events.ex_date.le(SAMPLE_END), "cash"].sum() == pytest.approx(.797)
    assert events.iloc[-1].published_date < SAMPLE_END < events.iloc[-1].record_date
    assert np.isnan(market.reference.iloc[0])
    history, annual, coverage = exhibits()
    assert set(coverage.code) == {"510050", "510300"}
    assert len(history) == 33
    outside = history.loc[~history.in_frozen_replay].set_index("code")
    assert list(outside.index) == ["510050"]
    assert outside.at["510050", "ex_close"] == pytest.approx(2.909)
    assert annual.groupby("code").annual_cash_per_share.sum().to_dict() == pytest.approx(
        {"510050": .849, "510300": .880}
    )
