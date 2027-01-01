"""Tests for technical indicators, against values worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from quant_utils.indicators import atr, bollinger_bands, ema, macd, rsi, sma, wma

NAN = float("nan")


def series(*values: float) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


def assert_values(actual: pd.Series, *expected: float) -> None:
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-12, atol=1e-12)


def test_sma_is_nan_until_window_is_full():
    assert_values(sma(series(1, 2, 3, 4), 3), NAN, NAN, 2, 3)


def test_ema_is_recursive_and_seeded_with_first_value():
    # multiplier = 2 / (3 + 1) = 0.5
    assert_values(ema(series(1, 2, 3), 3), 1, 1.5, 2.25)


def test_wma_weights_latest_bar_most():
    # (1*1 + 2*2 + 4*3) / 6
    assert_values(wma(series(1, 2, 4), 3), NAN, NAN, 17 / 6)


def test_rsi_known_values():
    # Changes +1, -1, +2: gain/loss ratio is 1 and then 2.
    assert_values(rsi(series(10, 11, 10, 12), 2), NAN, NAN, 50, 200 / 3)


def test_rsi_extremes():
    assert rsi(series(1, 2, 3), 2).iloc[-1] == 100
    assert rsi(series(3, 2, 1), 2).iloc[-1] == 0


def test_rsi_is_nan_when_price_never_moves():
    assert np.isnan(rsi(series(5, 5, 5), 2).iloc[-1])


def test_macd_line_signal_and_histogram():
    line, signal, histogram = macd(series(1, 2, 3), fast=1, slow=3, signal=3)
    assert_values(line, 0, 0.5, 0.75)
    assert_values(signal, 0, 0.25, 0.5)
    assert_values(histogram, 0, 0.25, 0.25)


def test_bollinger_bands_use_sample_standard_deviation():
    # The sample standard deviation of 1, 2, 3 is exactly 1.
    upper, middle, lower = bollinger_bands(series(1, 2, 3), period=3, std_dev=2.0)
    assert_values(upper, NAN, NAN, 4)
    assert_values(middle, NAN, NAN, 2)
    assert_values(lower, NAN, NAN, 0)


def test_atr_uses_each_true_range_case():
    # True ranges: 2 (high - low), 6 (gap up), 7 (gap down).
    result = atr(high=series(10, 15, 12), low=series(8, 13, 7), close=series(9, 14, 8), period=2)
    assert_values(result, NAN, 4, 6.5)


@pytest.mark.parametrize(
    "indicator",
    [
        lambda s: sma(s, 3),
        lambda s: ema(s, 3),
        lambda s: wma(s, 3),
        lambda s: rsi(s, 3),
        lambda s: macd(s, 2, 4, 3)[2],
        lambda s: bollinger_bands(s, 3)[0],
        lambda s: atr(s + 1, s - 1, s, 3),
    ],
    ids=["sma", "ema", "wma", "rsi", "macd", "bollinger", "atr"],
)
def test_no_look_ahead_and_index_preserved(indicator):
    prices = series(10, 11, 9, 12, 13, 11, 14, 15)
    shocked = prices.copy()
    shocked.iloc[-1] = 1000.0
    before, after = indicator(prices), indicator(shocked)
    assert before.index.equals(prices.index)
    pd.testing.assert_series_equal(before.iloc[:-1], after.iloc[:-1])
    assert before.iloc[-1] != after.iloc[-1]
