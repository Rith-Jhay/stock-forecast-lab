import numpy as np
import pandas as pd
import pytest

from forecasting import MODELS, backtest, clean_prices, forecast, scoreboard, summary, verdict


@pytest.fixture
def prices():
    steps = np.random.default_rng(0).normal(0.0003, 0.015, 260)
    return pd.Series(100 * np.exp(np.cumsum(steps)), index=pd.bdate_range("2024-01-01", periods=260))


def test_clean_prices_sorts_and_drops_bad_rows():
    frame = pd.DataFrame({"date": ["2024-01-03", "2024-01-02", "oops", "2024-01-02"], "Close": [3, 1, 9, "2"]})
    assert clean_prices(frame).tolist() == [2, 3]


@pytest.mark.parametrize("frame", [pd.DataFrame({"Date": ["2024-01-01"]}),
                                   pd.DataFrame({"Date": ["2024-01-01"], "Close": [0]})])
def test_clean_prices_rejects_unusable_files(frame):
    with pytest.raises(ValueError):
        clean_prices(frame)


@pytest.mark.parametrize("model", MODELS)
def test_forecast_is_ordered_and_on_weekdays(prices, model):
    ahead = forecast(prices, model, 7)
    assert len(ahead) == 7 and ahead.index[0] > prices.index[-1] and ahead.index.dayofweek.max() < 5
    assert (ahead["low"] < ahead["forecast"]).all() and (ahead["forecast"] < ahead["high"]).all()


def test_no_change_forecast_repeats_the_last_price(prices):
    assert forecast(prices, "No change", 3)["forecast"].tolist() == pytest.approx([prices.iloc[-1]] * 3)


def test_backtest_never_sees_the_future(prices):
    """Changing later prices must not change earlier forecasts."""
    before = backtest(prices, 5, 4)
    changed = prices.copy()
    changed.iloc[-5:] *= 2
    after = backtest(changed, 5, 4)
    assert before["forecast"].tolist() == pytest.approx(after["forecast"].tolist())


def test_backtest_windows_do_not_overlap(prices):
    results = backtest(prices, 5, 6)
    one = results[results["model"] == "No change"]
    assert len(one) == 30 and results["from"].nunique() == 6


def test_backtest_needs_enough_history(prices):
    with pytest.raises(ValueError):
        backtest(prices.iloc[:50])


def test_scoreboard_compares_with_no_change(prices):
    table = scoreboard(backtest(prices, 5, 5))
    assert table.loc["No change", "vs_no_change"] == 0 and table["average_error"].is_monotonic_increasing


def test_summary():
    result = summary(pd.Series([100.0, 120, 90, 110]))
    assert result["return"] == pytest.approx(0.1) and result["worst_fall"] == pytest.approx(-0.25)


@pytest.mark.parametrize("change,expected", [(-0.0002, "less than 0.1%"), (-0.02, "only 2.0%"), (-0.12, "12% less error")])
def test_verdict_does_not_oversell_small_gains(change, expected):
    table = pd.DataFrame({"vs_no_change": [change, 0.0]}, index=["Damped trend", "No change"])
    headline, detail = verdict(table)
    assert expected in headline + detail
    assert headline.startswith("No model clearly") == (change > -0.05)
