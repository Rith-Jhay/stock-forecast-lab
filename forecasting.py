"""Price data, forecasting models and an honest way to compare them."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import Holt

Z80 = 1.2816  # 80% of a normal distribution lies within this many standard deviations


def clean_prices(frame):
    """Turn a table with date and close columns into a sorted price series."""
    names = {str(c).strip().lower(): c for c in frame.columns}
    date = names.get("date")
    close = next((names[c] for c in ("adj close", "adjusted", "close", "price") if c in names), None)
    if date is None or close is None:
        raise ValueError("The file needs a Date column and a Close column.")
    prices = pd.Series(pd.to_numeric(frame[close], errors="coerce").to_numpy(float),
                       index=pd.to_datetime(frame[date], errors="coerce"), name="Close")
    prices = prices[prices.index.notna() & prices.notna()].sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    if (prices <= 0).any():
        raise ValueError("Prices must be greater than zero.")
    return prices


def download_prices(ticker, start, end):
    """Daily closes from Yahoo Finance, adjusted for splits and dividends."""
    import yfinance as yf

    data = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    if data.empty:
        raise ValueError(f"No prices found for {ticker}. Check the symbol and dates.")
    data.index = data.index.tz_localize(None)
    return clean_prices(data.rename_axis("Date").reset_index())


# Every model takes log prices and returns (mean, standard deviation) for each future day.

def naive(y, days):
    """Tomorrow's price is today's price."""
    sd = np.diff(y).std(ddof=1) * np.sqrt(np.arange(1, days + 1))
    return np.full(days, y[-1]), sd


def drift(y, days):
    """Carry on at the average pace so far."""
    steps = np.arange(1, days + 1)
    return y[-1] + np.diff(y).mean() * steps, np.diff(y).std(ddof=1) * np.sqrt(steps)


def arima(y, days):
    """ARIMA(1,1,1), the model used in the first version of this project."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ARIMA(y, order=(1, 1, 1)).fit().get_forecast(days)
    return np.asarray(result.predicted_mean), np.asarray(result.se_mean)


def damped_trend(y, days):
    """Exponential smoothing with a trend that fades out."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = Holt(y, damped_trend=True, initialization_method="estimated").fit()
    residual = np.std(y - fit.fittedvalues, ddof=1)
    return np.asarray(fit.forecast(days)), residual * np.sqrt(np.arange(1, days + 1))


MODELS = {"No change": naive, "Average drift": drift, "ARIMA(1,1,1)": arima, "Damped trend": damped_trend}


def forecast(prices, model, days):
    """Forecast future trading days with an 80% range."""
    mean, sd = MODELS[model](np.log(prices.to_numpy()), days)
    dates = pd.bdate_range(prices.index[-1] + pd.Timedelta(days=1), periods=days)
    return pd.DataFrame({"forecast": np.exp(mean), "low": np.exp(mean - Z80 * sd),
                         "high": np.exp(mean + Z80 * sd)}, index=dates)


def backtest(prices, days=5, tests=30, min_history=120):
    """Replay history: forecast from many past dates using only earlier prices.

    Returns one row per model, test and day ahead. Test windows do not overlap.
    """
    y = np.log(prices.to_numpy())
    cutoffs = [len(y) - days * i for i in range(tests, 0, -1) if len(y) - days * i >= min_history]
    if not cutoffs:
        raise ValueError(f"At least {min_history + days} days of prices are needed.")
    rows = []
    for cutoff in cutoffs:
        actual = prices.to_numpy()[cutoff:cutoff + days]
        for name, model in MODELS.items():
            mean, sd = model(y[:cutoff], days)
            guess, low, high = np.exp(mean), np.exp(mean - Z80 * sd), np.exp(mean + Z80 * sd)
            for i in range(days):
                rows.append({"model": name, "from": prices.index[cutoff - 1], "ahead": i + 1, "actual": actual[i],
                             "forecast": guess[i], "error": abs(guess[i] - actual[i]) / actual[i],
                             "inside": low[i] <= actual[i] <= high[i],
                             "start": prices.iloc[cutoff - 1]})
    return pd.DataFrame(rows)


def scoreboard(results):
    """Summarise a backtest, with 'no change' as the bar to beat."""
    groups = results.groupby("model", sort=False)
    table = pd.DataFrame({"average_error": groups["error"].mean(), "inside_range": groups["inside"].mean()})
    table["vs_no_change"] = table["average_error"] / table.loc["No change", "average_error"] - 1
    return table.sort_values("average_error")


def verdict(table, clear_gain=0.05):
    """Say in words whether any model clearly beat assuming no change."""
    best, gain = table.index[0], -table["vs_no_change"].iloc[0]
    if gain >= clear_gain:
        return f"{best} beat assuming no change, with {gain:.0%} less error", \
            "That is on past prices only. Try other dates and shares before trusting it."
    headline = "No model clearly beat assuming the price won't change"
    if best == "No change":
        return headline, "Every model had at least as much error as simply repeating the last price."
    size = f"only {gain:.1%}" if gain >= 0.001 else "less than 0.1%"
    return headline, f"{best} came closest, but its error was {size} lower, which could easily be luck."


def summary(prices):
    """Return, yearly volatility and worst fall from a peak."""
    daily = prices.pct_change().dropna()
    return {"return": prices.iloc[-1] / prices.iloc[0] - 1, "volatility": daily.std() * np.sqrt(252),
            "worst_fall": (prices / prices.cummax() - 1).min()}
