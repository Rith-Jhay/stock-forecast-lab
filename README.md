# Stock Forecast Lab

Forecast a share price, then see how the same method would have done in the past.

**What I found:** on two years of Apple prices, none of the four models clearly beat assuming the price won't change.

| Model | Average error, 5 days ahead | Compared with no change |
|---|---|---|
| No change | 1.57% | |
| ARIMA(1,1,1) | 1.57% | +0.2% |
| Damped trend | 1.58% | +0.5% |
| Average drift | 1.59% | +1.2% |

These figures come from forecasts made on 30 past dates, from the sample data included here. A 1.6% error sounds impressive until you see that doing nothing scores the same, which is why the app always shows that comparison.

![Forecast with an 80% range](docs/forecast.png)

## What it does

- Loads daily prices from Yahoo Finance, your own CSV, or the sample file.
- Shows the return, yearly volatility and worst fall from a peak.
- Forecasts up to 20 trading days with an 80% range.
- Tests every model on past dates, using only the prices known at the time.

![How the models did on past prices](docs/backtest.png)

## How the test works

The app stands at 30 past dates in turn, forecasts the next few days from earlier prices only, then compares each forecast with what happened. The test windows don't overlap. It also counts how often the price landed inside the 80% range: much lower than 80% means the model is overconfident, and much higher means its range is too wide.

The first version of this project, from 2023, forecast with ARIMA and never checked whether it was right.

## Run it

Needs Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `python -m pytest`.

## Limitations

- The results above cover one company over two years. Other shares and periods will differ.
- The models only see past prices, not news or company results.
- Trading costs are not included.
- The sample data comes from [plotly/datasets](https://github.com/plotly/datasets) (MIT).

This is completely a Academic Coursework and is not financial advice.
