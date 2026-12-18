"""Streamlit app: forecast a share price, and find out how far to trust it."""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecasting import MODELS, backtest, clean_prices, download_prices, forecast, scoreboard, summary, verdict

INK, BLUE, AMBER, GREY = "#1C2430", "#2457C5", "#C46A00", "#8A94A3"
SAMPLE = Path(__file__).parent / "data" / "sample_aapl.csv"

st.set_page_config(page_title="Stock Forecast Lab", page_icon=":material/monitoring:", layout="wide")
st.title("Stock Forecast Lab")
st.write("Forecast a share price, then see how the same method would have done in the past.")


@st.cache_data(ttl=3600, show_spinner="Getting prices...")
def get_prices(ticker, start, end):
    return download_prices(ticker, start, end)


@st.cache_data(show_spinner="Testing the models on past prices...")
def get_backtest(prices, days, tests):
    return backtest(prices, days, tests)


def line_chart(height):
    figure = go.Figure()
    figure.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                         plot_bgcolor="white", legend=dict(orientation="h", y=1.08, x=0))
    figure.update_yaxes(gridcolor="#E6E9EE", zeroline=False)
    return figure


with st.sidebar:
    source = st.radio("Prices", ["Sample: Apple, 2015 to 2017", "Yahoo Finance", "My own CSV"])
    if source == "Yahoo Finance":
        ticker = st.text_input("Ticker", "MSFT", help="For London shares add .L, for example TSCO.L").strip().upper()
        start = st.date_input("From", date.today() - timedelta(days=3 * 365))
        end = st.date_input("To", date.today())
    elif source == "My own CSV":
        upload = st.file_uploader("CSV with Date and Close columns", type="csv")
    days = st.slider("Days to forecast", 1, 20, 5)
    tests = st.slider("Past dates to test", 10, 60, 30, 5)

try:
    if source == "Yahoo Finance":
        if not ticker or start >= end:
            st.info("Enter a ticker, and a start date before the end date.")
            st.stop()
        prices, name = get_prices(ticker, start, end), ticker
    elif source == "My own CSV":
        if upload is None:
            st.info("Upload a CSV to begin.")
            st.stop()
        prices, name = clean_prices(pd.read_csv(upload)), upload.name
    else:
        prices, name = clean_prices(pd.read_csv(SAMPLE)), "Apple (sample)"
    results = get_backtest(prices, days, tests)
except ValueError as problem:
    st.error(str(problem))
    st.stop()
except Exception:
    st.error("Yahoo Finance didn't respond. Try again in a minute, or use the sample data.")
    st.stop()

table = scoreboard(results)
best = table.index[0]
headline, detail = verdict(table)
st.subheader(headline)
st.write(detail)

numbers = summary(prices)
columns = st.columns(4)
columns[0].metric(f"{name}, last price", f"{prices.iloc[-1]:,.2f}")
columns[1].metric("Return over period", f"{numbers['return']:+.1%}")
columns[2].metric("Yearly volatility", f"{numbers['volatility']:.1%}")
columns[3].metric("Worst fall from a peak", f"{numbers['worst_fall']:.1%}")

forecast_tab, trust_tab = st.tabs(["Forecast", "Can you trust it?"])
with forecast_tab:
    model = st.selectbox("Model", list(MODELS), index=list(MODELS).index(best))
    ahead = forecast(prices, model, days)
    recent = prices.iloc[-120:]
    joined = pd.concat([pd.DataFrame(dict.fromkeys(ahead.columns, prices.iloc[-1]), index=prices.index[-1:]), ahead])
    figure = line_chart(430)
    figure.add_scatter(x=joined.index, y=joined["high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    figure.add_scatter(x=joined.index, y=joined["low"], mode="lines", line=dict(width=0), fill="tonexty",
                       fillcolor="rgba(196,106,0,.2)", name="80% range", hoverinfo="skip")
    figure.add_scatter(x=recent.index, y=recent, mode="lines", line=dict(color=BLUE, width=2), name="Price")
    figure.add_scatter(x=joined.index, y=joined["forecast"], mode="lines", line=dict(color=AMBER, width=2, dash="dot"), name="Forecast")
    st.plotly_chart(figure, width="stretch")
    st.download_button("Download forecast (CSV)", ahead.round(2).rename_axis("date").to_csv(), "forecast.csv", "text/csv")

with trust_tab:
    count = results["from"].nunique()
    st.write(f"Each model forecast {days} trading days from {count} past dates, using only the prices known at the time.")
    st.dataframe(table.rename_axis("Model").rename(columns={
        "average_error": "Average error", "inside_range": "Landed in 80% range", "vs_no_change": "Error vs no change",
    }).style.format({"Average error": "{:.2%}", "Landed in 80% range": "{:.0%}", "Error vs no change": "{:+.1%}"}),
        width="stretch")
    by_day = results.groupby(["model", "ahead"])["error"].mean().unstack("model") * 100
    figure = line_chart(340)
    for label, colour, dash in [("No change", INK, "solid"), ("Average drift", GREY, "dash"),
                                ("ARIMA(1,1,1)", AMBER, "solid"), ("Damped trend", BLUE, "solid")]:
        figure.add_scatter(x=by_day.index, y=by_day[label], name=label, mode="lines+markers",
                           line=dict(color=colour, width=2, dash=dash), hovertemplate="%{y:.2f}%")
    figure.update_xaxes(title="Trading days ahead", dtick=max(1, days // 10))
    figure.update_yaxes(title="Average error (%)", rangemode="tozero")
    st.plotly_chart(figure, width="stretch")

st.caption("This is completely a Academic Coursework and is not financial advice.")
