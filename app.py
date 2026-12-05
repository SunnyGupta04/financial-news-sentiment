import os

import altair as alt
import pandas as pd
import streamlit as st

from analysis import align_to_trading_days, fetch_news_long, fetch_prices_long, score

CACHE_DIR = "llm_cache"
TICKERS = [t.strip().upper() for t in os.getenv("TICKERS", "AAPL,MSFT,NVDA,TSLA,AMZN").split(",")]

# ---- Chart colors ----
VADER_COLOR = "purple"
LLM_COLOR = "orange"
PRICE_COLOR = "green"
NEGATIVE_COLOR = "red"

st.set_page_config(page_title="Financial News Sentiment Analyzer", layout="wide")
st.title("Financial News Sentiment Analyzer")
st.caption("News from Finnhub, sentiment from VADER and an LLM (gpt-oss-120b via Groq), and daily stock prices from Yahoo Finance.")


@st.cache_data
def load_llm(ticker: str):
    path = os.path.join(CACHE_DIR, f"llm_scored_{ticker}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["datetime"], unit="s").dt.normalize().astype("datetime64[ns]")
    return df


@st.cache_data(show_spinner="Loading news and prices (first load takes about 30 seconds)...")
def load_daily(ticker: str):
    llm = load_llm(ticker)
    if llm is None:
        return None, None

    prices = fetch_prices_long(ticker)
    raw = fetch_news_long(ticker)
    if raw.empty:
        return "no_news", None

    full = score(raw)
    vader_daily = align_to_trading_days(full, prices).rename(columns={"sentiment": "vader"})
    llm_daily = (
        align_to_trading_days(llm.assign(sentiment=llm["llm_score"]).dropna(subset=["llm_score"]), prices)
        .rename(columns={"sentiment": "llm"})
    )
    merged = vader_daily.merge(llm_daily[["date", "llm"]], on="date", how="left")
    merged = merged.merge(prices, on="date", how="inner")
    return merged, prices


def correlations(merged: pd.DataFrame) -> dict:
    out = {}
    for col in ("vader", "llm"):
        sub = merged.dropna(subset=[col, "return_pct"])
        out[f"{col}_same_day"] = round(sub[col].corr(sub["return_pct"]), 3) if len(sub) > 2 else None
        sub = merged.dropna(subset=[col, "next_return_pct"])
        out[f"{col}_next_day"] = round(sub[col].corr(sub["next_return_pct"]), 3) if len(sub) > 2 else None
    return out


def sentiment_chart(merged: pd.DataFrame, ticker: str) -> alt.LayerChart:
    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="gray").encode(y="y:Q")

    vader_line = (
        alt.Chart(merged.dropna(subset=["vader"]))
        .mark_line(color=VADER_COLOR, strokeWidth=2)
        .encode(x=alt.X("date:T", title="Date"), y=alt.Y("vader:Q", title="Sentiment"))
    )
    llm_points = (
        alt.Chart(merged.dropna(subset=["llm"]))
        .mark_point(color=LLM_COLOR, filled=True, size=90)
        .encode(x="date:T", y="llm:Q", tooltip=["date:T", "llm:Q"])
    )
    neg_vader = (
        alt.Chart(merged[merged["vader"] < 0])
        .mark_point(color=NEGATIVE_COLOR, filled=True, size=60)
        .encode(x="date:T", y="vader:Q")
    )
    neg_llm = (
        alt.Chart(merged[merged["llm"] < 0])
        .mark_point(color=NEGATIVE_COLOR, filled=True, size=90)
        .encode(x="date:T", y="llm:Q")
    )
    return alt.layer(zero_line, vader_line, llm_points, neg_vader, neg_llm).properties(
        height=300, title=f"{ticker}: sentiment (purple = VADER, orange = LLM, red = negative)"
    )


def price_chart(merged: pd.DataFrame, ticker: str) -> alt.LayerChart:
    price_line = (
        alt.Chart(merged)
        .mark_line(color=PRICE_COLOR, strokeWidth=2)
        .encode(x=alt.X("date:T", title="Date"),
                y=alt.Y("close:Q", title="Close (USD)", scale=alt.Scale(zero=False)))
    )
    loss_points = (
        alt.Chart(merged[merged["return_pct"] < 0])
        .mark_point(color=NEGATIVE_COLOR, filled=True, size=60)
        .encode(x="date:T", y="close:Q", tooltip=["date:T", "close:Q", "return_pct:Q"])
    )
    return alt.layer(price_line, loss_points).properties(
        height=250, title=f"{ticker}: closing price (red = loss day)"
    )


ticker = st.sidebar.selectbox("Ticker", TICKERS)
merged, prices = load_daily(ticker)

if merged is None:
    st.warning(f"No LLM results for {ticker} yet. Check that the llm_cache folder is in the repository.")
    st.stop()

if isinstance(merged, str) and merged == "no_news":
    st.error(
        "Finnhub returned no news for this ticker. Check that FINNHUB_API_KEY is correct in the "
        "app's Secrets, or wait a few minutes if the free limit was reached. Then use Reboot app."
    )
    st.stop()

if merged.empty:
    st.warning(f"No matching trading days for {ticker}.")
    st.stop()

stats = correlations(merged)

c1, c2, c3, c4 = st.columns(4)
c1.metric("VADER same-day correlation", stats["vader_same_day"] if stats["vader_same_day"] is not None else "n/a")
c2.metric("LLM same-day correlation", stats["llm_same_day"] if stats["llm_same_day"] is not None else "n/a")
c3.metric("VADER next-day correlation", stats["vader_next_day"] if stats["vader_next_day"] is not None else "n/a")
c4.metric("LLM next-day correlation", stats["llm_next_day"] if stats["llm_next_day"] is not None else "n/a")
st.caption("Correlations are based on small samples (a few dozen trading days). Treat them as indicative, not conclusive. "
           "VADER uses the full 90-day news; the LLM covers only the most recent 50 articles per ticker.")

st.subheader(f"{ticker}: sentiment and closing price")
st.altair_chart(sentiment_chart(merged, ticker), use_container_width=True)
st.altair_chart(price_chart(merged, ticker), use_container_width=True)

st.subheader("Recent headlines (LLM-scored)")
llm_table = load_llm(ticker)
if llm_table is None:
    st.info(f"No cached LLM results for {ticker}.")
else:
    headlines = llm_table.sort_values("datetime", ascending=False)
    st.dataframe(
        headlines[["date", "headline", "sentiment", "llm_score", "llm_reason"]].head(50),
        use_container_width=True,
        hide_index=True,
    )
