import os
import time
from datetime import date, timedelta

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from news import client

load_dotenv()
analyzer = SentimentIntensityAnalyzer()

TOTAL_DAYS = 90
CHUNK_DAYS = 5


def fetch_news_long(ticker: str) -> pd.DataFrame:
    """Fetch the last TOTAL_DAYS of news in 5-day chunks, retrying on timeouts."""
    end = date.today()
    rows = []
    window_end = end
    while window_end > end - timedelta(days=TOTAL_DAYS):
        window_start = max(window_end - timedelta(days=CHUNK_DAYS), end - timedelta(days=TOTAL_DAYS))
        items = []
        for attempt in range(3):                    # retry up to 3 times on a timeout
            try:
                items = client.company_news(ticker, _from=window_start.isoformat(), to=window_end.isoformat())
                break
            except Exception as e:
                print(f"  Finnhub request failed ({e}), retrying...")
                time.sleep(3)
        rows.extend(items or [])
        window_end = window_start - timedelta(days=1)
        time.sleep(1.1)  # free tier allows 60 calls per minute

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["headline"]).copy()
    df["headline"] = df["headline"].fillna("")
    df["summary"] = df["summary"].fillna("")
    df["date"] = pd.to_datetime(df["datetime"], unit="s").dt.normalize().astype("datetime64[ns]")
    return df


def score(news: pd.DataFrame) -> pd.DataFrame:
    text = news["headline"] + ". " + news["summary"]
    news["sentiment"] = text.apply(lambda t: analyzer.polarity_scores(t)["compound"])
    return news


def fetch_prices_long(ticker: str) -> pd.DataFrame:
    start = date.today() - timedelta(days=TOTAL_DAYS + 10)
    end = date.today() + timedelta(days=1)
    hist = yf.Ticker(ticker).history(start=start.isoformat(), end=end.isoformat())
    prices = hist[["Close"]].reset_index()
    prices["date"] = pd.to_datetime(prices["Date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    prices = prices[["date", "Close"]].rename(columns={"Close": "close"}).sort_values("date").reset_index(drop=True)
    prices["return_pct"] = prices["close"].pct_change() * 100
    prices["next_return_pct"] = prices["return_pct"].shift(-1)
    return prices


def align_to_trading_days(news: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Average sentiment per day, with weekend and holiday news moved to the next trading day."""
    daily = news.groupby("date", as_index=False).agg(sentiment=("sentiment", "mean"), articles=("headline", "size"))
    daily["date"] = pd.to_datetime(daily["date"]).astype("datetime64[ns]")
    daily = daily.sort_values("date")

    trading = prices[["date"]].rename(columns={"date": "trade_date"}).copy()
    trading["trade_date"] = pd.to_datetime(trading["trade_date"]).astype("datetime64[ns]")
    trading = trading.sort_values("trade_date")

    aligned = pd.merge_asof(daily, trading, left_on="date", right_on="trade_date", direction="forward")
    aligned = aligned.dropna(subset=["trade_date"])
    aligned = aligned.groupby("trade_date", as_index=False).agg(sentiment=("sentiment", "mean"), articles=("articles", "sum"))
    return aligned.rename(columns={"trade_date": "date"})


if __name__ == "__main__":
    tickers = os.getenv("TICKERS", "AAPL").split(",")
    for t in tickers:
        t = t.strip()
        news = score(fetch_news_long(t))
        print(f"{t}: {len(news)} articles scored")