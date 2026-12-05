import os

import pandas as pd
from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from news import fetch_news

load_dotenv()
analyzer = SentimentIntensityAnalyzer()


def label(score: float) -> str:
    if score > 0.05:
        return "positive"
    if score < -0.05:
        return "negative"
    return "neutral"


def score_news(ticker: str, days: int = 7) -> pd.DataFrame:
    df = pd.DataFrame(fetch_news(ticker, days))
    if df.empty:
        return df
    df["text"] = df["headline"] + ". " + df["summary"]
    df["sentiment"] = df["text"].apply(lambda t: analyzer.polarity_scores(t)["compound"])
    df["label"] = df["sentiment"].apply(label)
    return df


if __name__ == "__main__":
    tickers = os.getenv("TICKERS", "AAPL").split(",")
    result = pd.concat([score_news(t.strip()) for t in tickers], ignore_index=True)
    result.to_csv("scored_news.csv", index=False)
    print(result.groupby("ticker")["sentiment"].agg(["count", "mean"]).round(3))
    print("Saved scored_news.csv")