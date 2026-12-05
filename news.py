import os
from datetime import date, timedelta

import finnhub
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("FINNHUB_API_KEY")
client = finnhub.Client(api_key=API_KEY)


def fetch_news(ticker: str, days: int = 7) -> list[dict]:
    """Return the company news for a ticker from the last `days` days."""
    end = date.today()
    start = end - timedelta(days=days)
    articles = client.company_news(ticker, _from=start.isoformat(), to=end.isoformat())
    return [
        {
            "ticker": ticker,
            "headline": a.get("headline", ""),
            "summary": a.get("summary", ""),
            "source": a.get("source", ""),
            "datetime": a.get("datetime"),
        }
        for a in articles
    ]


if __name__ == "__main__":
    tickers = os.getenv("TICKERS", "AAPL").split(",")
    for ticker in tickers:
        ticker = ticker.strip()
        news = fetch_news(ticker, days=7)
        print(f"{ticker}: {len(news)} articles in the last 7 days")
        for item in news[:3]:
            print("  -", item["headline"])