import os

import matplotlib
matplotlib.use("Agg")  # saves images without opening a window
import matplotlib.pyplot as plt
from dotenv import load_dotenv

from analysis import fetch_news_long, score, fetch_prices_long, align_to_trading_days

load_dotenv()


def plot_ticker(ticker: str) -> None:
    news = score(fetch_news_long(ticker))
    prices = fetch_prices_long(ticker)
    daily = align_to_trading_days(news, prices)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # Top panel: average sentiment per trading day (green = positive, red = negative)
    colors = ["green" if s >= 0 else "red" for s in daily["sentiment"]]
    ax1.bar(daily["date"], daily["sentiment"], color=colors, width=0.8)
    ax1.axhline(0, color="gray", linewidth=0.8)
    ax1.set_ylabel("Sentiment (-1 to +1)")
    ax1.set_title(f"{ticker}: daily news sentiment")

    # Bottom panel: closing price
    ax2.plot(prices["date"], prices["close"], color="blue")
    ax2.set_ylabel("Close (USD)")
    ax2.set_xlabel("Date")
    ax2.set_title(f"{ticker}: closing price")

    fig.autofmt_xdate()
    fig.tight_layout()

    os.makedirs("charts", exist_ok=True)
    path = os.path.join("charts", f"{ticker}_sentiment_vs_price.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("Saved", path)


if __name__ == "__main__":
    for t in os.getenv("TICKERS", "AAPL").split(","):
        plot_ticker(t.strip())