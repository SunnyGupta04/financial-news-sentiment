import os
import time
import warnings

warnings.filterwarnings("ignore")  # hides the harmless yfinance/pandas warnings

import matplotlib
matplotlib.use("Agg")  # save images without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from analysis import align_to_trading_days, fetch_news_long, fetch_prices_long, score

load_dotenv()

CACHE_DIR = "llm_cache"
OUT_DIR = "charts"
SUMMARY_FILE = "stats_summary.csv"
TICKERS = [t.strip().upper() for t in os.getenv("TICKERS", "AAPL,MSFT,NVDA,TSLA,AMZN").split(",")]

# ---- Chart colors ----
VADER_COLOR = "purple"    # VADER line
LLM_COLOR = "orange"      # LLM dots
PRICE_COLOR = "green"     # closing price line
NEGATIVE_COLOR = "red"    # negative sentiment and loss days only


def with_retries(func, *args, attempts=3, wait=5):
    """Call func, and try again if the internet connection drops."""
    for attempt in range(1, attempts + 1):
        try:
            return func(*args)
        except Exception as e:
            if attempt == attempts:
                raise
            print(f"  Network error ({type(e).__name__}). Retrying in {wait} seconds...")
            time.sleep(wait)


def to_label(s):
    if pd.isna(s):
        return None
    return "positive" if s > 0.05 else "negative" if s < -0.05 else "neutral"


def correlate(df, x, y):
    """Return (r, t, n) for two columns, ignoring rows where either is missing."""
    sub = df.dropna(subset=[x, y])
    n = len(sub)
    if n < 3:
        return None, None, n
    r = sub[x].corr(sub[y])
    t = r * np.sqrt((n - 2) / (1 - r**2))
    return round(r, 3), round(t, 2), n


def build_daily(ticker):
    """Rebuild the same daily table the dashboard uses (same functions as app.py)."""
    path = os.path.join(CACHE_DIR, f"llm_scored_{ticker}.csv")
    if not os.path.exists(path):
        return None, None

    llm = pd.read_csv(path).dropna(subset=["llm_score"])
    llm["date"] = pd.to_datetime(llm["datetime"], unit="s").dt.normalize().astype("datetime64[ns]")

    prices = with_retries(fetch_prices_long, ticker)
    news = score(with_retries(fetch_news_long, ticker))

    vader_daily = align_to_trading_days(news, prices).rename(columns={"sentiment": "vader"})
    llm_daily = (
        align_to_trading_days(llm.assign(sentiment=llm["llm_score"]), prices)
        .rename(columns={"sentiment": "llm"})
    )

    merged = vader_daily.merge(llm_daily[["date", "llm"]], on="date", how="left")
    merged = merged.merge(prices, on="date", how="inner")
    return merged, llm


def analyse(ticker):
    merged, llm = build_daily(ticker)
    if merged is None:
        print(f"{ticker}: no LLM cache found. Run llm_sentiment.py first.")
        return None, None

    row = {
        "ticker": ticker,
        "llm_articles": len(llm),
        "llm_avg_score": round(llm["llm_score"].mean(), 3),
        "label_agreement_pct": round(
            (llm["sentiment"].apply(to_label) == llm["llm_score"].apply(to_label)).mean() * 100, 1
        ),
    }

    for col in ["vader", "llm"]:
        for ret, name in [("return_pct", "same_day"), ("next_return_pct", "next_day")]:
            r, t, n = correlate(merged, col, ret)
            row[f"{col}_{name}_r"] = r
            row[f"{col}_{name}_t"] = t
            row[f"{col}_{name}_days"] = n

    return row, merged


def save_chart(ticker, merged):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # ---- Top panel: sentiment ----
    ax1.axhline(0, color="gray", linewidth=0.8)
    ax1.plot(merged["date"], merged["vader"], color=VADER_COLOR, linewidth=2, label="VADER")
    ax1.scatter(merged["date"], merged["llm"], color=LLM_COLOR, s=60, label="LLM", zorder=3)

    # Negative sentiment (below zero) is shown in red, for both methods
    neg_vader = merged[merged["vader"] < 0]
    neg_llm = merged[merged["llm"] < 0]
    ax1.scatter(neg_vader["date"], neg_vader["vader"], color=NEGATIVE_COLOR, s=60,
                zorder=4, label="negative sentiment")
    ax1.scatter(neg_llm["date"], neg_llm["llm"], color=NEGATIVE_COLOR, s=60, zorder=4)

    ax1.set_title(f"{ticker}: sentiment")
    ax1.set_ylabel("sentiment")
    ax1.legend()

    # ---- Bottom panel: closing price ----
    ax2.plot(merged["date"], merged["close"], color=PRICE_COLOR, linewidth=2, label="close")

    # Days where the stock fell (return below zero) are shown in red
    loss_days = merged[merged["return_pct"] < 0]
    ax2.scatter(loss_days["date"], loss_days["close"], color=NEGATIVE_COLOR, s=40,
                zorder=3, label="loss day")

    ax2.set_title(f"{ticker}: closing price")
    ax2.set_ylabel("Close (USD)")
    ax2.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{ticker}_stats.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("  Saved", path)


if __name__ == "__main__":
    rows = []

    for t in TICKERS:
        print(f"\nAnalysing {t}...")
        row, merged = analyse(t)
        if row is None:
            continue
        rows.append(row)
        save_chart(t, merged)

    if not rows:
        raise SystemExit("No tickers analysed. Run llm_sentiment.py first.")

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_FILE, index=False)

    print("\n=== LLM coverage and agreement ===")
    print(summary[["ticker", "llm_articles", "llm_avg_score", "label_agreement_pct"]].to_string(index=False))

    print("\n=== VADER correlations (r = correlation, t = t-stat, days = matched days) ===")
    print(summary[["ticker", "vader_same_day_r", "vader_same_day_t", "vader_same_day_days",
                   "vader_next_day_r", "vader_next_day_t"]].to_string(index=False))

    print("\n=== LLM correlations (few days, indicative only) ===")
    print(summary[["ticker", "llm_same_day_r", "llm_same_day_t", "llm_same_day_days",
                   "llm_next_day_r", "llm_next_day_t"]].to_string(index=False))

    print(f"\nSaved {SUMMARY_FILE} and charts in {OUT_DIR}/")