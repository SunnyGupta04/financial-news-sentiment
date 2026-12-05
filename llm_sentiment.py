import json
import os
import sys

import pandas as pd
from dotenv import load_dotenv
from groq import Groq

from analysis import fetch_news_long, score

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "openai/gpt-oss-120b"
BATCH_SIZE = 10        # smaller batches leave room for the model's reasoning
MAX_ARTICLES = 50     # score only the most recent N articles per ticker (protects free quota)
MAX_TOKENS = 3000      # room for reasoning plus the JSON answer
CACHE_DIR = "llm_cache"  # one CSV per ticker, so results are never overwritten

SYSTEM_PROMPT = """You are a financial analyst. For each numbered news item, decide how it affects
the share price of the company it is about. Return only JSON in this form:
{"items": [{"id": 0, "score": 0.0, "reason": "short reason"}]}
score ranges from -1 (very negative for the stock) to +1 (very positive).
Use 0 if the news is not relevant to the company's stock.
Keep each reason under 15 words."""


def llm_score_batch(texts: list[str]) -> list[dict]:
    numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts))
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_completion_tokens=MAX_TOKENS,
        reasoning_effort="low",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": numbered},
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return data if isinstance(data, list) else data.get("items", [])


def llm_score_news(news: pd.DataFrame) -> pd.DataFrame:
    texts = (news["headline"] + ". " + news["summary"]).tolist()
    llm_scores = [None] * len(texts)
    llm_reasons = [None] * len(texts)

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        items = None
        last_error = None
        for attempt in range(2):                    # retry once if the answer is malformed
            try:
                items = llm_score_batch(batch)
                break
            except Exception as e:
                last_error = e
        if items is None:
            print(f"  batch starting at {start} failed: {last_error}")
            if "rate_limit" in str(last_error):
                print("  Daily token limit reached. Stopping here; rerun tomorrow.")
                break
            continue
        for item in items:
            try:
                i = int(item["id"])
                if 0 <= i < len(batch):
                    llm_scores[start + i] = max(-1.0, min(1.0, float(item["score"])))
                    llm_reasons[start + i] = str(item.get("reason", ""))
            except (KeyError, TypeError, ValueError):
                continue
        print(f"  scored {min(start + BATCH_SIZE, len(texts))}/{len(texts)}")

    news = news.copy()
    news["llm_score"] = llm_scores
    news["llm_reason"] = llm_reasons
    return news


def to_label(s: float) -> str:
    return "positive" if s > 0.05 else "negative" if s < -0.05 else "neutral"


def cache_path(ticker: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"llm_scored_{ticker}.csv")


if __name__ == "__main__":
    tickers = sys.argv[1:] or os.getenv("TICKERS", "AAPL").split(",")
    for t in tickers:
        t = t.strip().upper()
        path = cache_path(t)

        # Skip tickers that already have results, so no quota is wasted
        if os.path.exists(path):
            print(f"{t}: already scored, using {path}")
            continue

        print(f"Scoring {t}...")
        raw = fetch_news_long(t)
        if raw.empty:
            print(f"  {t}: no news fetched, skipping (Finnhub may be timing out)")
            continue
        news = score(raw)
        news = news.sort_values("datetime", ascending=False).head(MAX_ARTICLES).reset_index(drop=True)
        news = llm_score_news(news)
        news["ticker"] = t

        valid = news.dropna(subset=["llm_score"])
        if valid.empty:
            print(f"  {t}: no LLM scores were returned, not saving")
            continue
        agree = (valid["llm_score"].apply(to_label) == valid["sentiment"].apply(to_label)).mean()
        print(f"  {t}: LLM average {valid['llm_score'].mean():+.3f}, "
              f"agreement with VADER {agree:.0%}")

        # Save only if at least one score came back, so partial runs stay usable
        news.to_csv(path, index=False)
        print(f"  Saved {path}")

print("Done.")