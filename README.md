# GenAI-Powered Financial News Sentiment Analyzer

## 1. Problem Statement

Investors and analysts struggle to keep up with real-time financial news and to judge how it may affect stock prices. Traditional sentiment tracking is slow and narrow. This project uses Natural Language Processing (NLP) and a Large Language Model (LLM) to extract, score, and visualize market sentiment from company news, and tests whether that sentiment moves with stock prices.

## 2. Objectives

- Fetch company news in near real time from the Finnhub API.
- Score each article's sentiment (positive, neutral, negative) with VADER and with an LLM.
- Visualize sentiment trends alongside closing prices.
- Measure the correlation between sentiment and stock returns, same day and next day.
- Present the results in an interactive Streamlit dashboard.

## 3. Data Sources

| Data | Source | Notes |
|---|---|---|
| Company news | Finnhub `company_news` API | 90 days, fetched in 5-day windows to stay within the free-tier limit |
| Closing prices | Yahoo Finance (`yfinance`) | No API key required |

Tickers analysed: **AAPL, MSFT, NVDA, TSLA, AMZN**.

## 4. Methodology

1. **Fetch.** `news.py` and `analysis.py` pull 90 days of news per ticker from Finnhub, de-duplicated by headline.
2. **Score with VADER.** Each article's headline and summary are scored with VADER. The compound score runs from -1 to +1. Labels use the standard thresholds: above 0.05 is positive, below -0.05 is negative, and anything between is neutral.
3. **Score with an LLM.** `llm_sentiment.py` sends the most recent 50 articles per ticker to the `openai/gpt-oss-120b` model, served through Groq. The model judges how each story is likely to affect the company's stock, and returns a score and a short reason in JSON. Batches of 10 articles are used, with results cached per ticker in `llm_cache/`.
4. **Align with trading days.** Daily sentiment is averaged per calendar day. News published on weekends or holidays is assigned to the next trading day.
5. **Measure impact.** Pearson correlations are computed between daily sentiment and the same-day return, and between sentiment and the next day's return.
6. **Visualize.** `chart.py` produces sentiment-versus-price charts. `app.py` is a Streamlit dashboard that shows the trend, correlations, and scored headlines.

## 5. Results

### VADER correlations (full 90-day news window)

| Ticker | Matched trading days | Same-day correlation | Next-day correlation |
|---|---|---|---|
| AAPL | 61 | +0.232 | +0.015 |
| MSFT | 56 | +0.051 | -0.089 |
| NVDA | 32 | +0.239 | +0.030 |
| TSLA | 60 | +0.123 | +0.047 |
| AMZN | 54 | +0.228 | +0.049 |

### LLM scores (most recent 50 articles per ticker)

| Ticker | LLM average score | Agreement with VADER (same label) |
|---|---|---|
| AAPL | [FILL] | [FILL] |
| MSFT | [FILL] | [FILL] |
| NVDA | [FILL] | [FILL] |
| TSLA | [FILL] | [FILL] |
| AMZN | -0.044 | 34% |

## 6. Findings

- Same-day correlations are positive for all five stocks, between +0.05 and +0.24. Days with more positive news tended to be days when the stock rose, which suggests news mostly reflects price moves that have already happened.
- Next-day correlations are close to zero, between -0.09 and +0.05. In this sample, news sentiment did not predict the following day's return.
- VADER and the LLM agree on the label for only about a third of articles. VADER scores the wording of a headline, while the LLM asks how the story affects the company's stock, so the two often differ. For example, "Asia stocks rise as tech gains ahead of Apple results" scores +0.88 with VADER but -0.2 with the LLM, because the LLM reads it as uncertainty for Apple.

## 7. Limitations

- **Small samples.** The correlations rest on 32 to 61 trading days per ticker. Treat them as indicative, not conclusive.
- **LLM coverage.** Because of the free-tier daily token limit, the LLM scored only the 50 most recent articles per ticker, which covers only a few days. The LLM results are therefore a qualitative comparison, not a basis for correlation.
- **Correlation is not causation,** and the results do not establish that sentiment predicts prices.
- **Model choice.** The LLM is a GPT-family open-weight model (`gpt-oss-120b`). It was not fine-tuned.
- **No trading simulation.** The project does not include a backtest or transaction costs.

## 8. How to Run

```powershell
# Install dependencies (inside a virtual environment)
pip install streamlit pandas numpy plotly yfinance finnhub-python vaderSentiment python-dotenv groq matplotlib

# Create .env with your keys
#   FINNHUB_API_KEY=...
#   GROQ_API_KEY=...
#   TICKERS=AAPL,MSFT,NVDA,TSLA,AMZN

python analysis.py        # VADER correlations -> analysis_results.csv
python chart.py           # sentiment-vs-price charts -> charts/
python llm_sentiment.py   # LLM scores -> llm_cache/
streamlit run app.py      # dashboard at http://localhost:8501
```

## 9. Project Structure
# GenAI-Powered Financial News Sentiment Analyzer

## 1. Problem Statement

Investors and analysts struggle to keep up with real-time financial news and to judge how it may affect stock prices. Traditional sentiment tracking is slow and narrow. This project uses Natural Language Processing (NLP) and a Large Language Model (LLM) to extract, score, and visualize market sentiment from company news, and tests whether that sentiment moves with stock prices.

## 2. Objectives

- Fetch company news in near real time from the Finnhub API.
- Score each article's sentiment (positive, neutral, negative) with VADER and with an LLM.
- Visualize sentiment trends alongside closing prices.
- Measure the correlation between sentiment and stock returns, same day and next day.
- Present the results in an interactive Streamlit dashboard.

## 3. Data Sources

| Data | Source | Notes |
|---|---|---|
| Company news | Finnhub `company_news` API | 90 days, fetched in 5-day windows to stay within the free-tier limit |
| Closing prices | Yahoo Finance (`yfinance`) | No API key required |

Tickers analysed: **AAPL, MSFT, NVDA, TSLA, AMZN**.

## 4. Methodology

1. **Fetch.** `news.py` and `analysis.py` pull 90 days of news per ticker from Finnhub, de-duplicated by headline.
2. **Score with VADER.** Each article's headline and summary are scored with VADER. The compound score runs from -1 to +1. Labels use the standard thresholds: above 0.05 is positive, below -0.05 is negative, and anything between is neutral.
3. **Score with an LLM.** `llm_sentiment.py` sends the most recent 50 articles per ticker to the `openai/gpt-oss-120b` model, served through Groq. The model judges how each story is likely to affect the company's stock, and returns a score and a short reason in JSON. Batches of 10 articles are used, with results cached per ticker in `llm_cache/`.
4. **Align with trading days.** Daily sentiment is averaged per calendar day. News published on weekends or holidays is assigned to the next trading day.
5. **Measure impact.** Pearson correlations are computed between daily sentiment and the same-day return, and between sentiment and the next day's return.
6. **Visualize.** `chart.py` produces sentiment-versus-price charts. `app.py` is a Streamlit dashboard that shows the trend, correlations, and scored headlines.

## 5. Results

### VADER correlations (full 90-day news window)

| Ticker | Matched trading days | Same-day correlation | Next-day correlation |
|---|---|---|---|
| AAPL | 61 | +0.232 | +0.015 |
| MSFT | 56 | +0.051 | -0.089 |
| NVDA | 32 | +0.239 | +0.030 |
| TSLA | 60 | +0.123 | +0.047 |
| AMZN | 54 | +0.228 | +0.049 |

### LLM scores (most recent 50 articles per ticker)

| Ticker | LLM average score | Agreement with VADER (same label) |
|---|---|---|
| AAPL | [+0.002] | [46%] |
| MSFT | [+0.016] | [52%] |
| NVDA | [+0.144] | [66%] |
| TSLA | [+0.058] | [44%] |
| AMZN | -0.044 | 34% |

## 6. Findings

- Same-day correlations are positive for all five stocks, between +0.05 and +0.24. Days with more positive news tended to be days when the stock rose, which suggests news mostly reflects price moves that have already happened.
- Next-day correlations are close to zero, between -0.09 and +0.05. In this sample, news sentiment did not predict the following day's return.
- VADER and the LLM agree on the label for only about a third of articles. VADER scores the wording of a headline, while the LLM asks how the story affects the company's stock, so the two often differ. For example, "Asia stocks rise as tech gains ahead of Apple results" scores +0.88 with VADER but -0.2 with the LLM, because the LLM reads it as uncertainty for Apple.

## 7. Limitations

- **Small samples.** The correlations rest on 32 to 61 trading days per ticker. Treat them as indicative, not conclusive.
- **LLM coverage.** Because of the free-tier daily token limit, the LLM scored only the 50 most recent articles per ticker, which covers only a few days. The LLM results are therefore a qualitative comparison, not a basis for correlation.
- **Correlation is not causation,** and the results do not establish that sentiment predicts prices.
- **Model choice.** The LLM is a GPT-family open-weight model (`gpt-oss-120b`). It was not fine-tuned.
- **No trading simulation.** The project does not include a backtest or transaction costs.

## 8. How to Run

```powershell
# Install dependencies (inside a virtual environment)
pip install streamlit pandas numpy plotly yfinance finnhub-python vaderSentiment python-dotenv groq matplotlib

# Create .env with your keys
#   FINNHUB_API_KEY=...
#   GROQ_API_KEY=...
#   TICKERS=AAPL,MSFT,NVDA,TSLA,AMZN

python analysis.py        # VADER correlations -> analysis_results.csv
python chart.py           # sentiment-vs-price charts -> charts/
python llm_sentiment.py   # LLM scores -> llm_cache/
streamlit run app.py      # dashboard at http://localhost:8501
```

## 9. Project Structure

live_app/
├── news.py # Finnhub client and single-window news fetch
├── analysis.py # news loading, VADER scoring, price alignment, correlations
├── sentiment.py # earlier VADER scoring script
├── chart.py # sentiment-versus-price charts
├── llm_sentiment.py # Groq LLM scoring with per-ticker caching
├── app.py # Streamlit dashboard
├── analysis_results.csv # VADER correlation summary
├── llm_cache/ # LLM scores per ticker
└── charts/ # chart images


## 10. Security Note

API keys are stored in `.env`, which is excluded from submission. Never commit or share it.