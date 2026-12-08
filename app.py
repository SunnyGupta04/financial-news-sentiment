import json
import os

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from analysis import align_to_trading_days, fetch_news_long, fetch_prices_long, score

CACHE_DIR = "llm_cache"
TICKERS = [t.strip().upper() for t in os.getenv("TICKERS", "AAPL,MSFT,NVDA,TSLA,AMZN").split(",")]
COMPANY_NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "TSLA": "Tesla", "AMZN": "Amazon"}

VADER_COLOR = "#7c3aed"     # purple
LLM_COLOR = "#f97316"       # orange
PRICE_COLOR = "#16a34a"     # green
NEGATIVE_COLOR = "#dc2626"  # red

st.set_page_config(page_title="Financial News Mood Tracker", page_icon="📈", layout="wide")

st.markdown("""
<style>
.card {background:#ffffff; border-radius:14px; padding:18px 20px; margin-bottom:14px;
       box-shadow:0 2px 10px rgba(0,0,0,0.08); border-left:6px solid #7c3aed;}
.card.orange {border-left-color:#f97316;}
.card.green {border-left-color:#16a34a;}
.card.blue {border-left-color:#2563eb;}
.card.red {border-left-color:#dc2626;}
.big {font-size:28px; font-weight:700; margin:4px 0;}
.muted {color:#6b7280; font-size:14px;}
.hero {background:linear-gradient(135deg,#4f46e5,#06b6d4); color:white; border-radius:16px;
       padding:26px 30px; margin-bottom:20px;}
.hero h1 {color:white; margin:0 0 8px 0; font-size:34px;}
.hero p {margin:0; font-size:17px;}
</style>
""", unsafe_allow_html=True)


def card(title, body, accent=""):
    st.markdown(
        f'<div class="card {accent}"><div style="font-weight:700;font-size:18px">{title}</div>'
        f'<div style="margin-top:8px;color:#374151;font-size:15px;line-height:1.5">{body}</div></div>',
        unsafe_allow_html=True,
    )


def stat_card(label, value, note, accent=""):
    st.markdown(
        f'<div class="card {accent}"><div class="muted">{label}</div>'
        f'<div class="big">{value}</div><div class="muted">{note}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_data
def load_llm(ticker: str):
    path = os.path.join(CACHE_DIR, f"llm_scored_{ticker}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["datetime"], unit="s").dt.normalize().astype("datetime64[ns]")
    return df


@st.cache_data(show_spinner="Gathering the latest news and prices. The first load takes about 30 seconds...")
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
        out[f"{col}_same_day"] = round(sub[col].corr(sub["return_pct"]), 2) if len(sub) > 2 else None
        sub = merged.dropna(subset=[col, "next_return_pct"])
        out[f"{col}_next_day"] = round(sub[col].corr(sub["next_return_pct"]), 2) if len(sub) > 2 else None
    return out


def mood(value):
    if pd.isna(value):
        return "No score"
    if value > 0.05:
        return "😊 Positive"
    if value < -0.05:
        return "😟 Negative"
    return "😐 Neutral"


def label_of(s):
    if pd.isna(s):
        return None
    return "pos" if s > 0.05 else "neg" if s < -0.05 else "neu"


def fmt_corr(r):
    return "Not enough data" if r is None else f"{r:+.2f}"


def speak_num(r):
    """Turn a number into words for the voice guide, e.g. 'plus 0.23'."""
    if r is None:
        return "not enough data to calculate"
    return f"{'plus' if r >= 0 else 'minus'} {abs(r):.2f}"


def plain_meaning(r):
    if r is None:
        return "Not enough data yet."
    if abs(r) < 0.1:
        return "No clear pattern. News mood and price moves look unrelated here."
    strength = "A weak" if abs(r) < 0.3 else "A moderate" if abs(r) < 0.5 else "A strong"
    if r > 0:
        return f"{strength} pattern: good news mood tends to go with the price rising."
    return f"{strength} pattern: negative news mood tends to go with the price falling."


def split_pct(series):
    """Return (positive %, negative %, neutral %) for a series of mood scores, or None if empty."""
    s = series.dropna()
    if s.empty:
        return None
    pos = round((s > 0.05).mean() * 100)
    neg = round((s < -0.05).mean() * 100)
    neu = max(0, 100 - pos - neg)
    return pos, neg, neu


def build_verdict(merged, llm_table, stats):
    """All the numbers behind the final verdict. Nothing here is a prediction."""
    vader_split = split_pct(merged["vader"])
    ai_split = split_pct(llm_table["llm_score"]) if llm_table is not None else None

    agreement = None
    if llm_table is not None:
        both = llm_table.dropna(subset=["sentiment", "llm_score"])
        if len(both):
            same = both["sentiment"].apply(label_of) == both["llm_score"].apply(label_of)
            agreement = round(same.mean() * 100)

    next_day_values = [x for x in (stats["vader_next_day"], stats["llm_next_day"]) if x is not None]
    best_next = max(next_day_values) if next_day_values else None
    evidence = 0 if best_next is None or best_next <= 0 else round(min(best_next, 1) * 100)

    return {"vader": vader_split, "ai": ai_split, "agreement": agreement, "evidence": evidence}


def verdict_level(evidence):
    if evidence < 30:
        return "red", "Not enough evidence to use news mood to buy or sell.",
    if evidence < 60:
        return "orange", "Weak to moderate evidence. News mood can be one small input, never the only one."
    return "green", "Stronger evidence, but the sample is still small. Confirm with other research."


def mood_bars(title, split):
    if split is None:
        st.info(f"{title}: no data yet.")
        return
    pos, neg, neu = split
    st.markdown(f"**{title}**")
    st.caption(f"😊 Positive days: {pos}%")
    st.progress(pos)
    st.caption(f"😐 Neutral days: {neu}%")
    st.progress(neu)
    st.caption(f"😟 Negative days: {neg}%")
    st.progress(neg)


def sentiment_chart(merged: pd.DataFrame, ticker: str):
    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="gray", strokeDash=[4, 4]).encode(y="y:Q")
    vader_line = (
        alt.Chart(merged.dropna(subset=["vader"]))
        .mark_line(color=VADER_COLOR, strokeWidth=2.5)
        .encode(x=alt.X("date:T", title="Date"), y=alt.Y("vader:Q", title="Mood score (-1 to +1)"),
                tooltip=["date:T", alt.Tooltip("vader:Q", format="+.2f", title="VADER mood")])
    )
    llm_points = (
        alt.Chart(merged.dropna(subset=["llm"]))
        .mark_point(color=LLM_COLOR, filled=True, size=110)
        .encode(x="date:T", y="llm:Q",
                tooltip=["date:T", alt.Tooltip("llm:Q", format="+.2f", title="AI mood")])
    )
    neg_points = (
        alt.Chart(merged[merged["vader"] < 0])
        .mark_point(color=NEGATIVE_COLOR, filled=True, size=60)
        .encode(x="date:T", y="vader:Q")
    )
    neg_llm = (
        alt.Chart(merged[merged["llm"] < 0])
        .mark_point(color=NEGATIVE_COLOR, filled=True, size=110)
        .encode(x="date:T", y="llm:Q")
    )
    return alt.layer(zero_line, vader_line, llm_points, neg_points, neg_llm).properties(
        height=300, title=f"{ticker}: daily news mood (higher = more positive news)"
    )


def price_chart(merged: pd.DataFrame, ticker: str):
    price_line = (
        alt.Chart(merged)
        .mark_line(color=PRICE_COLOR, strokeWidth=2.5)
        .encode(x=alt.X("date:T", title="Date"),
                y=alt.Y("close:Q", title="Closing price (USD)", scale=alt.Scale(zero=False)),
                tooltip=["date:T", alt.Tooltip("close:Q", format="$.2f", title="Close")])
    )
    loss_points = (
        alt.Chart(merged[merged["return_pct"] < 0])
        .mark_point(color=NEGATIVE_COLOR, filled=True, size=70)
        .encode(x="date:T", y="close:Q",
                tooltip=["date:T", alt.Tooltip("close:Q", format="$.2f", title="Close"),
                         alt.Tooltip("return_pct:Q", format="+.2f", title="Change %")])
    )
    return alt.layer(price_line, loss_points).properties(
        height=260, title=f"{ticker}: closing share price (red dots = the stock fell that day)"
    )


def build_script(name, days, latest_price, stats, ai_count, verdict):
    """The words the voice guide speaks, one section at a time."""
    def split_words(split, label):
        if split is None:
            return f"There is no {label} data yet."
        pos, neg, neu = split
        return (f"{label} found {pos} percent positive days, {neu} percent neutral, "
                f"and {neg} percent negative.")

    v = verdict
    level, headline = verdict_level(v["evidence"])
    agreement_text = (f"The two methods agree on the mood of about {v['agreement']} percent of articles."
                      if v["agreement"] is not None else "There is not enough AI data to compare the two methods.")

    return [
        {"title": "Welcome",
         "text": f"Welcome. This app asks one simple question: does the mood of the news about {name} "
                 f"match the way its share price moves? It looks at {days} trading days of data. "
                 f"The latest closing price is {latest_price:.2f} dollars."},
        {"title": "What is VADER",
         "text": "VADER is a word counter. It has a list of words, and each word has a mood score. "
                 "Words like gain, record, and beat are positive. Words like loss, lawsuit, and fall are negative. "
                 "VADER adds up the mood words in each headline. It is very fast and free, "
                 "but it does not understand what a story means for the company."},
        {"title": "What is AI",
         "text": "The AI here is a large language model. It is a computer program trained on huge amounts of text. "
                 "It reads each headline the way a human analyst would, and asks: how is this likely to affect "
                 "the share price? It understands context, so it can spot good-sounding news that is actually bad. "
                 f"It is slower, and its free plan limits how many articles it can read, so it scores the latest "
                 f"{ai_count} articles for each company."},
        {"title": "VADER versus AI",
         "text": "Here is an example from this project. The headline says: Asia stocks rise as tech gains ahead "
                 "of Apple results. VADER scores it plus 0.88, which is very positive, because it sees the words "
                 "rise and gains. The AI scores it minus 0.20, which is slightly negative, because a rise before "
                 "results can signal uncertainty for Apple. The two methods disagree because VADER reads the words, "
                 "and the AI reads the meaning."},
        {"title": "Same day numbers",
         "text": f"For {name}, the same-day correlation for VADER is {speak_num(stats['vader_same_day'])}. "
                 f"{plain_meaning(stats['vader_same_day'])} "
                 f"For the AI, the same-day correlation is {speak_num(stats['llm_same_day'])}. "
                 f"{plain_meaning(stats['llm_same_day'])}"},
        {"title": "Next day numbers",
         "text": f"Now the next-day numbers. For VADER, the correlation is {speak_num(stats['vader_next_day'])}. "
                 f"{plain_meaning(stats['vader_next_day'])} "
                 f"For the AI, the correlation is {speak_num(stats['llm_next_day'])}. "
                 f"{plain_meaning(stats['llm_next_day'])}"},
        {"title": "The charts",
         "text": "The top chart shows the news mood. The purple line is VADER's mood for each day. The orange dots "
                 "are the AI's mood. Red means negative mood. The bottom chart shows the closing share price in "
                 "green, with red dots on days the stock fell."},
        {"title": "Headlines",
         "text": "At the bottom of the page is a table of recent news headlines. Each row shows the AI's mood "
                 "for that story, and the reason the AI gave for its score."},
        {"title": "Final verdict",
         "text": f"Now the final verdict for {name}. {split_words(v['vader'], 'VADER')} "
                 f"{split_words(v['ai'], 'The AI')} {agreement_text} "
                 f"The strength of the evidence that news mood can help predict the next day's price is "
                 f"{v['evidence']} percent. {headline} "
                 "This app cannot see the company's profits, debts, or plans, and it is not financial advice. "
                 "Before any decision about buying or selling shares, speak to a qualified financial advisor."},
        {"title": "Important note",
         "text": "This is a student project. It shows patterns in a small sample of data. It does not prove that "
                 "news causes price moves, and it is not financial advice."},
    ]


VOICE_TEMPLATE = """
<style>
  .vbtn {background:#7c3aed; color:white; border:none; border-radius:8px; padding:8px 14px;
         font-size:14px; cursor:pointer; margin:3px;}
  .vbtn.alt {background:#ffffff; color:#4c1d95; border:1px solid #7c3aed;}
  .vbtn:hover {opacity:0.85;}
</style>
<div style="font-family:Arial,sans-serif; background:#f5f3ff; border-radius:14px; padding:16px; border:1px solid #ddd6fe;">
  <div style="font-weight:700; font-size:17px; color:#4c1d95; margin-bottom:8px;">🔊 Voice guide</div>
  <div>
    <button class="vbtn" id="play">▶ Play from start</button>
    <button class="vbtn alt" id="pause">⏸ Pause</button>
    <button class="vbtn alt" id="resume">⏯ Resume</button>
    <button class="vbtn alt" id="stop">⏹ Stop</button>
  </div>
  <div style="margin-top:8px; font-size:13px; color:#6b7280;">Or jump to a section:</div>
  <div id="chips" style="margin-bottom:8px;"></div>
  <div id="status" style="color:#374151; font-size:14px; margin-bottom:6px;">Press Play to hear the guide.</div>
  <div id="text" style="background:white; border-radius:10px; padding:12px; color:#111827;
       font-size:15px; line-height:1.5; min-height:40px;"></div>
</div>
<script>
const sections = __SECTIONS__;
const synth = window.speechSynthesis;
let idx = 0;
let runId = 0;
const statusEl = document.getElementById("status");
const textEl = document.getElementById("text");
const chips = document.getElementById("chips");

function setStatus(msg) { statusEl.textContent = msg; }

function pickVoice() {
  const voices = synth.getVoices();
  return voices.find(v => v.lang && v.lang.startsWith("en") && /Google|Natural|Samantha|Zira|David/i.test(v.name))
      || voices.find(v => v.lang && v.lang.startsWith("en"))
      || null;
}

function speakCurrent(myRun) {
  if (myRun !== runId) return;
  if (idx >= sections.length) {
    setStatus("Finished. Press Play to hear it again, or pick a section above.");
    return;
  }
  const u = new SpeechSynthesisUtterance(sections[idx].text);
  const v = pickVoice();
  if (v) u.voice = v;
  u.rate = 0.95;
  u.onstart = () => {
    textEl.textContent = sections[idx].text;
    setStatus("Speaking: " + sections[idx].title + " (" + (idx + 1) + " of " + sections.length + ")");
  };
  u.onend = () => {
    if (myRun !== runId) return;
    idx++;
    speakCurrent(myRun);
  };
  u.onerror = () => {
    if (myRun === runId) setStatus("The voice stopped. Press Play to try again.");
  };
  synth.speak(u);
}

function speakFrom(start) {
  synth.cancel();
  runId++;
  idx = start;
  speakCurrent(runId);
}

document.getElementById("play").onclick = () => speakFrom(0);
document.getElementById("pause").onclick = () => {
  synth.pause();
  setStatus("Paused. Press Resume to continue.");
};
document.getElementById("resume").onclick = () => {
  if (synth.paused) synth.resume();
  setStatus("Continuing...");
};
document.getElementById("stop").onclick = () => {
  runId++;
  synth.cancel();
  idx = 0;
  textEl.textContent = "";
  setStatus("Stopped. Press Play to start again.");
};

sections.forEach((s, i) => {
  const b = document.createElement("button");
  b.className = "vbtn alt";
  b.textContent = (i + 1) + ". " + s.title;
  b.onclick = () => speakFrom(i);
  chips.appendChild(b);
});
</script>
"""


def voice_player(sections):
    html = VOICE_TEMPLATE.replace("__SECTIONS__", json.dumps(sections))
    components.html(html, height=500)


# ---------- Sidebar ----------
st.sidebar.header("Choose a company")
ticker = st.sidebar.selectbox(
    "Company", TICKERS, format_func=lambda t: f"{t} · {COMPANY_NAMES.get(t, t)}"
)
st.sidebar.markdown("### How to use this app")
st.sidebar.markdown(
    "1. **Pick a company** from the list above.\n"
    "2. **Press Play** in the voice guide, or read it yourself.\n"
    "3. **Read the four numbers** to see if news mood and prices move together.\n"
    "4. **Look at the charts** to compare the news with the share price.\n"
    "5. **Scroll down** to see the headlines and the final verdict."
)
st.sidebar.markdown("### What the scores mean")
st.sidebar.markdown(
    "**Mood score:** from **-1** (very bad news) through **0** (neutral) to **+1** (very good news).\n\n"
    "**Correlation:** from **-1** to **+1**. Near **0** means no clear link."
)

# ---------- Header ----------
st.markdown(
    '<div class="hero"><h1>📈 Financial News Sentiment Analyzer </h1>'
    "<p>Does the mood of a company's news match how its share price moves? "
    "This app checks that for five big technology companies, using two different ways of reading the news.</p></div>",
    unsafe_allow_html=True,
)

merged, prices = load_daily(ticker)

if merged is None:
    st.warning(f"No AI-scored news is saved for {ticker} yet. Check that the llm_cache folder is in the project.")
    st.stop()

if isinstance(merged, str) and merged == "no_news":
    st.error(
        "No news came back from Finnhub for this company just now. Check that the FINNHUB_API_KEY is correct "
        "in the app's Secrets, or wait a few minutes if the free limit was reached, then use Reboot app."
    )
    st.stop()

if merged.empty:
    st.warning(f"No matching trading days were found for {ticker}.")
    st.stop()

name = COMPANY_NAMES.get(ticker, ticker)
stats = correlations(merged)
latest_price = merged.sort_values("date")["close"].iloc[-1]
days = len(merged)
llm_table = load_llm(ticker)
ai_count = len(llm_table) if llm_table is not None else 0
verdict = build_verdict(merged, llm_table, stats)

# ---------- Voice guide ----------
st.subheader("🔊 Listen to the guide")
st.caption("The guide reads the page out loud. You can pause, resume, stop, or jump to any section.")
voice_player(build_script(name, days, latest_price, stats, ai_count, verdict))

# ---------- 1. Big picture ----------
st.subheader("1. The big picture")
c1, c2, c3 = st.columns(3)
with c1:
    stat_card("Company", ticker, name, "blue")
with c2:
    stat_card("Trading days analysed", str(days), "days with both news and a share price")
with c3:
    stat_card("Latest closing price", f"${latest_price:,.2f}", "the most recent price in the data", "green")

# ---------- 2. Do news and prices match? ----------
st.subheader("2. Does the news mood match the share price?")
card(
    "How to read these numbers",
    "Each number is a <b>correlation</b>, a score from <b>-1 to +1</b>. "
    "<b>Close to +1</b> means good news and rising prices tend to happen together. "
    "<b>Close to -1</b> means they tend to move in opposite directions. "
    "<b>Close to 0</b> means there is no clear pattern. "
    "The data covers only a few dozen days, so treat every number as a hint, not proof.",
    "blue",
)

r1, r2 = st.columns(2)
with r1:
    stat_card("VADER · same day", fmt_corr(stats["vader_same_day"]),
              f"Does the word-based mood match the price move on the same day? {plain_meaning(stats['vader_same_day'])}")
with r2:
    stat_card("AI · same day", fmt_corr(stats["llm_same_day"]),
              f"Does the AI's mood match the price move on the same day? {plain_meaning(stats['llm_same_day'])}",
              "orange")
r3, r4 = st.columns(2)
with r3:
    stat_card("VADER · next day", fmt_corr(stats["vader_next_day"]),
              f"Does today's news mood predict tomorrow's price move? {plain_meaning(stats['vader_next_day'])}")
with r4:
    stat_card("AI · next day", fmt_corr(stats["llm_next_day"]),
              f"Does today's AI mood predict tomorrow's price move? {plain_meaning(stats['llm_next_day'])}",
              "orange")

# ---------- 3. VADER vs AI ----------
st.subheader("3. VADER and AI: two ways of reading the news")

card(
    "The simple idea",
    "Imagine two people reading the same news about a company. "
    "<b>The first person</b> has a list of happy and sad words, and counts them up. "
    "<b>The second person</b> is an experienced financial analyst who reads the whole story and asks, "
    "<i>\"Is this good or bad for the company's share price?\"</i> "
    "VADER is the first person. The AI is the second.",
    "blue",
)

v1, v2 = st.columns(2)
with v1:
    card(
        "🟣 VADER: the word counter",
        "VADER is a free, fast tool with a dictionary of words. Each word has a mood score. "
        "Words like <i>gain, record, beat</i> add points to the positive side. "
        "Words like <i>loss, lawsuit, fall</i> add points to the negative side. "
        "It has no understanding of the story. It covers all 90 days of news.",
        "",
    )
with v2:
    card(
        "🟠 AI: the story reader",
        "The AI is a large language model, a computer program trained on huge amounts of text. "
        "It reads each headline and asks how it is likely to affect the company's share price. "
        "It understands context, so it can catch good-sounding news that hides bad news. "
        "It is slower, and the free plan limits it to the latest 50 articles per company.",
        "orange",
    )

st.markdown("#### The main differences, side by side")
st.markdown(
    "| | 🟣 VADER | 🟠 AI |\n"
    "|---|---|---|\n"
    "| **Think of it as** | A word counter with a dictionary | A reader who understands the story |\n"
    "| **How it decides** | Adds up mood words like *gain* and *loss* | Asks how the news affects this company's share price |\n"
    "| **Understands meaning?** | No | Yes, usually |\n"
    "| **Speed and cost** | Very fast, free, no limit | Slower, free quota, so fewer articles |\n"
    "| **Articles covered** | All 90 days of news | The latest 50 per company |\n"
    "| **Weakness** | Can be fooled, e.g. *rise ahead of bad results* | Can still be wrong, and covers less data |\n"
)

card(
    "A real example from this project",
    "The headline <i>\"Asia stocks rise as tech gains ahead of Apple results\"</i>:<br><br>"
    "🟣 <b>VADER says +0.88 (very positive)</b>, because it sees the words <i>rise</i> and <i>gains</i>.<br>"
    "🟠 <b>The AI says -0.20 (slightly negative)</b>, because a rise before results can signal uncertainty for Apple.<br><br>"
    "This is why the two often disagree. VADER reads the words. The AI reads the meaning. "
    "We use both so you can see the difference for yourself.",
    "red",
)

with st.expander("📖 Word guide: simple meanings of the terms used here"):
    st.markdown(
        "- **Share price:** what one share of the company costs on the stock market.\n"
        "- **Closing price:** the share price at the end of a trading day.\n"
        "- **Trading day:** a day when the stock market is open. Weekends and holidays are not included.\n"
        "- **Headline:** the title of a news story.\n"
        "- **Mood score:** a number from -1 (very bad news) to +1 (very good news), with 0 meaning neutral.\n"
        "- **Correlation:** a number from -1 to +1 showing how two things move together. Near 0 means no clear link.\n"
        "- **Same day / next day:** whether the news is compared with the price move on that day or the following day.\n"
        "- **Large language model (LLM):** the type of AI that reads and writes text, such as the one used here."
    )

# ---------- 4. Charts ----------
st.subheader("4. The charts")
st.markdown(
    "**How to read the colours:**\n\n"
    "- 🟣 **Purple line:** VADER's mood for each day\n"
    "- 🟠 **Orange dots:** the AI's mood for each day (only the recent articles)\n"
    "- 🔴 **Red:** negative mood (top chart), or a day the share price fell (bottom chart)\n"
    "- 🟢 **Green line:** the company's closing share price"
)
st.altair_chart(sentiment_chart(merged, ticker), width="stretch")
st.altair_chart(price_chart(merged, ticker), width="stretch")

# ---------- 5. Headlines ----------
st.subheader("5. Latest headlines, explained")
st.caption(
    "Each row is one news story. The AI mood tells you whether the AI thinks the story is good or bad for the "
    "company's share price, and the last column gives its reason."
)
if llm_table is None:
    st.info(f"No AI-scored headlines are saved for {ticker}.")
else:
    view = llm_table.sort_values("datetime", ascending=False).head(50).copy()
    view["Date"] = view["date"].dt.strftime("%d %b %Y")
    view["AI mood"] = view["llm_score"].apply(mood)
    view["VADER score"] = view["sentiment"].round(2)
    view["AI score"] = view["llm_score"].round(2)
    view = view.rename(columns={"headline": "Headline", "llm_reason": "Why the AI thinks so"})
    st.dataframe(
        view[["Date", "Headline", "AI mood", "VADER score", "AI score", "Why the AI thinks so"]],
        width="stretch",
        hide_index=True,
    )

# ---------- 6. Final verdict ----------
st.subheader(f"6. Final verdict for {name}")

card(
    "What this app can and cannot tell you",
    "This app reads <b>news wording</b> and <b>past share prices</b>. It cannot see the company's profits, "
    "debts, plans, or the many other things that move a share price, such as interest rates or the wider market. "
    "So it cannot tell you whether to buy or sell. It can only show whether the news mood has matched "
    "price moves in the past, and how much the two methods agree.",
    "blue",
)

st.markdown("#### 6a. How positive or negative the news has been")
b1, b2 = st.columns(2)
with b1:
    mood_bars("🟣 VADER (word counter, all days)", verdict["vader"])
with b2:
    mood_bars("🟠 AI (story reader, latest articles)", verdict["ai"])

st.markdown("#### 6b. Do the two methods agree?")
agree_text = (f"{verdict['agreement']}%" if verdict["agreement"] is not None else "Not enough data")
stat_card(
    "Agreement between VADER and AI",
    agree_text,
    "The share of articles where both methods give the same label (positive, neutral, or negative). "
    "The lower this is, the more the two methods disagree about the same news.",
    "orange",
)

st.markdown("#### 6c. How strong is the evidence that news mood predicts the next day?")
level, headline = verdict_level(verdict["evidence"])
st.progress(verdict["evidence"])
st.caption(f"Evidence strength: {verdict['evidence']}%  (0% = no evidence, 100% = a perfect, reliable pattern)")
card(
    f"Verdict: {headline}",
    "Evidence strength is based on the next-day correlation. In this data it is low, because the samples are small "
    "and the correlations are close to zero. A high percentage here would still not be a guarantee, "
    "because past patterns do not reliably repeat in share prices.",
    level,
)

card(
    "Your decision checklist",
    "Before any decision about buying or selling shares, check these:<br><br>"
    "1. Read the company's own reports, such as its quarterly results.<br>"
    "2. Look at its profits, debts, and plans, which this app does not measure.<br>"
    "3. Think about your own money: how much you can afford to lose, and when you may need it.<br>"
    "4. Speak to a qualified financial advisor who knows your situation.",
    "green",
)

st.warning(
    "This is not financial advice. The app does not tell you to buy, sell, or hold any share. "
    "It only shows what the news and price data say over a small sample of days."
)

# ---------- Footer ----------
st.divider()
st.caption(
    "This is a student project built to learn how news and markets can be studied with data. "
    "It is not financial advice. The results are based on a small sample and show patterns only, not cause and effect."
)
