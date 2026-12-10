from urllib.parse import parse_qs, urlsplit
from bs4 import BeautifulSoup
import feedparser
import pandas as pd
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# --- Page Config ---
st.set_page_config(
    page_title="Aluminum Market Sentiment",
    page_icon="📊",
    layout="wide",
)

DEFAULT_FEEDS = {
    "Feed 1 (Supply/Market)": (
        "https://www.google.com/alerts/feeds/11540807214122970254/3286269799739039044"
    ),
    "Feed 2 (Alerts)": (
        "https://www.google.com/alerts/feeds/11540807214122970254/4789062299725481699"
    ),
}

# Commodity-specific price direction cues
# Positive = Bullish / Tightening Supply | Negative = Bearish / Oversupply
BULLISH_TERMS = {
    "surge": 1.5,
    "soar": 1.5,
    "rally": 1.5,
    "rebound": 1.2,
    "shortage": 1.6,
    "deficit": 1.5,
    "tight supply": 1.5,
    "smelter cut": 1.6,
    "curb": 1.2,
    "demand rise": 1.2,
}

BEARISH_TERMS = {
    "plunge": -1.6,
    "slump": -1.5,
    "tumble": -1.5,
    "drop": -1.0,
    "fall": -1.0,
    "oversupply": -1.5,
    "surplus": -1.4,
    "glut": -1.6,
    "weak demand": -1.5,
    "slowdown": -1.2,
    "tariff": -1.1,
}


def clean_html(raw_html: str) -> str:
  if not raw_html:
    return ""
  return BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)


def unwrap_google_url(url: str) -> str:
  if not url:
    return ""
  parsed = urlsplit(url)
  target = parse_qs(parsed.query).get("url")
  return target[0] if target else url


def score_commodity_bias(text: str) -> float:
  lowered = text.lower()
  raw_adjustment = 0.0
  for term, weight in BULLISH_TERMS.items():
    if term in lowered:
      raw_adjustment += weight * 0.1
  for term, weight in BEARISH_TERMS.items():
    if term in lowered:
      raw_adjustment += weight * 0.1
  return max(-0.35, min(0.35, raw_adjustment))


def classify_sentiment(compound_score: float, threshold: float = 0.05) -> str:
  # Aligned labels with bullish (+) vs bearish (-) term weights
  if compound_score >= threshold:
    return "Bullish / Tight Supply"
  if compound_score <= -threshold:
    return "Bearish / Oversupply"
  return "Neutral"


@st.cache_data(ttl=900, show_spinner="Fetching and analyzing Google Alerts...")
def fetch_and_score_feeds(feeds: dict[str, str]) -> pd.DataFrame:
  analyzer = SentimentIntensityAnalyzer()
  rows = []

  for feed_name, rss_url in feeds.items():
    if not rss_url.strip():
      continue
    feed = feedparser.parse(rss_url.strip())
    feed_label = feed.feed.get("title", feed_name)

    for entry in feed.entries:
      title = clean_html(entry.get("title", ""))
      summary = clean_html(entry.get("summary", ""))
      clean_link = unwrap_google_url(entry.get("link", ""))
      combined_text = f"{title}. {summary}".strip()

      vader_scores = analyzer.polarity_scores(combined_text)
      domain_boost = score_commodity_bias(combined_text)
      adjusted_score = max(
          -1.0, min(1.0, vader_scores["compound"] + domain_boost)
      )

      rows.append({
          "feed_source": feed_label,
          "published": entry.get("published", ""),
          "title": title,
          "link": clean_link,
          "vader_compound": round(vader_scores["compound"], 4),
          "domain_boost": round(domain_boost, 4),
          "final_score": round(adjusted_score, 4),
          "summary": summary,
      })

  df = pd.DataFrame(rows)
  if not df.empty:
    df = df.drop_duplicates(subset=["link", "title"], keep="first").reset_index(
        drop=True
    )
  return df


# --- Sidebar Controls ---
with st.sidebar:
  st.header("⚙️ Settings")

  if st.button("🔄 Refresh Feeds", use_container_width=True):
    st.cache_data.clear()

  threshold = st.slider(
      "Neutral Band Threshold (±)",
      min_value=0.01,
      max_value=0.25,
      value=0.03,
      step=0.01,
      help=(
          "Scores between -threshold and +threshold are classified as Neutral."
      ),
  )

  st.divider()
  st.subheader("RSS Feed URLs")
  feed_1_url = st.text_input("Feed 1", value=DEFAULT_FEEDS["Feed 1 (Supply/Market)"])
  feed_2_url = st.text_input("Feed 2", value=DEFAULT_FEEDS["Feed 2 (Alerts)"])

active_feeds = {"Feed 1": feed_1_url, "Feed 2": feed_2_url}

# --- Main Dashboard ---
st.title("📊 Aluminum & Bauxite Market Sentiment")
st.caption("Real-time Google Alerts sentiment scoring with commodity-specific weighting")

df = fetch_and_score_feeds(active_feeds)

if df.empty:
  st.warning(
      "No feed entries returned. Check your network connection or verify the RSS feed URLs in the sidebar."
  )
  st.stop()

# Apply dynamic classification based on the sidebar slider
df["sentiment"] = df["final_score"].apply(
    lambda s: classify_sentiment(s, threshold)
)

# --- Top KPI Metrics ---
avg_score = df["final_score"].mean()
overall_label = classify_sentiment(avg_score, threshold)
bullish_count = (df["sentiment"] == "Bullish / Tight Supply").sum()
bearish_count = (df["sentiment"] == "Bearish / Oversupply").sum()
neutral_count = (df["sentiment"] == "Neutral").sum()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Overall Avg Score", f"{avg_score:.4f}", delta=overall_label)
col2.metric("Total Articles", len(df))
col3.metric("Bullish / Tight Supply", int(bullish_count))
col4.metric("Bearish / Oversupply", int(bearish_count))

st.divider()

# --- Charts & Breakdown ---
chart_col, feed_col = st.columns([1, 1])

with chart_col:
  st.subheader("Sentiment Breakdown")
  counts = (
      df["sentiment"]
      .value_counts()
      .reindex(
          ["Bullish / Tight Supply", "Neutral", "Bearish / Oversupply"],
          fill_value=0,
      )
  )
  st.bar_chart(counts)

with feed_col:
  st.subheader("Average Score by Feed")
  feed_summary = (
      df.groupby("feed_source")["final_score"]
      .agg(Articles="count", Avg_Score="mean")
      .round(4)
      .reset_index()
  )
  st.dataframe(feed_summary, use_container_width=True, hide_index=True)

st.divider()

# --- Interactive Article Explorer ---
st.subheader("Analyzed News Items")

filter_col1, filter_col2 = st.columns([1, 2])
with filter_col1:
  selected_sentiments = st.multiselect(
      "Filter by Sentiment",
      options=["Bullish / Tight Supply", "Neutral", "Bearish / Oversupply"],
      default=["Bullish / Tight Supply", "Neutral", "Bearish / Oversupply"],
  )
with filter_col2:
  search_query = st.text_input("Search headlines or summaries", placeholder="e.g., smelter, tariff, Guinea...")

filtered_df = df[df["sentiment"].isin(selected_sentiments)]
if search_query:
  mask = filtered_df["title"].str.contains(
      search_query, case=False, na=False
  ) | filtered_df["summary"].str.contains(search_query, case=False, na=False)
  filtered_df = filtered_df[mask]

st.dataframe(
    filtered_df[[
        "sentiment",
        "final_score",
        "vader_compound",
        "domain_boost",
        "title",
        "published",
        "link",
    ]],
    use_container_width=True,
    hide_index=True,
    column_config={
        "sentiment": st.column_config.TextColumn("Sentiment"),
        "final_score": st.column_config.NumberColumn("Final Score", format="%.4f"),
        "vader_compound": st.column_config.NumberColumn("VADER Base", format="%.4f"),
        "domain_boost": st.column_config.NumberColumn("Domain Boost", format="%+.4f"),
        "title": st.column_config.TextColumn("Headline", width="large"),
        "published": st.column_config.TextColumn("Published"),
        "link": st.column_config.LinkColumn("Article", display_text="Open Link"),
    },
)
