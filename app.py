from urllib.parse import parse_qs, urlsplit
from bs4 import BeautifulSoup
import feedparser
import pandas as pd
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Commodity Alerts Sentiment Analyzer", layout="wide")

RSS_FEEDS = {
    "feed_1": (
        "https://www.google.com/alerts/feeds/11540807214122970254/3286269799739039044"
    ),
    "feed_2": (
        "https://www.google.com/alerts/feeds/11540807214122970254/4789062299725481699"
    ),
}

# Commodity-specific price direction cues (adjust weights as needed)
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
    """Strip HTML markup from Google Alerts entries."""
    if not raw_html:
        return ""
    return BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)


def unwrap_google_url(url: str) -> str:
    """Extract destination URL from Google redirect links when present."""
    if not url:
        return ""
    parsed = urlsplit(url)
    target = parse_qs(parsed.query).get("url")
    return target[0] if target else url


def score_commodity_bias(text: str) -> float:
    """Compute a small domain adjustment (-0.35 to +0.35) for aluminum price tone."""
    lowered = text.lower()
    raw_adjustment = 0.0
    for term, weight in BULLISH_TERMS.items():
        if term in lowered:
            raw_adjustment += weight * 0.1
    for term, weight in BEARISH_TERMS.items():
        if term in lowered:
            raw_adjustment += weight * 0.1
    return max(-0.35, min(0.35, raw_adjustment))


def classify_sentiment(compound_score: float) -> str:
    if compound_score >= 0.05:
        return "Oversupply / Positive"
    if compound_score <= -0.05:
        return "Shortage / Negative"
    return "Neutral"


@st.cache_data(ttl=600)
def analyze_feeds(feeds: dict[str, str]) -> pd.DataFrame:
    analyzer = SentimentIntensityAnalyzer()
    rows = []

    for feed_name, rss_url in feeds.items():
        feed = feedparser.parse(rss_url)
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
                "sentiment": classify_sentiment(adjusted_score),
                "summary": summary,
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        # Remove duplicate articles appearing across both alert feeds
        df = df.drop_duplicates(subset=["link", "title"], keep="first").reset_index(
            drop=True
        )

    return df


def main():
    st.title("Google Alerts Commodity Sentiment Analyzer")

    if st.sidebar.button("Refresh Feeds"):
        st.cache_data.clear()

    with st.spinner("Fetching and analyzing RSS feeds..."):
        df = analyze_feeds(RSS_FEEDS)

    if df.empty:
        st.error(
            "No feed entries returned. Check network access or verify the RSS feed URLs."
        )
        return

    avg_score = df["final_score"].mean()
    overall_label = classify_sentiment(avg_score)

    # Top-level metrics matching original CLI summary
    col1, col2, col3 = st.columns(3)
    col1.metric("Unique Alert Items", f"{len(df)} (across {len(RSS_FEEDS)} feeds)")
    col2.metric("Overall Average Sentiment Score", f"{avg_score:.4f}")
    col3.metric("Overall Classification", overall_label)

    st.divider()

    # Summary breakdowns side-by-side
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Average Score by Feed")
        feed_summary = (
            df.groupby("feed_source")["final_score"]
            .agg(["count", "mean"])
            .round(4)
            .reset_index()
        )
        st.dataframe(feed_summary, use_container_width=True, hide_index=True)

    with right_col:
        st.subheader("Sentiment Breakdown")
        sentiment_counts = df["sentiment"].value_counts().reset_index()
        sentiment_counts.columns = ["sentiment", "count"]
        st.dataframe(sentiment_counts, use_container_width=True, hide_index=True)
        st.bar_chart(sentiment_counts.set_index("sentiment"))

    st.divider()

    # Interactive article table
    st.subheader("Analyzed Alert Entries")
    selected_sentiments = st.multiselect(
        "Filter by Sentiment",
        options=df["sentiment"].unique().tolist(),
        default=df["sentiment"].unique().tolist(),
    )

    filtered_df = df[df["sentiment"].isin(selected_sentiments)]

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "link": st.column_config.LinkColumn("Article Link", display_text="Open"),
            "final_score": st.column_config.NumberColumn("Final Score", format="%.4f"),
            "vader_compound": st.column_config.NumberColumn("VADER", format="%.4f"),
            "domain_boost": st.column_config.NumberColumn("Domain Boost", format="%.4f"),
        },
    )


if __name__ == "__main__":
    main()