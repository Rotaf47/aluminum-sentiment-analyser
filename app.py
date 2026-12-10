from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from urllib.parse import parse_qs, urlsplit
from bs4 import BeautifulSoup
import feedparser
import pandas as pd
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Commodity Alerts Sentiment Analyzer", layout="wide")

DB_PATH = Path("commodity_alerts.db")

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

COLUMNS = [
    "feed_source",
    "published",
    "title",
    "link",
    "vader_compound",
    "domain_boost",
    "final_score",
    "sentiment",
    "summary",
]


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


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the alerts table if it does not already exist."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feed_source TEXT,
                published TEXT,
                title TEXT,
                link TEXT,
                vader_compound REAL,
                domain_boost REAL,
                final_score REAL,
                sentiment TEXT,
                summary TEXT,
                first_seen_utc TEXT,
                UNIQUE(link, title)
            )
            """
        )
        conn.commit()


def fetch_new_entries(feeds: dict[str, str]) -> pd.DataFrame:
    """Fetch and score current RSS entries across all configured feeds."""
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

    df = pd.DataFrame(rows, columns=COLUMNS)
    if not df.empty:
        df = df.drop_duplicates(subset=["link", "title"], keep="first").reset_index(
            drop=True
        )
    return df


def save_and_load_history(
    feeds: dict[str, str], db_path: Path = DB_PATH
) -> tuple[pd.DataFrame, int]:
    """Append new unique entries to SQLite and return the full historical DataFrame."""
    init_db(db_path)
    fresh_df = fetch_new_entries(feeds)
    seen_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    inserted_count = 0
    if not fresh_df.empty:
        records = [
            (
                row["feed_source"],
                row["published"],
                row["title"],
                row["link"],
                float(row["vader_compound"]),
                float(row["domain_boost"]),
                float(row["final_score"]),
                row["sentiment"],
                row["summary"],
                seen_at,
            )
            for _, row in fresh_df.iterrows()
        ]
        with sqlite3.connect(db_path) as conn:
            before_changes = conn.total_changes
            conn.executemany(
                """
                INSERT OR IGNORE INTO alerts (
                    feed_source, published, title, link,
                    vader_compound, domain_boost, final_score,
                    sentiment, summary, first_seen_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
            conn.commit()
            inserted_count = conn.total_changes - before_changes

    with sqlite3.connect(db_path) as conn:
        history_df = pd.read_sql_query(
            """
            SELECT
                feed_source, published, title, link,
                vader_compound, domain_boost, final_score,
                sentiment, summary, first_seen_utc
            FROM alerts
            ORDER BY id DESC
            """,
            conn,
        )

    return history_df, inserted_count


def main():
    st.title("Google Alerts Commodity Sentiment Analyzer")

    if st.sidebar.button("Sync Feeds Now"):
        st.rerun()

    with st.spinner("Syncing RSS feeds with SQLite database..."):
        df, new_count = save_and_load_history(RSS_FEEDS)

    st.sidebar.caption(f"Database file: `{DB_PATH.resolve()}`")
    st.sidebar.success(f"Added {new_count} new item(s) this run.")

    if df.empty:
        st.error(
            "No feed entries returned and database is empty. Check network access or verify the RSS feed URLs."
        )
        return

    avg_score = df["final_score"].mean()
    overall_label = classify_sentiment(avg_score)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Stored Alert Items", len(df))
    col2.metric("New Items Added This Run", new_count)
    col3.metric("Overall Average Sentiment Score", f"{avg_score:.4f}")
    col4.metric("Overall Classification", overall_label)

    st.divider()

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

    st.subheader("Historical Alert Entries")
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