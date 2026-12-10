from datetime import datetime, timezone
import shutil
from urllib.parse import parse_qs, urlsplit
from bs4 import BeautifulSoup
import feedparser
import pandas as pd
from postgrest.exceptions import APIError
import streamlit as st
from supabase import Client, create_client
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Commodity Alerts Sentiment Analyzer", layout="wide")

TABLE_NAME = "commodity_alerts"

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


@st.cache_resource
def get_supabase_client() -> Client:
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)


def sync_to_supabase(client: Client, fresh_df: pd.DataFrame) -> int:
    """Upsert fetched entries into Supabase and return count of processed rows."""
    if fresh_df.empty:
        return 0

    now_iso = datetime.now(timezone.utc).isoformat()
    records = fresh_df.to_dict(orient="records")
    for rec in records:
        rec["last_seen_at"] = now_iso

    try:
        client.table(TABLE_NAME).upsert(
            records, on_conflict="link,title"
        ).execute()
    except APIError as exc:
        print(f"[Supabase Upsert APIError] {exc}")
        st.error(
            f"Supabase upsert failed: {exc}. "
            "Verify `public.commodity_alerts` exists with `UNIQUE (link, title)` "
            "and `SUPABASE_KEY` has permission to write."
        )
        return 0

    return len(records)


def load_history_from_supabase(client: Client) -> pd.DataFrame:
    """Fetch all accumulated records from Supabase."""
    try:
        response = (
            client.table(TABLE_NAME)
            .select("*")
            .order("last_seen_at", desc=True)
            .execute()
        )
    except APIError as exc:
        print(f"[Supabase Select APIError] {exc}")
        st.error(f"Supabase read failed: {exc}")
        return pd.DataFrame()

    rows = response.data or []
    return pd.DataFrame(rows)


def render_disk_space(path: str = "/") -> None:
    """Display host disk usage metrics and progress bar."""
    usage = shutil.disk_usage(path)
    gib = 1024**3
    total_gb = usage.total / gib
    used_gb = usage.used / gib
    free_gb = usage.free / gib
    used_ratio = (usage.used / usage.total) if usage.total else 0.0

    st.markdown("**Disk Space**")
    d1, d2, d3 = st.columns(3)
    d1.metric("Used", f"{used_gb:.2f} GB")
    d2.metric("Free", f"{free_gb:.2f} GB")
    d3.metric("Total", f"{total_gb:.2f} GB")
    st.progress(min(max(used_ratio, 0.0), 1.0), text=f"{used_ratio * 100:.1f}% used")


def main():
    st.title("Google Alerts Commodity Sentiment Analyzer")

    if "SUPABASE_URL" not in st.secrets or "SUPABASE_KEY" not in st.secrets:
        st.error(
            "Missing SUPABASE_URL or SUPABASE_KEY in `.streamlit/secrets.toml`."
        )
        return

    client = get_supabase_client()

    if st.sidebar.button("Fetch & Sync Now"):
        st.session_state.pop("last_sync_count", None)

    if "last_sync_count" not in st.session_state:
        with st.spinner("Fetching RSS feeds and syncing to Supabase..."):
            fresh_df = analyze_feeds(RSS_FEEDS)
            st.session_state["last_sync_count"] = sync_to_supabase(client, fresh_df)

    df = load_history_from_supabase(client)

    if df.empty:
        st.warning(
            "No entries in Supabase yet. Check network access, verify the RSS feed URLs, "
            "or inspect the error message above."
        )
        return

    avg_score = df["final_score"].mean()
    overall_label = classify_sentiment(avg_score)

    st.caption(
        f"Latest run processed {st.session_state.get('last_sync_count', 0)} feed items; "
        f"showing {len(df)} total historical records stored in Supabase."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Stored Historical Items", f"{len(df)} (across {len(RSS_FEEDS)} feeds)")
    col2.metric("Overall Average Sentiment Score", f"{avg_score:.4f}")
    col3.metric("Overall Classification", overall_label)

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
        render_disk_space("/")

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