from datetime import datetime, timezone
import html
from urllib.parse import parse_qs, urlsplit
from bs4 import BeautifulSoup
import feedparser
import pandas as pd
from postgrest.exceptions import APIError
import streamlit as st
import streamlit.components.v1 as components
from supabase import Client, create_client
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Commodity Alerts Sentiment Analyzer", layout="wide")

TABLE_NAME = "commodity_alerts"

DISPLAY_COLUMNS = [
    "published",
    "feed_source",
    "title",
    "sentiment",
    "final_score",
    "vader_compound",
    "domain_boost",
    "link",
    "summary",
    "last_seen_at",
]

RSS_FEEDS = {
    "feed_1": (
        "https://www.google.com/alerts/feeds/11540807214122970254/14309132423426682872"
    ),
    "feed_2": (
        "https://www.google.com/alerts/feeds/11540807214122970254/3286269799739039044"
    ),
    "feed_3": (
        "https://www.google.com/alerts/feeds/11540807214122970254/5817282346376961884"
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

SENTIMENT_COLORS = {
    "Oversupply / Positive": "#16a34a",
    "Shortage / Negative": "#dc2626",
    "Neutral": "#64748b",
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


def render_segmented_circle_stat(sentiment_counts: pd.DataFrame) -> None:
    """Render a segmented ring/circle breakdown stat with full labels underneath."""
    total = int(sentiment_counts["count"].sum())
    if total <= 0:
        return

    segments = []
    current_deg = 0.0
    fallback_palette = ["#2563eb", "#d97706", "#0d9488", "#7c3aed"]

    for idx, row in sentiment_counts.iterrows():
        label = str(row["sentiment"])
        count = int(row["count"])
        pct = (count / total) * 100.0
        sweep = (count / total) * 360.0
        color = SENTIMENT_COLORS.get(
            label, fallback_palette[idx % len(fallback_palette)]
        )
        start_deg = current_deg
        end_deg = current_deg + sweep
        current_deg = end_deg
        segments.append({
            "label": label,
            "count": count,
            "pct": pct,
            "color": color,
            "start": start_deg,
            "end": end_deg,
        })

    # Build conic-gradient stops with thin gap separators between segments
    gradient_parts = []
    for seg in segments:
        gap = min(1.5, (seg["end"] - seg["start"]) * 0.05)
        seg_start = seg["start"]
        seg_end = max(seg_start, seg["end"] - gap)
        gradient_parts.append(f"{seg['color']} {seg_start:.2f}deg {seg_end:.2f}deg")
        if gap > 0:
            gradient_parts.append(
                f"rgba(15, 23, 42, 0.25) {seg_end:.2f}deg {seg['end']:.2f}deg"
            )

    conic_css = ", ".join(gradient_parts)

    legend_items_html = []
    for seg in segments:
        safe_label = html.escape(seg["label"])
        legend_items_html.append(
            f"""
            <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;padding:7px 11px;border-radius:8px;background:rgba(148,163,184,0.08);">
                <div style="display:flex;align-items:center;gap:8px;min-width:0;">
                    <span style="width:10px;height:10px;border-radius:999px;background:{seg['color']};flex-shrink:0;"></span>
                    <span style="font-size:13px;font-weight:500;color:inherit;word-break:break-word;">{safe_label}</span>
                </div>
                <div style="font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap;flex-shrink:0;">
                    <strong>{seg['count']}</strong>
                    <span style="opacity:0.75;margin-left:4px;">({seg['pct']:.1f}%)</span>
                </div>
            </div>
            """
        )

    widget_html = f"""
    <div style="
        display:flex;
        flex-direction:column;
        align-items:center;
        gap:16px;
        padding:16px;
        border:1px solid rgba(148,163,184,0.22);
        border-radius:12px;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: inherit;
        box-sizing:border-box;
    ">
        <div style="position:relative;width:132px;height:132px;flex-shrink:0;">
            <div style="
                width:132px;
                height:132px;
                border-radius:50%;
                background:conic-gradient({conic_css});
                -webkit-mask:radial-gradient(farthest-side, transparent calc(100% - 18px), #000 calc(100% - 17px));
                mask:radial-gradient(farthest-side, transparent calc(100% - 18px), #000 calc(100% - 17px));
            "></div>
            <div style="
                position:absolute;
                inset:0;
                display:flex;
                flex-direction:column;
                align-items:center;
                justify-content:center;
                text-align:center;
                pointer-events:none;
            ">
                <div style="font-size:22px;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums;">{total}</div>
                <div style="font-size:10px;letter-spacing:0.06em;text-transform:uppercase;opacity:0.7;margin-top:2px;">Total</div>
            </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:6px;width:100%;">
            {''.join(legend_items_html)}
        </div>
    </div>
    """

    dynamic_height = 205 + max(len(segments), 1) * 38
    components.html(widget_html, height=dynamic_height)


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
        # Remove duplicate articles appearing across alert feeds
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
    """Fetch accumulated records from Supabase without exposing raw primary keys."""
    select_cols = ", ".join(DISPLAY_COLUMNS)
    try:
        response = (
            client.table(TABLE_NAME)
            .select(select_cols)
            .order("last_seen_at", desc=True)
            .execute()
        )
    except APIError as exc:
        print(f"[Supabase Select APIError] {exc}")
        st.error(f"Supabase read failed: {exc}")
        return pd.DataFrame()

    rows = response.data or []
    return pd.DataFrame(rows)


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
        render_segmented_circle_stat(sentiment_counts)

    st.divider()

    st.subheader("Historical Alert Entries")
    selected_sentiments = st.multiselect(
        "Filter by Sentiment",
        options=df["sentiment"].unique().tolist(),
        default=df["sentiment"].unique().tolist(),
    )

    visible_cols = [c for c in DISPLAY_COLUMNS if c in df.columns]
    filtered_df = df[df["sentiment"].isin(selected_sentiments)][visible_cols]

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "id": None,
            "published": st.column_config.TextColumn("Published"),
            "feed_source": st.column_config.TextColumn("Feed Source"),
            "title": st.column_config.TextColumn("Headline"),
            "sentiment": st.column_config.TextColumn("Sentiment"),
            "final_score": st.column_config.NumberColumn("Final Score", format="%.4f"),
            "vader_compound": st.column_config.NumberColumn("VADER", format="%.4f"),
            "domain_boost": st.column_config.NumberColumn("Domain Boost", format="%.4f"),
            "link": st.column_config.LinkColumn("Article Link", display_text="Open"),
            "summary": st.column_config.TextColumn("Summary"),
            "last_seen_at": st.column_config.TextColumn("Last Seen (UTC)"),
        },
    )


if __name__ == "__main__":
    main()