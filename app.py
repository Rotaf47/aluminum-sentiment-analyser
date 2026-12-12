from datetime import datetime, timezone
from difflib import SequenceMatcher
import html
import re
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
    "first_seen_at",
    "last_seen_at",
]

RSS_FEEDS = {
    "feed_1": (
        "https://www.google.com/alerts/feeds/11540807214122970254/4048384204505118009"
    ),
    "feed_2": (
        "https://www.google.com/alerts/feeds/11540807214122970254/6929968301746337878"
    ),
}

RELEVANT_METAL_TERMS = (
    "aluminum",
    "aluminium",
    "alumina",
    "smelter",
    "bauxite",
    "lme",
    "mill",
)

# Positive = Shortage / tight supply / falling inventories
SHORTAGE_POSITIVE_TERMS = {
    "shortage": 2.4,
    "deficit": 2.2,
    "tight supply": 2.2,
    "supply crunch": 2.2,
    "squeeze": 2.0,
    "squeezed": 2.0,
    "smelter cut": 2.2,
    "production cut": 2.0,
    "output cut": 2.0,
    "curb": 1.5,
    "curbs": 1.5,
    "disruption": 1.6,
    "outage": 1.8,
    "force majeure": 2.2,
    "low inventories": 1.8,
    "falling inventories": 1.8,
    "stockpile decline": 1.8,
    "decline in stockpiles": 1.8,
    "demand surge": 1.6,
    "surge": 0.8,
    "soar": 0.8,
    "rally": 0.8,
}

# Negative = Oversupply / rising output / new capacity / falling prices or buyer costs
OVERSUPPLY_NEGATIVE_TERMS = {
    "oversupply": -2.4,
    "surplus": -2.2,
    "glut": -2.4,
    "excess supply": -2.2,
    "rising supply": -2.0,
    "supply rises": -2.0,
    "output growth": -2.0,
    "higher output": -1.8,
    "output rises": -1.8,
    "output surges": -2.0,
    "production growth": -1.8,
    "production rises": -1.8,
    "ramps up": -1.6,
    "ramp up": -1.6,
    "capacity expansion": -1.8,
    "smelter restart": -1.8,
    "restarts": -1.4,
    "weak demand": -1.5,
    "prices decline": -2.2,
    "price decline": -2.2,
    "prices fall": -2.0,
    "prices drop": -2.0,
    "prices slip": -1.6,
    "weak benchmarks": -1.8,
    "slash cost": -2.0,
    "slashes cost": -2.0,
    "lower cost": -1.6,
    "lower costs": -1.6,
}

# Trade/policy terms that alone don't indicate physical shortage or oversupply
POLICY_NEUTRAL_TERMS = (
    "export duty",
    "scrap export duty",
    "import duty",
)

SHORTAGE_NEGATIONS = (
    "no shortage",
    "not a shortage",
    "averts shortage",
    "avoids shortage",
    "eases shortage",
    "easing shortage",
    "alleviates shortage",
    "verifier shortage",
    "labor shortage",
    "worker shortage",
    "amid oversupply",
    "amid surplus",
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for",
    "with", "as", "at", "by", "from", "is", "are", "was", "were",
}

SENTIMENT_COLORS = {
    "Shortage / Positive": "#16a34a",
    "Oversupply / Negative": "#dc2626",
    "Neutral": "#64748b",
}


def clean_html(raw_html: str) -> str:
    """Strip HTML markup and trailing Google Alerts sidebar snippets."""
    if not raw_html:
        return ""
    text = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
    text = re.split(
        r"\bSummary by\b|\bMore analyses\b|\b\d+\s+(?:hour|day|minute)s?\s+ago\b|\b[A-Z][a-zA-Z0-9&.'-]+\s*·",
        text,
    )[0]
    return " ".join(text.split()).strip()


def unwrap_google_url(url: str) -> str:
    """Extract destination URL from Google redirect links when present."""
    if not url:
        return ""
    parsed = urlsplit(url)
    target = parse_qs(parsed.query).get("url")
    return target[0] if target else url


def normalize_headline(title: str) -> str:
    """Normalize headlines to detect exact and near-duplicate stories across feeds."""
    text = clean_html(title).lower()
    # Strip trailing publisher name after separator
    text = re.sub(r"\s+[|\-—]\s+[a-z0-9&.'\s]+$", "", text)
    # Strip ellipses or trailing incomplete conjunctions
    text = re.sub(r"\.{2,}|…|\b(?:as|and|or|to|for|with|in|of)\s*$", "", text).strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(tokens)


def _is_similar_headline(norm_a: str, norm_b: str) -> bool:
    """Return True if two normalized headlines likely describe the same story."""
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    tokens_a = set(norm_a.split())
    tokens_b = set(norm_b.split())
    if not tokens_a or not tokens_b:
        return False
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    seq_ratio = SequenceMatcher(None, norm_a, norm_b).ratio()
    return jaccard >= 0.65 or (jaccard >= 0.50 and seq_ratio >= 0.72)


def deduplicate_entries(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact URL/title duplicates and near-duplicate headlines."""
    if df.empty:
        return df

    working = df.drop_duplicates(subset=["link", "title"], keep="first").copy()
    working["_norm_title"] = working["title"].apply(normalize_headline)

    # First drop exact normalized headline matches
    working = working.drop_duplicates(subset=["_norm_title"], keep="first").reset_index(
        drop=True
    )

    # Next drop near-duplicate headlines while keeping the first occurrence
    keep_indices = []
    kept_norms = []
    for idx, norm_title in enumerate(working["_norm_title"]):
        if any(_is_similar_headline(norm_title, prev) for prev in kept_norms):
            continue
        keep_indices.append(idx)
        kept_norms.append(norm_title)

    return working.iloc[keep_indices].drop(columns=["_norm_title"]).reset_index(
        drop=True
    )


def _contains_term(text: str, term: str) -> bool:
    """Match whole words/phrases so substrings like 'curb' don't match 'curbside'."""
    pattern = r"\b" + re.escape(term) + r"\b"
    return re.search(pattern, text) is not None


def score_commodity_bias(title: str, summary: str) -> float:
    """Compute domain adjustment (-0.75 to +0.75), weighting title 2x over summary."""
    title_clean = clean_html(title).lower()
    summary_clean = clean_html(summary).lower()
    combined = f"{title_clean}. {summary_clean}"

    # Ignore off-topic items without relevant aluminum/alumina/smelter/mill/LME context
    if not any(_contains_term(combined, metal) for metal in RELEVANT_METAL_TERMS):
        return 0.0

    # Keep trade-duty headlines neutral unless explicit supply/price terms are present
    has_policy_term = any(_contains_term(combined, term) for term in POLICY_NEUTRAL_TERMS)
    has_explicit_balance_term = any(
        _contains_term(combined, term)
        for term in (
            "shortage", "deficit", "tight supply", "supply crunch", "squeeze",
            "oversupply", "surplus", "glut", "excess supply", "weak demand",
            "prices decline", "price decline", "prices fall", "prices drop",
        )
    )
    if has_policy_term and not has_explicit_balance_term:
        return 0.0

    has_negated_shortage = any(phrase in combined for phrase in SHORTAGE_NEGATIONS)
    raw_adjustment = 0.0

    for text_part, part_weight in ((title_clean, 2.0), (summary_clean, 1.0)):
        for term, weight in SHORTAGE_POSITIVE_TERMS.items():
            if _contains_term(text_part, term):
                if (
                    term in ("shortage", "deficit", "tight supply", "supply crunch")
                    and has_negated_shortage
                ):
                    continue
                raw_adjustment += weight * part_weight

        for term, weight in OVERSUPPLY_NEGATIVE_TERMS.items():
            if _contains_term(text_part, term):
                raw_adjustment += weight * part_weight

    # Dampen secondary "tight supply" mentions when headline reports price/cost drops
    headline_drop_terms = ("decline", "fall", "drop", "slip", "slash", "slashes")
    if any(_contains_term(title_clean, t) for t in headline_drop_terms) and _contains_term(
        summary_clean, "tight supply"
    ):
        raw_adjustment -= 2.5

    if "to ease" in combined or "to a surplus" in combined:
        raw_adjustment -= 2.5

    scaled = raw_adjustment * 0.15
    return max(-0.75, min(0.75, scaled))


def classify_sentiment(score: float, domain_boost: float | None = None) -> str:
    # Keep entries without a clear supply/demand signal Neutral
    if domain_boost is not None and abs(domain_boost) < 0.05:
        return "Neutral"
    if score >= 0.05:
        return "Shortage / Positive"
    if score <= -0.05:
        return "Oversupply / Negative"
    return "Neutral"


def score_article(analyzer: SentimentIntensityAnalyzer, title: str, summary: str) -> dict:
    """Calculate VADER score, domain boost, final score, and sentiment label."""
    combined_text = f"{title}. {summary}".strip()
    vader_compound = analyzer.polarity_scores(combined_text)["compound"]
    domain_boost = score_commodity_bias(title, summary)

    if abs(domain_boost) < 0.05:
        adjusted_score = 0.0
    else:
        adjusted_score = max(-1.0, min(1.0, (0.10 * vader_compound) + domain_boost))

    return {
        "vader_compound": round(vader_compound, 4),
        "domain_boost": round(domain_boost, 4),
        "final_score": round(adjusted_score, 4),
        "sentiment": classify_sentiment(adjusted_score, domain_boost),
    }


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
            scores = score_article(analyzer, title, summary)

            rows.append({
                "feed_source": feed_label,
                "published": entry.get("published", ""),
                "title": title,
                "link": clean_link,
                **scores,
                "summary": summary,
            })

    df = pd.DataFrame(rows)
    return deduplicate_entries(df)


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
        rec.setdefault("first_seen_at", now_iso)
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
    df = pd.DataFrame(rows)
    return deduplicate_entries(df)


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

    avg_score = float(df["final_score"].mean())
    overall_label = classify_sentiment(avg_score, domain_boost=avg_score)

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
            "first_seen_at": st.column_config.TextColumn("First Seen (UTC)"),
            "last_seen_at": st.column_config.TextColumn("Last Seen (UTC)"),
        },
    )


if __name__ == "__main__":
    main()