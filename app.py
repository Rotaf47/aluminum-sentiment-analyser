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