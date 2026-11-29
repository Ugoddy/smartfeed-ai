"""SmartFeed AI dashboard: live Bluesky posts ranked by the model, plus a measured MIND replay.

Run the API first (``start-demo.command`` does both), then:
    streamlit run dashboard/app.py

The dashboard only talks to the API, so it can be hosted separately: set SMARTFEED_API_URL.
"""

from __future__ import annotations

import html
import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.environ.get("SMARTFEED_API_URL", "http://localhost:8000").rstrip("/")

try:
    from smartfeed.models.explain import FEATURE_LABELS
except ImportError:  # dashboard hosted without the package
    FEATURE_LABELS = {}

st.set_page_config(page_title="SmartFeed AI", page_icon="📰", layout="wide")

ACCENT, BASE, GOOD, BAD = "#4F8BF9", "#9AA4B2", "#2BB673", "#E5534B"
CATEGORY_COLORS = {
    "news": "#4F8BF9",
    "sports": "#2BB673",
    "finance": "#F2A93B",
    "lifestyle": "#C678DD",
    "entertainment": "#E5534B",
    "health": "#36C5C1",
    "foodanddrink": "#F07C4A",
    "travel": "#7C8CF8",
    "weather": "#56B6C2",
    "music": "#D16D9E",
    "tv": "#E06C75",
    "movies": "#BE5046",
    "autos": "#98C379",
    "video": "#61AFEF",
    "kids": "#E5C07B",
}

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem;}
.sf-card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 14px 16px;
          margin-bottom: 10px; background: rgba(128,128,128,.04);}
.sf-top {display:flex; gap:8px; align-items:center; font-size:.82rem; opacity:.85;
         margin-bottom:6px; flex-wrap: wrap;}
.sf-rank {font-weight:700; font-size:1.05rem; opacity:1; margin-right:4px;}
.sf-chip {border-radius: 999px; padding: 1px 9px; color: white; font-size: .75rem;}
.sf-text {font-size: .98rem; line-height: 1.45; margin: 4px 0 8px 0;}
.sf-why {font-size: .8rem; opacity: .8;}
.sf-up {color: #2BB673;} .sf-down {color: #E5534B;}
.sf-note {font-size: .82rem; opacity: .75;}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ API helpers
def get(path: str, **params):
    try:
        r = requests.get(f"{API}{path}", params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def post(path: str, body: dict | None = None):
    try:
        r = requests.post(f"{API}{path}", json=body or {}, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as exc:
        st.error(f"API call {path} failed: {exc}")
        return None


def chip(category: str) -> str:
    color = CATEGORY_COLORS.get(category, "#7F8C9A")
    return f'<span class="sf-chip" style="background:{color}">{html.escape(category)}</span>'


def reasons_html(reasons: list[dict] | None) -> str:
    if not reasons:
        return ""
    parts = []
    for r in reasons:
        cls, arrow = ("sf-up", "▲") if r["contribution"] > 0 else ("sf-down", "▼")
        parts.append(f'<span class="{cls}">{arrow}</span> {html.escape(r["label"])}')
    return '<div class="sf-why">Why here: ' + " · ".join(parts) + "</div>"


def ago(minutes: float) -> str:
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes:.0f} min ago"
    return f"{minutes / 60:.1f} h ago"


# ------------------------------------------------------------------ header
health = get("/health")
st.title("📰 SmartFeed AI")
st.caption(
    "A news-feed ranking model (LightGBM LambdaRank, trained on Microsoft's MIND clicks), "
    "served by a FastAPI service. Live Bluesky posts on the left tab, a measured replay of "
    "real MIND traffic on the next."
)
if health is None:
    st.error(
        f"Can't reach the SmartFeed API at {API}. Start it with start-demo.command "
        "(or `uvicorn smartfeed.serving.api:app`) and refresh."
    )
    st.stop()

tab_live, tab_replay, tab_model = st.tabs(
    ["🔴 Live now (Bluesky)", "📈 Model performance (MIND replay)", "⚙️ Model & API"]
)

# ------------------------------------------------------------------ live tab
with tab_live:
    personas = get("/live/personas") or {}
    c1, c2, c3 = st.columns([3, 1.2, 1.2])
    persona = c1.radio(
        "Rank the live posts for", list(personas) or ["Sports fan"], horizontal=True, key="persona"
    )
    k = c2.select_slider("Posts to show", [5, 10, 15, 20, 30], value=10, key="k")
    window = c3.select_slider(
        "From the last",
        [15, 30, 60, 120, 180],
        value=60,
        format_func=lambda m: f"{m} min",
        key="window",
    )
    if persona in personas and personas[persona]["topics"]:
        st.caption(
            f"Reader profile: has read {personas[persona]['history_size']} popular MIND "
            f"articles about {', '.join(personas[persona]['topics'])}."
        )
    elif persona in personas:
        st.caption("Reader profile: brand-new visitor with no reading history (cold start).")

    @st.fragment(run_every=10)
    def live_panel() -> None:
        stats = get("/live/stats")
        if stats is None:
            st.warning("The live layer isn't running on this API.")
            return
        if not stats.get("stream_enabled"):
            st.info("The Bluesky stream is turned off on this API (SMARTFEED_BLUESKY=0).")
        elif not stats["connected"]:
            st.warning(f"Connecting to Bluesky… {stats.get('last_error') or ''}")
        m = st.columns(5)
        m[0].metric("Stream", "🟢 live" if stats["connected"] else "🔴 offline")
        m[1].metric("Posts seen", f"{stats['posts_seen']:,}")
        m[2].metric(
            "News-like posts kept",
            f"{stats['posts_kept']:,}",
            f"{stats['kept_per_minute']}/min",
            delta_color="off",
        )
        m[3].metric(
            "Likes on kept posts",
            f"{stats['likes_on_kept_posts']:,}",
            f"{stats['likes_per_minute']}/min",
            delta_color="off",
        )
        m[4].metric("Posts in the ranking pool", f"{stats['posts_in_memory']:,}")

        feed = get("/live/feed", persona=persona, k=k, explain=True, max_age_min=window)
        left, right = st.columns([2.2, 1])
        with left:
            if not feed or not feed["items"]:
                st.info(
                    "Waiting for the first news-like posts… they usually arrive within a "
                    "minute of the API starting."
                )
            else:
                st.markdown(
                    f'<div class="sf-note">Top {len(feed["items"])} of {feed["candidates"]} '
                    f"posts, ranked in {feed['latency_ms']:.0f} ms. Refreshes every 10 s.</div>",
                    unsafe_allow_html=True,
                )
                for it in feed["items"]:
                    likes = f"❤️ {it['likes']}" if it["likes"] else "♡ 0"
                    st.markdown(
                        f'<div class="sf-card"><div class="sf-top">'
                        f'<span class="sf-rank">#{it["rank"]}</span>{chip(it["category"])}'
                        f"<span>{html.escape(it['subcategory'])}</span><span>·</span>"
                        f"<span>{ago(it['age_minutes'])}</span><span>·</span><span>{likes}</span>"
                        f'<span>·</span><a href="{html.escape(it["url"])}" target="_blank">'
                        f"open on Bluesky ↗</a></div>"
                        f'<div class="sf-text">{html.escape(it["text"])}</div>'
                        f"{reasons_html(it.get('reasons'))}</div>",
                        unsafe_allow_html=True,
                    )
        with right:
            cats = stats.get("categories") or {}
            if cats:
                df = pd.DataFrame({"topic": list(cats), "posts": list(cats.values())}).head(12)
                fig = go.Figure(
                    go.Bar(
                        x=df["posts"][::-1],
                        y=df["topic"][::-1],
                        orientation="h",
                        marker_color=[CATEGORY_COLORS.get(c, "#7F8C9A") for c in df["topic"][::-1]],
                    )
                )
                fig.update_layout(
                    title="Topics of kept posts", height=330, margin=dict(l=10, r=10, t=40, b=10)
                )
                st.plotly_chart(fig, width="stretch")
            rej = stats.get("rejected") or {}
            if stats["posts_seen"]:
                labels = {
                    "not_english": "Not English",
                    "reply": "Replies",
                    "too_short": "Too short",
                    "not_news_like": "Not news-like",
                    "content_label": "Content-labelled",
                    "blocked_word": "Blocked words",
                    "old_post": "Old / imported",
                }
                df = pd.DataFrame(
                    [(labels.get(r, r), n) for r, n in rej.items()]
                    + [("Kept", stats["posts_kept"])],
                    columns=["step", "posts"],
                )
                fig = go.Figure(
                    go.Bar(
                        x=df["posts"],
                        y=df["step"],
                        orientation="h",
                        marker_color=[GOOD if s == "Kept" else BASE for s in df["step"]],
                    )
                )
                fig.update_layout(
                    title="What happened to every post",
                    height=300,
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig, width="stretch")
        st.markdown(
            '<div class="sf-note">ℹ️ Posts come from Bluesky\'s public Jetstream firehose. Each '
            "one is labelled with a MIND topic by a text classifier and ranked by a model that "
            "learned from MIND news clicks, so this tab is a <b>live demo, not a measured "
            "result</b>. Likes are fed back to the model as clicks. Measured results are on the "
            "MIND replay tab.</div>",
            unsafe_allow_html=True,
        )

    live_panel()

# ------------------------------------------------------------------ replay tab
with tab_replay:
    st.markdown(
        "Every feed that MIND users saw on **Nov 15, 2019** (73,152 feeds) is replayed in time "
        "order. The service ranks each feed using only what it has seen so far, then the real "
        "clicks are revealed and scored. A *most popular in the last 24 h* ranking is scored "
        "on the same feeds for comparison."
    )
    b = st.columns([1.2, 1, 1, 3])
    speed = b[0].selectbox(
        "Speed (feeds per second)",
        [10, 25, 50, 100, 2000],
        index=2,
        format_func=lambda s: "as fast as possible" if s == 2000 else str(s),
    )
    if b[1].button("▶ Start replay", type="primary", width="stretch"):
        post("/replay/start", {"speed": speed})
    if b[2].button("■ Stop", width="stretch"):
        post("/replay/stop")

    @st.fragment(run_every=3)
    def replay_panel() -> None:
        s = get("/replay/status")
        if s is None:
            st.warning("Replay isn't available on this API (the replay file is missing).")
            return
        done = s["feeds_replayed"] / max(s["feeds_planned"] or s["feeds_total"], 1)
        state = "running" if s["running"] else ("finished" if s["feeds_replayed"] else "ready")
        st.progress(
            min(done, 1.0),
            text=(
                f"{state.capitalize()}: {s['feeds_replayed']:,} of "
                f"{(s['feeds_planned'] or s['feeds_total']):,} feeds"
                + (f" · simulated time {s['sim_time'][11:16]}" if s["sim_time"] else "")
                + (f" · {s['feeds_per_second']} feeds/s" if s["feeds_per_second"] else "")
            ),
        )
        cum = s.get("cumulative")
        if not cum:
            st.info("Press **Start replay** to begin.")
            return
        m = st.columns(4)
        for col, (key, name) in zip(
            m,
            [("auc", "AUC"), ("ndcg@10", "nDCG@10"), ("mrr", "MRR"), ("hit@3", "Click in top 3")],
            strict=True,
        ):
            model, base = cum["model"][key], cum["popular"][key]
            col.metric(name, f"{model:.3f}", f"{(model / base - 1) * 100:+.0f}% vs popular")
        hourly = pd.DataFrame(s["hourly"])
        if len(hourly):
            hourly["hour"] = pd.to_datetime(hourly["hour"])
            g1, g2 = st.columns(2)
            for col, key, name in [(g1, "ndcg@10", "nDCG@10"), (g2, "hit@3", "Click in top 3")]:
                fig = go.Figure()
                fig.add_scatter(
                    x=hourly["hour"],
                    y=hourly[f"model_{key}"],
                    name="SmartFeed model",
                    mode="lines+markers",
                    line=dict(color=ACCENT, width=3),
                )
                fig.add_scatter(
                    x=hourly["hour"],
                    y=hourly[f"popular_{key}"],
                    name="Most popular (24 h)",
                    mode="lines+markers",
                    line=dict(color=BASE, dash="dot"),
                )
                fig.update_layout(
                    title=f"{name} by hour",
                    height=320,
                    margin=dict(l=10, r=10, t=40, b=10),
                    legend=dict(orientation="h", y=-0.2),
                )
                col.plotly_chart(fig, width="stretch")
        recent = get("/replay/recent", n=1) or []
        if recent:
            f = recent[0]
            st.markdown(
                f"**Latest replayed feed**: user `{f['user_id']}` at {f['time'][11:16]}, "
                f"{f['candidates']} articles shown, {f['clicks']} clicked "
                f"(clicked articles ranked **{', '.join(map(str, f['clicked_ranks'])) or '–'}** "
                f"by the model)."
            )
            df = pd.DataFrame(f["items"])
            df["clicked"] = df["clicked"].map({True: "✅ clicked", False: ""})
            st.dataframe(
                df[["rank", "title", "category", "score", "clicked"]],
                hide_index=True,
                width="stretch",
            )

    replay_panel()

# ------------------------------------------------------------------ model tab
with tab_model:
    info = get("/model") or {}
    metrics = get("/metrics") or {}
    a = st.columns(4)
    a[0].metric("Model", info.get("model", "?").replace(".txt", ""))
    a[1].metric("Trees", info.get("trees", "?"))
    lat = metrics.get("rank_latency_ms", {})
    a[2].metric(
        "Ranking latency p50 / p95", f"{lat.get('p50') or '–'} / {lat.get('p95') or '–'} ms"
    )
    a[3].metric("Articles known to the API", f"{health['articles']:,}")
    left, right = st.columns(2)
    dev = pd.DataFrame(info.get("dev_metrics", []))
    if len(dev):
        dev = dev.sort_values("ndcg@10")
        fig = go.Figure(
            go.Bar(
                x=dev["ndcg@10"],
                y=dev["model"],
                orientation="h",
                marker_color=[ACCENT if "LambdaRank" in m else BASE for m in dev["model"]],
                text=dev["ndcg@10"].map("{:.3f}".format),
                textposition="outside",
            )
        )
        fig.update_layout(
            title="Offline result on the MIND dev day: nDCG@10",
            height=380,
            margin=dict(l=10, r=30, t=40, b=10),
        )
        left.plotly_chart(fig, width="stretch")
    imp = pd.DataFrame(info.get("feature_importance", []))
    if len(imp):
        imp = imp.head(12).iloc[::-1]
        imp["label"] = imp["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
        fig = go.Figure(
            go.Bar(x=imp["share"], y=imp["label"], orientation="h", marker_color=ACCENT)
        )
        fig.update_layout(
            title="What the model relies on (share of split gain)",
            height=380,
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_tickformat=".0%",
        )
        right.plotly_chart(fig, width="stretch")
    with st.expander("API usage counters"):
        st.json(
            {
                "requests": metrics.get("requests"),
                "events_ingested": metrics.get("events_ingested"),
                "articles_registered": metrics.get("articles_registered"),
                "uptime_seconds": metrics.get("uptime_seconds"),
            }
        )
    st.caption(
        f"API: {API} · version {health.get('version')} · code: github.com/Ugoddy/smartfeed-ai"
    )
