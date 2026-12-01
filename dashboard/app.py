# ruff: noqa: E501  (inline CSS/HTML templates read better unwrapped)
"""SmartFeed AI dashboard: live Bluesky posts ranked by the model, plus a measured MIND replay.

Run the API first (``start-demo.command`` does both), then:
    streamlit run dashboard/app.py

The dashboard only talks to the API, so it can be hosted separately: set SMARTFEED_API_URL.
"""

from __future__ import annotations

import html
import os
import time

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.environ.get("SMARTFEED_API_URL", "http://localhost:8000").rstrip("/")
PUBLIC_API = os.environ.get("SMARTFEED_PUBLIC_API_URL", API).rstrip("/")  # link shown to viewers
AUTHOR = os.environ.get("SMARTFEED_AUTHOR", "Godknows Unula")
REPO = os.environ.get("SMARTFEED_REPO", "https://github.com/Ugoddy/smartfeed-ai")

try:
    from smartfeed.models.explain import FEATURE_LABELS
except ImportError:  # dashboard hosted without the package
    FEATURE_LABELS = {}

st.set_page_config(page_title="SmartFeed AI · live feed ranking", page_icon="📰", layout="wide")

# ---------------------------------------------------------------------- design tokens
BG, PANEL, BORDER = "#0B0F17", "#111723", "#1E2633"
TEXT, MUTED, FAINT = "#E6EAF0", "#8B95A7", "#5B6577"
ACCENT, BASE, GOOD, WARN, BAD = "#5B8CFF", "#64748B", "#22C55E", "#F59E0B", "#EF4444"
CATEGORY = {  # name, colour
    "news": ("News", "#5B8CFF"),
    "sports": ("Sports", "#22C55E"),
    "finance": ("Finance", "#F59E0B"),
    "lifestyle": ("Lifestyle", "#C084FC"),
    "entertainment": ("Entertainment", "#F472B6"),
    "health": ("Health", "#2DD4BF"),
    "foodanddrink": ("Food & drink", "#FB923C"),
    "travel": ("Travel", "#818CF8"),
    "weather": ("Weather", "#38BDF8"),
    "music": ("Music", "#E879F9"),
    "tv": ("TV", "#FB7185"),
    "movies": ("Movies", "#F87171"),
    "autos": ("Autos", "#A3E635"),
    "video": ("Video", "#60A5FA"),
    "kids": ("Kids", "#FACC15"),
}
SUBCATEGORY = {
    "newsus": "US news",
    "newsworld": "World",
    "newspolitics": "Politics",
    "newscrime": "Crime",
    "newsscienceandtechnology": "Science & tech",
    "newsbusiness": "Business",
    "newsgoodnews": "Good news",
    "newsoffbeat": "Offbeat",
    "newsopinion": "Opinion",
    "elections-2020-us": "Elections",
    "weathertopstories": "Top stories",
    "markets": "Markets",
    "financenews": "Finance news",
    "finance-companies": "Companies",
    "finance-real-estate": "Real estate",
    "finance-top-stocks": "Stocks",
    "personalfinance": "Personal finance",
    "football_nfl": "NFL",
    "football_ncaa": "College football",
    "basketball_nba": "NBA",
    "basketball_ncaa": "College basketball",
    "baseball_mlb": "MLB",
    "icehockey_nhl": "NHL",
    "soccer": "Football (soccer)",
    "tennis": "Tennis",
    "golf": "Golf",
    "racing": "Motor racing",
    "mma": "MMA",
    "tvnews": "TV news",
    "movienews": "Film news",
    "musicnews": "Music news",
    "celebrity": "Celebrity",
    "health-news": "Health news",
    "medical": "Medical",
    "fitness": "Fitness",
    "nutrition": "Nutrition",
    "wellness": "Wellness",
    "recipes": "Recipes",
    "foodnews": "Food news",
    "travelnews": "Travel news",
    "traveltripideas": "Trip ideas",
    "autosnews": "Car news",
    "lifestyleroyals": "Royals",
    "lifestylebuzz": "Buzz",
    "lifestylehomeandgarden": "Home & garden",
    "gaming": "Gaming",
}
PERSONA_SHORT = {
    "Sports fan": "Sports fan",
    "Markets & money": "Markets",
    "Entertainment & music": "Entertainment",
    "Health, food & lifestyle": "Lifestyle",
    "News & politics": "News",
    "New visitor (no history)": "New visitor",
}
PERSONA_ICONS = {
    "Sports fan": ":material/sports_soccer:",
    "Markets & money": ":material/trending_up:",
    "Entertainment & music": ":material/movie:",
    "Health, food & lifestyle": ":material/spa:",
    "News & politics": ":material/public:",
    "New visitor (no history)": ":material/person_add:",
}
FILTER_LABELS = {
    "reply": "Replies",
    "not_english": "Not English",
    "content_label": "Content-labelled",
    "blocked_word": "Blocked words",
    "spam": "Ads & spam",
    "too_short": "Too short",
    "old_post": "Backfilled",
    "not_news_like": "Not news-like",
    "profanity": "Profanity",
    "kept": "Kept for ranking",
}

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select {{
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important; }}
.stApp {{ background:
    radial-gradient(900px 420px at 0% -8%, rgba(91,140,255,.13), transparent 65%),
    radial-gradient(700px 380px at 100% 0%, rgba(34,197,94,.06), transparent 60%), {BG}; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] {{ display: none !important; }}
.block-container {{ max-width: 1360px; padding: 1.4rem 2.2rem 2.5rem; }}
h1, h2, h3, h4 {{ letter-spacing: -.01em; }}

/* top bar */
.sf-top {{ display:flex; justify-content:space-between; align-items:center; gap:16px;
          margin-bottom: 18px; flex-wrap: wrap; }}
.sf-brand {{ display:flex; align-items:center; gap:14px; }}
.sf-logo {{ width:44px; height:44px; border-radius:12px; display:grid; place-items:center;
           font-weight:800; color:white; font-size:17px; letter-spacing:-.02em;
           background: linear-gradient(135deg, #5B8CFF 0%, #8B5CF6 55%, #22C55E 120%);
           box-shadow: 0 6px 24px rgba(91,140,255,.35); }}
.sf-title {{ font-size: 1.45rem; font-weight: 750; color:{TEXT}; line-height:1.1; }}
.sf-sub {{ font-size: .86rem; color:{MUTED}; margin-top:3px; }}
.sf-pills {{ display:flex; gap:8px; flex-wrap:wrap; }}
.pill {{ display:inline-flex; align-items:center; gap:7px; padding:6px 12px; border-radius:999px;
        background:{PANEL}; border:1px solid {BORDER}; color:{MUTED}; font-size:.8rem;
        font-weight:500; white-space:nowrap; }}
.pill b {{ color:{TEXT}; font-weight:600; }}
.dot {{ width:8px; height:8px; border-radius:50%; background:{GOOD}; display:inline-block;
       box-shadow: 0 0 0 0 rgba(34,197,94,.6); animation: pulse 1.8s infinite; }}
.dot.off {{ background:{BAD}; animation:none; }}
@keyframes pulse {{ 0% {{ box-shadow:0 0 0 0 rgba(34,197,94,.55); }}
                   70% {{ box-shadow:0 0 0 8px rgba(34,197,94,0); }}
                   100% {{ box-shadow:0 0 0 0 rgba(34,197,94,0); }} }}

/* tabs as a segmented bar */
.stTabs [role="tablist"] {{ gap:4px; background:{PANEL}; padding:5px; border-radius:12px;
    border:1px solid {BORDER} !important; width: fit-content; box-shadow:none !important; }}
.stTabs [role="tablist"]::before, .stTabs [role="tablist"]::after,
.stTabs [data-testid="stTab"]::before, .stTabs [data-testid="stTab"]::after {{
    display:none !important; }}
.stTabs [data-testid="stTab"] {{ height:38px; padding:0 18px; border-radius:9px; color:{MUTED};
    background: transparent; border:none !important; box-shadow:none !important; }}
.stTabs [data-testid="stTab"] p {{ font-size:.9rem; font-weight:600; }}
.stTabs [data-testid="stTab"][aria-selected="true"] {{ background:#1B2332; color:{TEXT}; }}
.stTabs [data-testid="stTab"]:hover {{ color:{TEXT}; }}
.stTabs [role="tabpanel"] {{ padding-top: 18px; }}

/* panels: st.container(key="panel_...") */
[class*="st-key-panel"] {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:16px;
    padding: 16px 18px 20px; }}
.sf-h {{ font-size:.95rem; font-weight:650; color:{TEXT}; margin:0 0 2px; }}
.sf-hsub {{ font-size:.8rem; color:{MUTED}; margin-bottom:10px; }}
.sf-label {{ font-size:.72rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase;
            color:{MUTED}; }}

/* KPI cards */
.kpis {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:14px; margin: 4px 0 16px; }}
.kpi {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:16px; padding:15px 16px 12px;
       position:relative; overflow:hidden; }}
.kpi .v {{ font-size:1.75rem; font-weight:700; color:{TEXT}; margin-top:6px; line-height:1.1;
          font-variant-numeric: tabular-nums; }}
.kpi .s {{ font-size:.8rem; color:{MUTED}; margin-top:5px; }}
.kpi svg {{ position:absolute; right:12px; bottom:12px; opacity:.95; }}
.up {{ color:{GOOD}; font-weight:600; }} .down {{ color:{BAD}; font-weight:600; }}
.lift {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:.75rem;
        font-weight:650; background:rgba(34,197,94,.12); color:{GOOD}; margin-left:6px; }}

/* feed cards */
.post {{ display:flex; gap:14px; padding:14px 14px 12px; border:1px solid {BORDER};
        border-radius:14px; background:#0E1420; margin-bottom:10px; transition: border .15s; }}
.post:hover {{ border-color:#2C3850; }}
.rank {{ min-width:34px; height:34px; border-radius:10px; display:grid; place-items:center;
        font-weight:750; font-size:.95rem; color:{TEXT}; background:#1B2332; }}
.rank.top {{ background: linear-gradient(135deg,#5B8CFF,#8B5CF6); color:white; }}
.pbody {{ flex:1; min-width:0; }}
.pmeta {{ display:flex; align-items:center; gap:8px; font-size:.78rem; color:{MUTED};
         flex-wrap:wrap; }}
.chip {{ padding:2px 9px; border-radius:999px; font-size:.72rem; font-weight:650;
        color: var(--c); background: color-mix(in srgb, var(--c) 16%, transparent);
        border: 1px solid color-mix(in srgb, var(--c) 35%, transparent); }}
.ptext {{ color:{TEXT}; font-size:.95rem; line-height:1.5; margin:7px 0 9px;
         overflow-wrap:anywhere; }}
.pfoot {{ display:flex; justify-content:space-between; align-items:center; gap:10px;
         flex-wrap:wrap; }}
.why {{ display:flex; gap:6px; flex-wrap:wrap; }}
.tag {{ font-size:.72rem; color:#AEB7C5; background:#161E2B; border:1px solid {BORDER};
       padding:2px 8px; border-radius:7px; }}
.tag .a {{ font-size:.62rem; margin-right:3px; }}
.pright {{ display:flex; align-items:center; gap:12px; font-size:.78rem; color:{MUTED}; }}
.bar {{ width:70px; height:6px; border-radius:6px; background:#1B2332; overflow:hidden; }}
.bar i {{ display:block; height:100%; border-radius:6px;
         background: linear-gradient(90deg,#5B8CFF,#22C55E); }}
.pright a {{ color:{ACCENT}; text-decoration:none; font-weight:600; }}
.pright a:hover {{ text-decoration:underline; }}

/* misc */
.topics {{ display:flex; gap:6px; flex-wrap:wrap; margin:6px 0 4px; }}
.kv {{ display:flex; justify-content:space-between; font-size:.83rem; padding:6px 0;
      border-bottom:1px solid {BORDER}; color:{MUTED}; }}
.kv:last-child {{ border-bottom:none; }} .kv b {{ color:{TEXT}; font-weight:600; }}
.note {{ font-size:.8rem; color:{MUTED}; line-height:1.5; }}
.prog {{ height:8px; border-radius:8px; background:#1B2332; overflow:hidden; margin:8px 0 6px; }}
.prog i {{ display:block; height:100%; background: linear-gradient(90deg,#5B8CFF,#22C55E);
          border-radius:8px; transition: width .6s; }}
.pipe {{ display:flex; align-items:stretch; gap:8px; flex-wrap:wrap; padding-bottom:14px; }}
.step {{ flex:1; min-width:150px; background:#0E1420; border:1px solid {BORDER};
        border-radius:12px; padding:12px; }}
.step .n {{ font-size:.7rem; color:{ACCENT}; font-weight:700; letter-spacing:.06em; }}
.step .t {{ font-weight:650; color:{TEXT}; font-size:.9rem; margin-top:3px; }}
.step .d {{ font-size:.76rem; color:{MUTED}; margin-top:3px; line-height:1.4; }}
.arrow {{ align-self:center; color:{FAINT}; font-size:1.1rem; }}
table.sf {{ width:100%; border-collapse:collapse; font-size:.84rem; }}
table.sf th {{ text-align:left; color:{MUTED}; font-weight:600; font-size:.72rem;
              text-transform:uppercase; letter-spacing:.05em; padding:8px 10px;
              border-bottom:1px solid {BORDER}; }}
table.sf td {{ padding:9px 10px; border-bottom:1px solid {BORDER}; color:{TEXT}; }}
table.sf tr.hit td {{ background: rgba(34,197,94,.08); }}
table.sf td.num {{ font-variant-numeric: tabular-nums; color:{MUTED}; }}
.clicked {{ color:{GOOD}; font-weight:650; }}
.sf-foot {{ margin-top:28px; padding-top:16px; border-top:1px solid {BORDER}; display:flex;
           justify-content:space-between; font-size:.8rem; color:{FAINT}; flex-wrap:wrap; gap:8px; }}
.sf-foot a {{ color:{MUTED}; }}
div[data-testid="stSegmentedControl"] button, .stButton button {{ border-radius:10px; }}
@media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------- helpers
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


def esc(x) -> str:
    return html.escape(str(x))


def chip(category: str) -> str:
    name, color = CATEGORY.get(category, (category.title(), "#94A3B8"))
    return f'<span class="chip" style="--c:{color}">{esc(name)}</span>'


def sub_name(sub: str) -> str:
    if sub in SUBCATEGORY:
        return SUBCATEGORY[sub]
    s = sub.replace("other_", "").replace("_", " ").replace("-", " ")
    return s[:1].upper() + s[1:]


def ago(minutes: float) -> str:
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes:.0f} min ago"
    return f"{minutes / 60:.1f} h ago"


def spark(values: list[float], color: str = ACCENT, w: int = 92, h: int = 30) -> str:
    vals = [v for v in values if v is not None][-40:]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    pts = [(i * w / (len(vals) - 1), h - 3 - (v - lo) / rng * (h - 6)) for i, v in enumerate(vals)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"0,{h} {line} {w},{h}"
    gid = f"g{abs(hash((color, line))) % 10**8}"
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><defs><linearGradient id="{gid}" '
        f'x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="{color}" stop-opacity=".35"/>'
        f'<stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
        f'<polygon points="{area}" fill="url(#{gid})"/><polyline points="{line}" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/></svg>'
    )


def kpi(label: str, value: str, sub: str = "", sparkline: str = "") -> str:
    return (
        f'<div class="kpi"><div class="sf-label">{label}</div><div class="v">{value}</div>'
        f'<div class="s">{sub}</div>{sparkline}</div>'
    )


def remember(key: str, value: float | None, keep: int = 60) -> list:
    hist = st.session_state.setdefault(f"hist_{key}", [])
    if value is not None:
        hist.append(value)
        del hist[:-keep]
    return hist


def style(fig: go.Figure, title: str | None = None, height: int = 300) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#AEB7C5", size=12),
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0, xanchor="left", y=0.97)
        if title
        else None,
        margin=dict(l=6, r=10, t=44 if title else 8, b=6),
        height=height,
        legend=dict(
            orientation="h",
            y=1.12,
            x=1,
            xanchor="right",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        hoverlabel=dict(bgcolor="#1B2332", bordercolor="#2C3850", font=dict(color=TEXT)),
        bargap=0.35,
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,.05)",
        zeroline=False,
        linecolor="rgba(255,255,255,.08)",
        tickfont=dict(color=MUTED),
    )
    fig.update_yaxes(gridcolor="rgba(255,255,255,.05)", zeroline=False, tickfont=dict(color=MUTED))
    return fig


CHART = {"displayModeBar": False}


def section(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="sf-h">{esc(title)}</div>'
        + (f'<div class="sf-hsub">{sub}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------- header
health = get("/health")
if health is None:
    st.markdown(
        '<div class="sf-top"><div class="sf-brand"><div class="sf-logo">SF</div><div>'
        '<div class="sf-title">SmartFeed AI</div></div></div></div>',
        unsafe_allow_html=True,
    )
    st.error(
        f"Can't reach the SmartFeed API at {API}. Start it with start-demo.command "
        "(or `uvicorn smartfeed.serving.api:app`) and refresh this page."
    )
    st.stop()

info = get("/model") or {}
stats0 = get("/live/stats") or {}
live_on = bool(stats0.get("connected"))
st.markdown(
    f"""
<div class="sf-top">
  <div class="sf-brand"><div class="sf-logo">SF</div><div>
    <div class="sf-title">SmartFeed AI</div>
    <div class="sf-sub">Personalised feed ranking · LightGBM LambdaRank trained on Microsoft MIND ·
    served by FastAPI</div></div></div>
  <div class="sf-pills">
    <span class="pill"><span class="dot{"" if live_on else " off"}"></span>
      Bluesky stream <b>{"live" if live_on else "offline"}</b></span>
    <span class="pill">Model <b>{info.get("trees", "–")} trees · {len(info.get("features", []))} features</b></span>
    <span class="pill">Posts ranked <b>{stats0.get("posts_kept", 0):,}</b></span>
    <span class="pill">API <b>v{esc(health.get("version", "?"))}</b></span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

tab_live, tab_replay, tab_model = st.tabs(
    [
        ":material/sensors: Live feed",
        ":material/monitoring: Model performance",
        ":material/hub: Model & system",
    ]
)

# ---------------------------------------------------------------------- live tab
with tab_live:
    personas = get("/live/personas") or {}
    names = list(personas) or ["Sports fan"]
    c1, c2 = st.columns([4.4, 1.1], vertical_alignment="bottom")
    persona = (
        c1.segmented_control(
            "Rank the live posts for",
            names,
            default=names[0],
            key="persona",
            format_func=lambda n: f"{PERSONA_ICONS.get(n, '')} {PERSONA_SHORT.get(n, n)}",
        )
        or names[0]
    )
    window = c2.selectbox(
        "Posts from the last",
        [15, 30, 60, 120, 180],
        index=2,
        format_func=lambda m: f"{m} minutes",
        key="window",
    )

    @st.fragment(run_every=10)
    def live_panel() -> None:
        stats = get("/live/stats")
        if stats is None:
            st.warning("The live layer isn't running on this API.")
            return
        feed = get("/live/feed", persona=persona, k=12, explain=True, max_age_min=window)
        metrics = get("/metrics") or {}
        lat = metrics.get("rank_latency_ms", {})
        # sparkline histories (one point per refresh)
        seen = stats["posts_seen"]
        prev = st.session_state.get("prev_seen")
        st.session_state["prev_seen"] = (seen, time.time())
        rate = None
        if prev and time.time() - prev[1] > 1:
            rate = (seen - prev[0]) / (time.time() - prev[1]) * 60
        h_seen = remember("seen_rate", rate)
        h_kept = remember("kept", stats["kept_per_minute"])
        h_likes = remember("likes", stats["likes_per_minute"])
        h_lat = remember("lat", feed.get("latency_ms") if feed else None)
        keep_rate = stats["posts_kept"] / max(stats["posts_seen"], 1)
        st.markdown(
            '<div class="kpis">'
            + kpi(
                "Posts scanned",
                f"{seen:,}",
                f"{h_seen[-1]:,.0f} per min" if h_seen else "since the API started",
                spark(h_seen, "#94A3B8"),
            )
            + kpi(
                "News-like posts kept",
                f"{stats['posts_kept']:,}",
                f"{stats['kept_per_minute']} per min · {keep_rate:.0%} pass the filters",
                spark(h_kept, ACCENT),
            )
            + kpi(
                "Likes captured",
                f"{stats['likes_on_kept_posts']:,}",
                f"{stats['likes_per_minute']} per min · fed back as clicks",
                spark(h_likes, "#F472B6"),
            )
            + kpi(
                "Ranking latency",
                f"{feed['latency_ms']:.0f} ms" if feed and feed.get("items") else "–",
                f"p95 {lat.get('p95') or '–'} ms across all requests",
                spark(h_lat, GOOD),
            )
            + "</div>",
            unsafe_allow_html=True,
        )

        left, right = st.columns([2.15, 1], gap="medium")
        with left, st.container(key="panel_feed"):
            n = feed["candidates"] if feed else 0
            section(
                f"Ranked for: {persona}",
                f"Top {len(feed['items']) if feed else 0} of {n} live posts from the last "
                f"{window} minutes · refreshes every 10 s",
            )
            if not feed or not feed["items"]:
                st.info(
                    "Waiting for the first news-like posts. They usually arrive within a "
                    "minute of the API starting."
                )
            else:
                scores = [it["score"] for it in feed["items"]]
                lo, hi = min(scores), max(scores)
                cards = []
                for it in feed["items"]:
                    pct = 100 if hi == lo else 15 + 85 * (it["score"] - lo) / (hi - lo)
                    why = "".join(
                        f'<span class="tag"><span class="a {"up" if r["contribution"] > 0 else "down"}">'
                        f"{'▲' if r['contribution'] > 0 else '▼'}</span>{esc(r['label'])}</span>"
                        for r in (it.get("reasons") or [])
                    )
                    likes = (
                        f'<span style="color:#F472B6">♥ {it["likes"]}</span>'
                        if it["likes"]
                        else "♡ 0"
                    )
                    cards.append(
                        f'<div class="post"><div class="rank{" top" if it["rank"] <= 3 else ""}">'
                        f'{it["rank"]}</div><div class="pbody"><div class="pmeta">'
                        f"{chip(it['category'])}<span>{esc(sub_name(it['subcategory']))}</span>"
                        f"<span>·</span><span>{ago(it['age_minutes'])}</span></div>"
                        f'<div class="ptext">{esc(it["text"])}</div><div class="pfoot">'
                        f'<div class="why">{why}</div><div class="pright">{likes}'
                        f'<span title="Model score relative to this feed"><div class="bar">'
                        f'<i style="width:{pct:.0f}%"></i></div></span>'
                        f'<a href="{esc(it["url"])}" target="_blank">Open ↗</a></div></div>'
                        f"</div></div>"
                    )
                st.markdown("".join(cards), unsafe_allow_html=True)

        with right:
            with st.container(key="panel_reader"):
                p = personas.get(persona, {})
                section("Reader profile")
                if p.get("topics"):
                    st.markdown(
                        f'<div class="topics">{"".join(chip(t) for t in p["topics"])}</div>'
                        f'<div class="note">Has read the {p["history_size"]} most-clicked MIND '
                        "articles in these topics. The model ranks each post by how well it fits "
                        "this history, how fresh it is and how it's performing right now.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="note">A brand-new visitor with no reading history '
                        "(cold start). With nothing to personalise on, the model leans on "
                        "freshness and live engagement.</div>",
                        unsafe_allow_html=True,
                    )
            cats = stats.get("categories") or {}
            if cats:
                with st.container(key="panel_topics"):
                    section("Topic mix", "Kept posts by MIND topic")
                    items = list(cats.items())[:9]
                    fig = go.Figure(
                        go.Pie(
                            labels=[CATEGORY.get(c, (c, ""))[0] for c, _ in items],
                            values=[v for _, v in items],
                            hole=0.62,
                            sort=False,
                            marker=dict(
                                colors=[CATEGORY.get(c, ("", "#94A3B8"))[1] for c, _ in items],
                                line=dict(color=PANEL, width=2),
                            ),
                            textinfo="none",
                            hovertemplate="%{label}: %{value} posts<extra></extra>",
                        )
                    )
                    fig.add_annotation(
                        text=f"<b>{sum(cats.values()):,}</b><br>posts",
                        showarrow=False,
                        font=dict(size=15, color=TEXT),
                    )
                    style(fig, height=230).update_layout(
                        legend=dict(
                            orientation="v", x=1.02, y=0.5, xanchor="left", yanchor="middle"
                        ),
                        margin=dict(l=0, r=0, t=4, b=4),
                    )
                    st.plotly_chart(fig, config=CHART, width="stretch")
            if stats["posts_seen"]:
                with st.container(key="panel_funnel"):
                    section(
                        "What happened to every post",
                        "Filters run in order; only news-like posts are ranked",
                    )
                    rej = dict(stats.get("rejected") or {})
                    order = list(FILTER_LABELS)  # pipeline order, top to bottom
                    rows = sorted(
                        rej.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99
                    )
                    rows = [("kept", stats["posts_kept"])] + rows[::-1]  # plotly: first = bottom
                    fig = go.Figure(
                        go.Bar(
                            x=[v for _, v in rows],
                            y=[FILTER_LABELS.get(k, k) for k, _ in rows],
                            orientation="h",
                            marker_color=[GOOD if k == "kept" else "#334155" for k, _ in rows],
                            text=[f"{v / stats['posts_seen']:.0%}" for _, v in rows],
                            textposition="outside",
                            cliponaxis=False,
                            hovertemplate="%{y}: %{x:,} posts<extra></extra>",
                        )
                    )
                    style(fig, height=40 + 30 * len(rows)).update_xaxes(
                        visible=False, range=[0, max(v for _, v in rows) * 1.25]
                    )
                    st.plotly_chart(fig, config=CHART, width="stretch")
            with st.container(key="panel_stream"):
                section("Stream health")
                since = stats.get("seconds_since_last_message")
                up = stats.get("uptime_seconds", 0)
                st.markdown(
                    f'<div class="kv"><span>Source</span><b>Bluesky Jetstream</b></div>'
                    f'<div class="kv"><span>Status</span><b>{"Connected" if stats["connected"] else "Reconnecting"}</b></div>'
                    f'<div class="kv"><span>Last message</span><b>{"–" if since is None else f"{since:.0f} s ago"}</b></div>'
                    f'<div class="kv"><span>Uptime</span><b>{up // 3600:.0f} h {up % 3600 // 60:.0f} min</b></div>'
                    f'<div class="kv"><span>Posts in ranking pool</span><b>{stats["posts_in_memory"]:,}</b></div>',
                    unsafe_allow_html=True,
                )
                if not stats.get("stream_enabled"):
                    st.caption(
                        "The Bluesky stream is turned off on this API (SMARTFEED_BLUESKY=0)."
                    )
                elif stats.get("last_error") and not stats["connected"]:
                    st.caption(f"Last error: {stats['last_error']}")

        st.markdown(
            '<div class="note" style="margin-top:8px">Live demo: Bluesky posts are ranked by a '
            "model trained on MIND news clicks, so this tab shows the system working on real, "
            "unseen content but can't be scored (Bluesky publishes no impressions). The measured "
            "results are on the <b>Model performance</b> tab.</div>",
            unsafe_allow_html=True,
        )

    live_panel()

# ---------------------------------------------------------------------- replay tab
with tab_replay:
    top_l, top_r = st.columns([2.4, 1.6], vertical_alignment="bottom")
    with top_l:
        section(
            "Replaying a real day of news-feed traffic",
            "All 73,152 feeds MIND users saw on Nov 15, 2019, replayed in time order. The model "
            "ranks each feed using only what it has seen so far, then the real clicks are "
            "revealed and scored. A <i>most popular in the last 24 h</i> ranking is scored on "
            "the same feeds for comparison.",
        )
    with top_r:
        b1, b2, b3 = st.columns([1.5, 1, 1], vertical_alignment="bottom")
        speed = (
            b1.segmented_control(
                "Feeds per second",
                [10, 50, 200, 2000],
                default=50,
                format_func=lambda s: "Max" if s == 2000 else str(s),
                key="speed",
            )
            or 50
        )
        if b2.button("Start", icon=":material/play_arrow:", type="primary", width="stretch"):
            post("/replay/start", {"speed": speed})
        if b3.button("Stop", icon=":material/stop:", width="stretch"):
            post("/replay/stop")

    @st.fragment(run_every=3)
    def replay_panel() -> None:
        s = get("/replay/status")
        if s is None:
            st.warning("Replay isn't available on this API (the replay file is missing).")
            return
        planned = s["feeds_planned"] or s["feeds_total"]
        done = s["feeds_replayed"] / max(planned, 1)
        state = "Running" if s["running"] else ("Finished" if s["feeds_replayed"] else "Ready")
        clock = f"{s['sim_time'][11:16]} on Nov 15, 2019" if s["sim_time"] else "not started"
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;font-size:.82rem;color:{MUTED};'
            f'margin-top:6px"><span><b style="color:{TEXT}">{state}</b> · {s["feeds_replayed"]:,} '
            f"of {planned:,} feeds · simulated clock {clock}</span><span>"
            f"{(str(s['feeds_per_second']) + ' feeds/s') if s['feeds_per_second'] else ''}</span>"
            f'</div><div class="prog"><i style="width:{min(done, 1) * 100:.1f}%"></i></div>',
            unsafe_allow_html=True,
        )
        cum = s.get("cumulative")
        if not cum:
            st.info(
                "Press **Start** to replay the day. At 50 feeds per second the first hours "
                "take about a minute; the whole day takes about 25 minutes."
            )
            return
        cards = []
        for key, name in [
            ("auc", "AUC"),
            ("ndcg@10", "nDCG@10"),
            ("mrr", "MRR"),
            ("hit@3", "Click in top 3"),
        ]:
            m, b = cum["model"][key], cum["popular"][key]
            hist = [h[f"model_{key}"] for h in s["hourly"]]
            lift = (m / b - 1) * 100 if b else 0
            cards.append(
                kpi(
                    name,
                    f"{m:.3f}" if key != "hit@3" else f"{m:.0%}",
                    f'Popular baseline {b:.3f}<span class="lift">+{lift:.0f}%</span>'
                    if key != "hit@3"
                    else f'Popular baseline {b:.0%}<span class="lift">+{lift:.0f}%</span>',
                    spark(hist, ACCENT),
                )
            )
        st.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)

        hourly = pd.DataFrame(s["hourly"])
        if len(hourly):
            hourly["hour"] = pd.to_datetime(hourly["hour"])
            g1, g2 = st.columns(2, gap="medium")
            for col, key, name, panel in [
                (g1, "ndcg@10", "Ranking quality (nDCG@10) by hour", "a"),
                (g2, "hit@3", "Feeds with a click in the top 3", "b"),
            ]:
                with col, st.container(key=f"panel_chart_{panel}"):
                    fig = go.Figure()
                    fig.add_scatter(
                        x=hourly["hour"],
                        y=hourly[f"popular_{key}"],
                        name="Most popular (24 h)",
                        mode="lines",
                        line=dict(color=BASE, width=2, dash="dot"),
                    )
                    fig.add_scatter(
                        x=hourly["hour"],
                        y=hourly[f"model_{key}"],
                        name="SmartFeed model",
                        mode="lines+markers",
                        line=dict(color=ACCENT, width=3, shape="spline"),
                        marker=dict(size=5),
                        fill="tonexty",
                        fillcolor="rgba(91,140,255,.10)",
                    )
                    style(fig, name, height=300).update_xaxes(tickformat="%H:%M")
                    if key == "hit@3":
                        fig.update_yaxes(tickformat=".0%")
                    st.plotly_chart(fig, config=CHART, width="stretch")
        recent = get("/replay/recent", n=1) or []
        if recent:
            f = recent[0]
            with st.container(key="panel_latest"):
                ranks = ", ".join(f"#{r}" for r in f["clicked_ranks"]) or "none"
                section(
                    "Latest replayed feed",
                    f"User {esc(f['user_id'])} at {f['time'][11:16]} · {f['candidates']} "
                    f"articles shown · clicked: {ranks} in the model's order",
                )
                rows = "".join(
                    f'<tr class="{"hit" if it["clicked"] else ""}"><td class="num">{it["rank"]}</td>'
                    f"<td>{esc(it.get('title') or it['news_id'])}</td>"
                    f'<td>{chip(it.get("category") or "")}</td><td class="num">{it["score"]:.2f}</td>'
                    f"<td>{'<span class=clicked>✓ clicked</span>' if it['clicked'] else ''}</td></tr>"
                    for it in f["items"]
                )
                st.markdown(
                    f'<table class="sf"><tr><th>Rank</th><th>Headline</th><th>Topic</th>'
                    f"<th>Score</th><th></th></tr>{rows}</table>",
                    unsafe_allow_html=True,
                )

    replay_panel()

# ---------------------------------------------------------------------- model tab
with tab_model:
    metrics = get("/metrics") or {}
    lat = metrics.get("rank_latency_ms", {})
    dev = pd.DataFrame(info.get("dev_metrics", []))
    best = dev[dev["model"].str.contains("LambdaRank")].iloc[0] if len(dev) else None
    pop = dev[dev["model"] == "Most popular (last 24 h)"]
    pop = pop.iloc[0] if len(pop) else None
    st.markdown(
        '<div class="kpis">'
        + kpi(
            "Test-day AUC",
            f"{best['auc']:.3f}" if best is not None else "–",
            f"vs {pop['auc']:.3f} for most popular" if pop is not None else "",
        )
        + kpi(
            "Test-day nDCG@10",
            f"{best['ndcg@10']:.3f}" if best is not None else "–",
            f"+{(best['ndcg@10'] / pop['ndcg@10'] - 1) * 100:.0f}% over most popular"
            if best is not None and pop is not None
            else "",
        )
        + kpi(
            "Feeds evaluated",
            f"{int(best['impressions']):,}" if best is not None else "–",
            "a full day the model never saw",
        )
        + kpi(
            "Ranking latency",
            f"{lat.get('p50') or '–'} ms",
            f"median · p95 {lat.get('p95') or '–'} ms, with explanations",
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    with st.container(key="panel_pipeline"):
        section("How it works")
        steps = [
            ("01", "Data", "MIND-small: 157k impressions, 5.8M candidate rows, 65k articles"),
            (
                "02",
                "Features",
                f"{len(info.get('features', [])) or 26} leak-free features: history affinity, text & entity "
                "similarity, live CTR, freshness",
            ),
            ("03", "Model", "LightGBM LambdaRank, tuned with time-aware validation"),
            (
                "04",
                "Serving",
                "FastAPI: online features identical to training, SHAP reasons, "
                "live popularity updates",
            ),
            ("05", "Live layer", "Bluesky Jetstream posts, topic classifier, real-day replay"),
        ]
        st.markdown(
            '<div class="pipe">'
            + '<div class="arrow">→</div>'.join(
                f'<div class="step"><div class="n">{n}</div><div class="t">{t}</div>'
                f'<div class="d">{d}</div></div>'
                for n, t, d in steps
            )
            + "</div>",
            unsafe_allow_html=True,
        )
    st.write("")
    left, right = st.columns(2, gap="medium")
    if len(dev):
        with left, st.container(key="panel_board"):
            d = dev.sort_values("ndcg@10")
            fig = go.Figure(
                go.Bar(
                    x=d["ndcg@10"],
                    y=d["model"],
                    orientation="h",
                    marker_color=[ACCENT if "LambdaRank" in m else "#334155" for m in d["model"]],
                    text=d["ndcg@10"].map("{:.3f}".format),
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y}: %{x:.4f}<extra></extra>",
                )
            )
            style(fig, "Leaderboard on the held-out day (nDCG@10)", height=360)
            fig.update_xaxes(range=[0, d["ndcg@10"].max() * 1.15])
            st.plotly_chart(fig, config=CHART, width="stretch")
    imp = pd.DataFrame(info.get("feature_importance", []))
    if len(imp):
        with right, st.container(key="panel_importance"):
            imp = imp.head(10).iloc[::-1]
            imp["label"] = imp["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
            fig = go.Figure(
                go.Bar(
                    x=imp["share"],
                    y=imp["label"],
                    orientation="h",
                    marker=dict(color=imp["share"], colorscale=[[0, "#334155"], [1, ACCENT]]),
                    text=imp["share"].map("{:.0%}".format),
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y}: %{x:.1%}<extra></extra>",
                )
            )
            style(fig, "What the model relies on (share of split gain)", height=360)
            fig.update_xaxes(tickformat=".0%", range=[0, imp["share"].max() * 1.18])
            st.plotly_chart(fig, config=CHART, width="stretch")
    with st.container(key="panel_api"):
        section("API", f"Live at {esc(PUBLIC_API)} · interactive docs at /docs")
        reqs = metrics.get("requests") or {}
        st.markdown(
            f'<div class="kv"><span>POST /rank: rank candidates for a user, with reasons</span>'
            f"<b>{reqs.get('rank', 0):,} calls</b></div>"
            f'<div class="kv"><span>POST /events: report clicks, popularity updates live</span>'
            f"<b>{metrics.get('events_ingested', 0):,} events</b></div>"
            f'<div class="kv"><span>GET /live/feed · /replay/status: this dashboard</span>'
            f"<b>{metrics.get('articles_registered', 0):,} live posts registered</b></div>"
            f'<div class="kv"><span>Uptime</span><b>{metrics.get("uptime_seconds", 0) / 60:.0f} min</b></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    f'<div class="sf-foot"><span>Built by <b style="color:{MUTED}">{esc(AUTHOR)}</b> · '
    f'<a href="{esc(REPO)}" target="_blank">{esc(REPO.replace("https://", ""))}</a></span>'
    "<span>Data: Microsoft MIND (research use) · Bluesky Jetstream (public firehose)</span></div>",
    unsafe_allow_html=True,
)
