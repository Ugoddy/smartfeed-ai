"""Live Bluesky posts and likes from Jetstream, ranked by the SmartFeed model.

Jetstream is Bluesky's public, unauthenticated JSON stream of everything happening on the
network. This module keeps the English, news-like posts, labels each with a MIND topic, adds it
to the ranking service as a new article, and counts its likes as they arrive.

Honest caveats, also shown in the dashboard:

* the model was trained on MIND news clicks, not on Bluesky; ranking posts is a demo, not a
  measured result (the measured results come from the MIND replay)
* Bluesky gives no impression data, so each like is fed to the model as a click

Filters, in order: original posts only (no replies), English, no self-applied content labels
(e.g. adult content), no blocked words, not an advert (``spam_score``), at least
``MIN_WORDS`` words, not backfilled,
topic-classifier confidence of at least ``threshold`` (casual chatter scores low and is
dropped), and finally a profanity check (``better_profanity``, ~900 words and their
obfuscated spellings), so the public demo stays clean.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field

from smartfeed.live.classifier import TopicClassifier, clean_text

log = logging.getLogger(__name__)

# v2 is recommended by Bluesky; v1 endpoints are kept as fallbacks (different message shape)
ENDPOINTS = [
    "wss://jetstream.us-east.bsky.network/xrpc/network.bsky.jetstream.subscribeEvents"
    "?collections=app.bsky.feed.post&collections=app.bsky.feed.like&kinds=commit",
    "wss://jetstream.us-west.bsky.network/xrpc/network.bsky.jetstream.subscribeEvents"
    "?collections=app.bsky.feed.post&collections=app.bsky.feed.like&kinds=commit",
    "wss://jetstream2.us-east.bsky.network/subscribe"
    "?wantedCollections=app.bsky.feed.post&wantedCollections=app.bsky.feed.like",
    "wss://jetstream1.us-west.bsky.network/subscribe"
    "?wantedCollections=app.bsky.feed.post&wantedCollections=app.bsky.feed.like",
]
POST = "app.bsky.feed.post"
LIKE = "app.bsky.feed.like"
MIN_WORDS = 8
MAX_POST_AGE_S = 3600  # older createdAt = backfilled or imported post, not live
BLOCKED_WORDS = {
    # a short safety net on top of Bluesky's own self-labels; not a full moderation system
    "porn",
    "nsfw",
    "onlyfans",
    "nude",
    "nudes",
    "xxx",
    "sex",
    "sexy",
    "fuck",
    "fucking",
    "shit",
    "cunt",
    "nigger",
    "nigga",
    "faggot",
    "retard",
    "rape",
    "kill yourself",
    "kys",
}
_WORD_RE = re.compile(r"[a-z']+")
_PROFANITY = None

# Adverts and spam. Strong signals count 2, weak ones 1; a post scoring 2+ is dropped. A price
# alone is weak, so news like "oil jumps to $85" stays.
SPAM_STRONG = re.compile(
    r"\b(stitched|replica|wholesale|buy now|shop now|order now|free shipping|promo code|"
    r"discount code|coupon|use code|link in (my )?bio|dm (me )?for|giveaway|airdrop|"
    r"limited offer|limited time|for sale|in stock|add to cart|\d{1,2}\s?% off)\b"
)
PRODUCT = r"(jersey|hoodie|t-?shirt|sneakers?|trainers|jacket|sweatshirt)"
SPAM_LISTING = re.compile(
    rf"\b{PRODUCT}\b.*\b{PRODUCT}\b|[a-z]{PRODUCT}\b"
)  # repeated / glued tags
SPAM_PRODUCT = re.compile(rf"\b(men'?s|women'?s|youth|kids'?|unisex)\b[^.]{{0,80}}\b{PRODUCT}\b")
MAX_POSTS_PER_AUTHOR_HOUR = (
    3  # advert bots repeat themselves; real accounts rarely post 4 news items an hour
)
SPAM_WEAK = re.compile(r"([$£€]\s?\d|\b(sale|deal|cheap|discount|shop|store|order|merch)\b)")
SHOP_DOMAINS = (
    "etsy.",
    "ebay.",
    "amazon.",
    "amzn.",
    "aliexpress.",
    "temu.",
    "shopify",
    "redbubble.",
    "teespring.",
    "gumroad.",
    "dhgate.",
)


def spam_score(record: dict) -> int:
    """How advert-like a post is (text phrases plus links to shop sites)."""
    text = record.get("text", "").lower()
    score = 2 * len(SPAM_STRONG.findall(text)) + min(len(SPAM_WEAK.findall(text)), 2)
    score += 2 * bool(SPAM_LISTING.search(text)) + bool(SPAM_PRODUCT.search(text))
    links = [text]
    for facet in record.get("facets") or []:
        links += [str(f.get("uri", "")) for f in facet.get("features") or []]
    embed = record.get("embed") or {}
    links.append(str((embed.get("external") or {}).get("uri", "")).lower())
    if any(d in link.lower() for link in links for d in SHOP_DOMAINS):
        score += 2
    return score


# insults and slurs missing from better_profanity's list
EXTRA_PROFANITY = [
    "dipshit",
    "dumbass",
    "jackass",
    "bollocks",
    "wanker",
    "twat",
    "scumbag",
    "rapist",
    "paedo",
    "pedo",
    "libtard",
    "retarded",
]


_LEET = str.maketrans("013457@$!", "oieastasi")


def _load_profanity() -> tuple[frozenset, tuple]:
    """better-profanity's word list (~900 entries) plus our extras: single words and phrases."""
    words: list[str] = []
    try:
        from importlib.resources import files

        words = files("better_profanity").joinpath("profanity_wordlist.txt").read_text().split("\n")
    except (ImportError, FileNotFoundError, ModuleNotFoundError):
        log.warning("better-profanity not installed: only the built-in lists are applied")
    words = [w.strip().lower() for w in words + EXTRA_PROFANITY if w.strip()]
    return frozenset(w for w in words if " " not in w), tuple(w for w in words if " " in w)


def is_profane(text: str) -> bool:
    """True if the text contains profanity, including spellings like "sh1t", "f*ck" and plurals.

    A set lookup per word (microseconds), instead of better-profanity's own matcher, which
    compares every variant of every word and took ~76 ms a post: most of the server's CPU.
    """
    global _PROFANITY
    if _PROFANITY is None:
        _PROFANITY = _load_profanity()
    single, phrases = _PROFANITY
    tokens = re.findall(r"[a-z0-9@$!*']+", text.lower())
    for tok in tokens:
        tok = tok.strip("'!")
        variants = {tok, tok.translate(_LEET)}
        if "*" in tok:
            variants |= {tok.replace("*", v) for v in "aeiou"}
        for v in list(variants):
            if len(v) > 3 and v.endswith("s") and not v.endswith("ss"):
                variants.add(v[:-1])
            if len(v) > 4 and v.endswith("es"):
                variants.add(v[:-2])
        if variants & single:
            return True
    joined = " " + " ".join(tokens) + " "
    return any(f" {p} " in joined for p in phrases)


@dataclass
class Event:
    kind: str  # "post" or "like"
    did: str = ""
    rkey: str = ""
    record: dict = field(default_factory=dict)
    subject_uri: str = ""
    time_ns: int = 0


def _time_ns(*candidates) -> int:
    """First usable timestamp among microsecond ints, ISO strings; falls back to now."""
    import pandas as pd

    for c in candidates:
        if c is None:
            continue
        try:
            if isinstance(c, int | float):
                return int(c) * 1000 if c < 1e17 else int(c)  # microseconds -> ns
            ts = pd.Timestamp(c)
            if ts.tzinfo is not None:
                ts = ts.tz_convert("UTC").tz_localize(None)
            return int(ts.value)
        except (ValueError, TypeError, OverflowError):
            continue
    return time.time_ns()


def parse_event(raw: str | bytes | dict) -> Event | None:
    """Turn one Jetstream message (v1 or v2) into a post or like ``Event``; else ``None``."""
    msg = json.loads(raw) if isinstance(raw, str | bytes) else raw
    if not isinstance(msg, dict):
        return None
    if isinstance(msg.get("payload"), dict):  # v2: {"$type": "message", "payload": {...}}
        p = msg["payload"]
        did, op, coll, rkey = p.get("did"), p.get("operation"), p.get("collection"), p.get("rkey")
        record, t = p.get("record") or {}, p.get("time")
    elif isinstance(msg.get("commit"), dict):  # v1: {"kind": "commit", "commit": {...}}
        c = msg["commit"]
        did, op, coll, rkey = msg.get("did"), c.get("operation"), c.get("collection"), c.get("rkey")
        record, t = c.get("record") or {}, msg.get("time_us")
    elif "collection" in msg and "operation" in msg:  # bare payload
        did, op, coll, rkey = msg.get("did"), msg["operation"], msg["collection"], msg.get("rkey")
        record, t = msg.get("record") or {}, msg.get("time")
    else:
        return None
    if op != "create" or not did:
        return None
    if coll == POST:
        return Event(
            "post",
            did=did,
            rkey=rkey or "",
            record=record,
            time_ns=_time_ns(record.get("createdAt"), t),
        )
    if coll == LIKE:
        uri = (record.get("subject") or {}).get("uri", "")
        if uri:
            return Event(
                "like", did=did, subject_uri=uri, time_ns=_time_ns(t, record.get("createdAt"))
            )
    return None


def rule_filter(record: dict) -> str | None:
    """Reason to drop a post before classification, or ``None`` to keep it."""
    if record.get("reply"):
        return "reply"
    langs = record.get("langs") or []
    if not any(str(lang).lower().startswith("en") for lang in langs):
        return "not_english"
    labels = record.get("labels") or {}
    if isinstance(labels, dict) and labels.get("values"):
        return "content_label"
    text = clean_text(record.get("text", "")).lower()
    words = _WORD_RE.findall(text)
    if any(w in BLOCKED_WORDS for w in words) or any(" " in b and b in text for b in BLOCKED_WORDS):
        return "blocked_word"
    if spam_score(record) >= 2:
        return "spam"
    if len(words) < MIN_WORDS:
        return "too_short"
    return None


def post_uri(did: str, rkey: str) -> str:
    return f"at://{did}/{POST}/{rkey}"


def post_url(did: str, rkey: str) -> str:
    return f"https://bsky.app/profile/{did}/post/{rkey}"


@dataclass
class LivePost:
    uri: str
    url: str
    text: str
    created_ns: int
    category: str
    subcategory: str
    confidence: float
    likes: int = 0


class LiveStore:
    """Recent kept posts plus stream statistics (thread-safe)."""

    def __init__(self, max_posts: int = 3000, max_age_s: int = 6 * 3600) -> None:
        self.posts: OrderedDict[str, LivePost] = OrderedDict()
        self.max_posts, self.max_age_s = max_posts, max_age_s
        self.lock = threading.Lock()
        self.counts: Counter = Counter()
        self.rejected: Counter = Counter()
        self.categories: Counter = Counter()
        self._kept_times: deque = deque(maxlen=20_000)
        self._like_times: deque = deque(maxlen=50_000)
        self.connected = False
        self.endpoint: str | None = None
        self.last_error: str | None = None
        self.started = time.time()
        self.last_message_at: float | None = None

    def add(self, post: LivePost) -> None:
        with self.lock:
            self.posts[post.uri] = post
            self.categories[post.category] += 1
            self._kept_times.append(time.time())
            cutoff = time.time_ns() - self.max_age_s * 10**9
            while self.posts and (
                len(self.posts) > self.max_posts
                or next(iter(self.posts.values())).created_ns < cutoff
            ):
                self.posts.popitem(last=False)

    def like(self, uri: str) -> bool:
        with self.lock:
            post = self.posts.get(uri)
            if post is None:
                return False
            post.likes += 1
            self._like_times.append(time.time())
            return True

    def recent(self, n: int = 300, max_age_min: float = 180) -> list[LivePost]:
        cutoff = time.time_ns() - int(max_age_min * 60 * 10**9)
        with self.lock:
            items = [p for p in reversed(self.posts.values()) if p.created_ns >= cutoff]
        return items[:n]

    def stats(self) -> dict:
        now = time.time()
        with self.lock:
            per_min = lambda d: sum(1 for t in d if now - t <= 60)  # noqa: E731
            return {
                "connected": self.connected,
                "endpoint": self.endpoint,
                "last_error": self.last_error,
                "uptime_seconds": round(now - self.started),
                "seconds_since_last_message": None
                if self.last_message_at is None
                else round(now - self.last_message_at, 1),
                "posts_seen": self.counts["posts_seen"],
                "posts_kept": self.counts["posts_kept"],
                "likes_seen": self.counts["likes_seen"],
                "likes_on_kept_posts": self.counts["likes_matched"],
                "kept_per_minute": per_min(self._kept_times),
                "likes_per_minute": per_min(self._like_times),
                "posts_in_memory": len(self.posts),
                "rejected": dict(self.rejected.most_common()),
                "categories": dict(self.categories.most_common()),
            }


class BlueskyConsumer:
    """Reads Jetstream in a background thread and feeds posts and likes to the service."""

    def __init__(
        self,
        service,
        classifier: TopicClassifier,
        store: LiveStore | None = None,
        threshold: float = 0.5,
        endpoints: list[str] | None = None,
    ) -> None:
        self.service = service
        self.classifier = classifier
        self.store = store or LiveStore()
        self.threshold = threshold
        self.endpoints = endpoints or ENDPOINTS
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._author_kept: dict[str, deque] = {}  # author -> times their posts were kept

    # ------------------------------------------------------------ processing
    def handle(self, raw) -> str:
        """Process one message. Returns what happened (for tests and stats)."""
        ev = parse_event(raw)
        st = self.store
        st.last_message_at = time.time()
        if ev is None:
            return "ignored"
        if ev.kind == "like":
            st.counts["likes_seen"] += 1
            if st.like(ev.subject_uri):
                st.counts["likes_matched"] += 1
                self.service.ingest([ev.subject_uri], [ev.time_ns], [True])
                return "like"
            return "like_other"
        st.counts["posts_seen"] += 1
        now = time.time_ns()
        reason = rule_filter(ev.record)
        if reason is None and ev.time_ns < now - MAX_POST_AGE_S * 10**9:
            reason = "old_post"
        ev.time_ns = min(ev.time_ns, now)  # clocks ahead of ours are clamped
        text = clean_text(ev.record.get("text", ""))
        if reason is None:
            pred = self.classifier.predict([text])[0]
            if pred.confidence < self.threshold:
                reason = "not_news_like"
            elif is_profane(text):  # last: the slowest check, on few posts
                reason = "profanity"
        if reason is None and self._author_flooding(ev.did):
            reason = "spam"
        if reason is not None:
            st.rejected[reason] += 1
            return reason
        uri = post_uri(ev.did, ev.rkey)
        self.service.register_live_article(
            uri, text, pred.category, pred.subcategory, first_seen_ns=ev.time_ns
        )
        st.add(
            LivePost(
                uri,
                post_url(ev.did, ev.rkey),
                text,
                ev.time_ns,
                pred.category,
                pred.subcategory,
                round(pred.confidence, 3),
            )
        )
        st.counts["posts_kept"] += 1
        return "kept"

    def _author_flooding(self, did: str) -> bool:
        """True if this author already had MAX_POSTS_PER_AUTHOR_HOUR posts kept in the last hour."""
        now = time.time()
        if len(self._author_kept) > 50_000:  # forget authors quiet for an hour
            self._author_kept = {a: q for a, q in self._author_kept.items() if now - q[-1] < 3600}
        q = self._author_kept.setdefault(did, deque(maxlen=MAX_POSTS_PER_AUTHOR_HOUR))
        if len(q) == MAX_POSTS_PER_AUTHOR_HOUR and now - q[0] < 3600:
            return True
        q.append(now)
        return False

    # ------------------------------------------------------------ connection
    async def _run(self) -> None:
        try:
            from websockets.asyncio.client import connect
        except ImportError:  # websockets < 14
            from websockets import connect  # type: ignore[no-redef]
        backoff = 2.0
        while not self._stop.is_set():
            for url in self.endpoints:
                if self._stop.is_set():
                    return
                try:
                    async with connect(
                        url, max_size=2**21, open_timeout=15, ping_interval=20
                    ) as ws:
                        self.store.connected, self.store.endpoint = True, url
                        self.store.last_error = None
                        backoff = 2.0
                        log.info("connected to %s", url)
                        unreadable = 0
                        async for msg in ws:
                            if self._stop.is_set():
                                return
                            try:
                                unreadable = unreadable + 1 if self.handle(msg) == "ignored" else 0
                            except Exception as exc:  # one bad message must not stop the stream
                                self.store.counts["handler_errors"] += 1
                                log.debug("message failed: %s", exc)
                            if unreadable >= 3000:  # format changed: try the next server
                                raise RuntimeError("unrecognised message format")
                except Exception as exc:
                    self.store.connected = False
                    self.store.last_error = f"{type(exc).__name__}: {exc}"[:300]
                    log.warning("Jetstream %s failed: %s", url, self.store.last_error)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=lambda: asyncio.run(self._run()), daemon=True, name="bluesky-consumer"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------- personas

PERSONAS = {
    "Sports fan": ["sports"],
    "Markets & money": ["finance"],
    "Entertainment & music": ["entertainment", "music", "tv", "movies"],
    "Health, food & lifestyle": ["health", "foodanddrink", "lifestyle", "travel"],
    "News & politics": ["news"],
    "New visitor (no history)": [],
}


def build_personas(online, per_persona: int = 30) -> dict[str, list[str]]:
    """Reading histories for demo readers: the most-clicked MIND articles in their topics."""
    art = online.art
    clicks = art.hourly.groupby("news_idx")["clicks"].sum().sort_values(ascending=False)
    cats = art.news_meta["category"].to_numpy()
    out = {}
    for name, topics in PERSONAS.items():
        idx = [i for i in clicks.index if cats[i] in topics][:per_persona] if topics else []
        out[name] = [art.news_ids[i] for i in idx]
    return out
