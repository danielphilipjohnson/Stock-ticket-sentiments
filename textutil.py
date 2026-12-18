import hashlib
import re
from html.parser import HTMLParser
from typing import ClassVar
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "dclid", "mc_cid", "mc_eid", "igshid", "si", "spm",
    "ref", "ref_src", "_hsenc", "_hsmi",
}
MIN_CONTENT_CHARS = 500
SIMHASH_BITS = 64
SIMHASH_MAX_HAMMING = 3
ENGLISH_STOPWORD_RATIO = 0.15
PAYWALL_MARKERS = [
    "subscribe to read", "subscribe now", "subscribe to continue",
    "this article is for subscribers", "sign in to read", "login to continue",
    "paywall", "premium content", "unlock this article", "become a subscriber",
]
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "for", "on",
    "with", "at", "by", "is", "are", "was", "were", "be", "been", "it",
    "this", "that", "as", "from", "which", "will", "would", "can", "could",
    "has", "have", "had", "not", "we", "you", "they", "he", "she", "its",
    "their", "our", "about", "into", "over", "after", "before", "between",
    "per", "via", "there", "here",
}


def normalize_url(url):
    p = urlparse(url.strip())
    netloc = (p.netloc or "").lower()
    query = sorted(
        (k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS
    )
    path = p.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((p.scheme.lower(), netloc, path, "", urlencode(query), ""))


def headline_hash(headline):
    normalized = " ".join(headline.lower().split())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def simhash(text, bits=SIMHASH_BITS):
    v = [0] * bits
    words = re.findall(r"[a-z0-9]+", text.lower())
    shingles = [" ".join(words[i:i + 3]) for i in range(max(len(words) - 2, 0))]
    if not shingles:
        shingles = words or [""]
    for shingle in shingles:
        h = int(hashlib.md5(shingle.encode("utf-8")).hexdigest(), 16)
        for i in range(bits):
            v[i] += 1 if (h >> i) & 1 else -1
    fingerprint = 0
    for i in range(bits):
        if v[i] > 0:
            fingerprint |= 1 << i
    return fingerprint


def hamming(a, b):
    return (a ^ b).bit_count()


class _TextExtractor(HTMLParser):
    SKIP_TAGS: ClassVar[set[str]] = {"script", "style", "noscript", "template",
                                     "head", "nav", "footer", "header", "aside", "form"}
    SKIP_CLASS_HINTS: ClassVar[tuple[str, ...]] = ("nav", "advert", "popup", "modal", "share", "sidebar")
    MAIN_TAGS: ClassVar[set[str]] = {"main", "article"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.main_parts = []
        self._skip_stack = []
        self._main_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.MAIN_TAGS:
            self._main_depth += 1
        skip = tag in self.SKIP_TAGS
        if not skip:
            attr_text = " ".join(str(v) for _, v in attrs if v).lower()
            skip = any(hint in attr_text for hint in self.SKIP_CLASS_HINTS)
        if skip:
            self._skip_stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.MAIN_TAGS and self._main_depth:
            self._main_depth -= 1
        if self._skip_stack and self._skip_stack[-1] == tag:
            self._skip_stack.pop()

    def handle_data(self, data):
        if self._skip_stack or not data.strip():
            return
        self.parts.append(data.strip())
        if self._main_depth:
            self.main_parts.append(data.strip())


def extract_text(html):
    try:
        import trafilatura
        text = trafilatura.extract(html)
        if text:
            return text
    except ImportError:
        pass
    parser = _TextExtractor()
    parser.feed(html)
    return "\n".join(parser.main_parts or parser.parts)


def english_stopword_ratio(text):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 0.0
    return sum(1 for w in words if w in STOPWORDS) / len(words)


def content_quality_reason(text, existing_hashes=()):
    lowered = text.lower()
    for marker in PAYWALL_MARKERS:
        if marker in lowered:
            return f"paywall:{marker}"
    if len(text) < MIN_CONTENT_CHARS:
        return f"too_short:{len(text)}"
    if english_stopword_ratio(text) < ENGLISH_STOPWORD_RATIO:
        return "non_english"
    new_hash = simhash(text)
    for existing in existing_hashes:
        try:
            existing_int = int(existing, 16)
        except (ValueError, TypeError):
            continue
        if hamming(new_hash, existing_int) <= SIMHASH_MAX_HAMMING:
            return "duplicate"
    return None
