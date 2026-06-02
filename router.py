"""Module 8 — Tuesday Stretch (Honors Track): Query Router.

Build a routing layer that classifies an incoming query into one of three
types and dispatches it to a different retrieval pipeline:
    factoid (rare entity, date, figure) -> BM25
    semantic (paraphrastic, descriptive) -> dense
    mixed / unknown -> hybrid (alpha=0.5)
"""

from __future__ import annotations

import re
from pathlib import Path

import weaviate
from sentence_transformers import SentenceTransformer

from retrieval_helpers import bm25_search, dense_search, hybrid_search


def _embedder_model_path() -> str:
    cache_root = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
    snapshots = sorted(path for path in cache_root.glob("*") if path.is_dir())
    if snapshots:
        return str(snapshots[-1])
    return "all-MiniLM-L6-v2"


embedder = SentenceTransformer(_embedder_model_path())

_COMMON_ACRONYMS = {
    "API",
    "APK",
    "CPU",
    "CSS",
    "DRY",
    "HTML",
    "HTML5",
    "HTTP",
    "HTTPS",
    "IOS",
    "ROM",
    "SEO",
    "SQL",
    "SSL",
    "UI",
    "URL",
    "USB",
    "WAMP",
}

_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_VERSION_RE = re.compile(r"\bv?\d+(?:\.\d+){1,}(?:[-_][A-Za-z0-9]+)*\b")
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){2,3}(?:\.x)?\b")
_DOTTED_IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*){2,}\b")
_FILE_OR_URL_RE = re.compile(r"(?:www\.|[\w-]+\.(?:com|org|net)\b|\.(?:apk|exe|htaccess)\b)")
_QUOTED_RE = re.compile(r"['\"]([^'\"]{2,})['\"]")
_CAMEL_RE = re.compile(r"\b[A-Z]?[a-z]+(?:[A-Z][a-z0-9]+){1,}[A-Za-z0-9]*\b")
_ALL_CAPS_RE = re.compile(r"\b[A-Z][A-Z0-9_-]{2,}\b")
_LETTER_DIGIT_RE = re.compile(r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9][A-Za-z0-9_-]{2,}\b")


def _has_rare_lexical_key(query: str) -> bool:
    """Detect the exact strings that usually make BM25 the right first hop."""
    if (
        _HEX_RE.search(query)
        or _VERSION_RE.search(query)
        or _IP_RE.search(query)
        or _DOTTED_IDENTIFIER_RE.search(query)
        or _FILE_OR_URL_RE.search(query)
    ):
        return True

    letter_digit_tokens = _LETTER_DIGIT_RE.findall(query)
    if any(token.upper() not in _COMMON_ACRONYMS for token in letter_digit_tokens):
        return True

    camel_tokens = _CAMEL_RE.findall(query)
    if any(len(token) >= 8 for token in camel_tokens):
        return True

    for token in _ALL_CAPS_RE.findall(query):
        if token.upper() not in _COMMON_ACRONYMS:
            return True

    return False


def classify_query(query: str) -> str:
    """Return one of "factoid", "semantic", "mixed".

    Two valid implementations are accepted (pick one and explain in
    routing_report.md):

      Rule-based: heuristics over query length, presence of named entities
      (regex for capitalized multi-word phrases), presence of digits,
      exact-phrase quotes.

      Embedding-similarity-based: maintain three labeled exemplar query sets
      (10 each); embed the incoming query; classify to the nearest exemplar
      centroid in embedding space.
    """
    query = query.strip()
    if not query:
        return "semantic"

    if _has_rare_lexical_key(query):
        return "factoid"

    quoted_phrases = _QUOTED_RE.findall(query)
    has_comparison_intent = bool(re.search(r"\b(compare|versus|vs\.?|difference|tradeoff|trade-off)\b", query, re.I))
    if quoted_phrases and has_comparison_intent:
        return "mixed"

    tokens = re.findall(r"\b[\w.+#-]+\b", query)
    titlecase_tokens = [token for token in tokens if token[:1].isupper() and token[1:].islower()]
    has_named_phrase = len(titlecase_tokens) >= 2
    has_broad_intent = bool(re.search(r"\b(how|why|what|should|can|does|is|are)\b", query, re.I))
    if has_named_phrase and has_broad_intent and has_comparison_intent and len(tokens) >= 8:
        return "mixed"

    return "semantic"


def routed_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dispatch to BM25 / dense / hybrid based on classify_query(query).

    Return the ordered list of doc_id strings, length <= k.
    """
    kind = classify_query(query)
    if kind == "factoid":
        return bm25_search(client, query, k)
    if kind == "semantic":
        return dense_search(client, query, k, embedder)
    return hybrid_search(client, query, k, embedder, alpha=0.5)
