"""Policy for source provenance and candidate evidence in hosted retrieval."""
import re
from urllib.parse import urlsplit

SOURCE_HOSTS = frozenset({
    "indiacode.nic.in", "www.indiacode.nic.in",
    "indiankanoon.org", "www.indiankanoon.org",
    "ncrb.mha.gov.in", "www.ncrb.mha.gov.in", "cytrain.ncrb.gov.in",
})
_STOP_WORDS = frozenset({
    "that", "with", "from", "this", "have", "what", "were", "their",
    "about", "legal", "case", "could", "should", "fictional", "under",
    "explain", "information", "received", "which", "following",
})
_WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)


def approved_source_url(url: str) -> bool:
    """Accept only public HTTPS corpus URLs with a clean authority."""
    if not isinstance(url, str) or not url or any(c.isspace() or c in "\\<>()" for c in url):
        return False
    try:
        parsed = urlsplit(url)
        return (
            parsed.scheme == "https"
            and parsed.hostname in SOURCE_HOSTS
            and parsed.username is None
            and parsed.password is None
            and parsed.port in (None, 443)
            and parsed.path.startswith("/")
            and parsed.path != "/"
        )
    except ValueError:
        return False


def evidence_candidates(query: str, documents: list[dict]) -> list[dict]:
    """Screen topical overlap and provenance before showing candidate excerpts."""
    terms = set(_WORD.findall(query.casefold())) - _STOP_WORDS
    return [
        doc for doc in documents
        if approved_source_url(doc.get("metadata", {}).get("source", ""))
        and len(terms.intersection(_WORD.findall(doc.get("text", "").casefold()))) >= 2
    ]
