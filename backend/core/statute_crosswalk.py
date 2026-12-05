"""NCRB-derived crosswalk lookups for the 2023 Indian criminal-law codes.

Only answer explicit section-correspondence questions. NCRB labels these tables
"For Reference only"; a listed pair is not a claim of identical legal effect.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from unicodedata import decimal, normalize

from backend.core.security import looks_like_injection


_DATA = Path(__file__).resolve().parent / "data" / "statute_crosswalk.jsonl"
_REFERENCE_URLS = {
    "BNS": "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/SectionTableBNS.html",
    "BNSS": "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/SectionTableBNSS.html",
}
_REF_RE = re.compile(r"\b(IPC|BNS|CrPC|BNSS)\s*(?:section\s*)?(\d+[A-Za-z]?(?:\s*\(\s*\d+\s*\))*)", re.I)
_MAPPING_INTENT = re.compile(
    r"\b(correspond(?:ing)?|cross.?walk|map(?:ping)?|equivalent|replacement|"
    r"old law|new law|current section|which section|what section|vs\.?|"
    r"kaunsa|kaun sa|kis section|naya section|badla|ke badle)\b|समकक्ष|कौन\s*सी\s*धारा|के\s*बदले",
    re.I,
)


_DEVANAGARI_CODES = re.compile(
    r"(भारतीय न्याय संहिता|भारतीय दंड संहिता|भारतीय दण्ड संहिता|भारतीय नागरिक सुरक्षा संहिता|दंड प्रक्रिया संहिता|आईपीसी|बीएनएसएस|बीएनएस|सीआरपीसी)\s*(?:की\s+)?(?:धारा\s*)?"
)
_CODE_NAMES = {
    "भारतीय न्याय संहिता": "BNS", "भारतीय दंड संहिता": "IPC", "भारतीय दण्ड संहिता": "IPC",
    "भारतीय नागरिक सुरक्षा संहिता": "BNSS", "दंड प्रक्रिया संहिता": "CrPC",
    "आईपीसी": "IPC", "बीएनएसएस": "BNSS", "बीएनएस": "BNS", "सीआरपीसी": "CrPC",
}


def _normalize_query(query: str) -> str:
    normalized = normalize("NFKC", query)
    normalized = "".join(str(decimal(char)) if char.isdecimal() else char for char in normalized)
    normalized = _DEVANAGARI_CODES.sub(lambda match: " " + _CODE_NAMES[match.group(1)] + " ", normalized)
    return re.sub(r"(IPC|BNS|BNSS|CrPC)\s*धारा\s*", r"\1 section ", normalized, flags=re.I)


def _norm_section(value: str) -> str:
    return re.sub(r"\s+", "", value).upper().removesuffix("(CHANGE)")


def _section_matches(query_section: str, table_section: str) -> bool:
    if query_section == table_section:
        return True
    # A parent section may match a specific subsection in the official table.
    return "(" not in query_section and table_section.startswith(query_section + "(")


@lru_cache(maxsize=1)
def load_crosswalk() -> list[dict]:
    if not _DATA.exists():
        return []
    with _DATA.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def lookup_crosswalk(query: str, limit: int = 5) -> list[dict]:
    """Return source rows only for explicit IPC/BNS or CrPC/BNSS mapping asks."""
    if looks_like_injection(query):
        return []
    query = _normalize_query(query)
    refs = [(code.upper(), _norm_section(section)) for code, section in _REF_RE.findall(query)]
    codes = {code for code, _ in refs}
    bns_family = bool(codes & {"IPC", "BNS"})
    bnss_family = bool(codes & {"CRPC", "BNSS"})
    if bns_family and bnss_family:
        return []
    if not (bns_family or bnss_family):
        return []
    if not _MAPPING_INTENT.search(query):
        return []

    family = "BNS" if bns_family else "BNSS"
    allowed = {"IPC", "BNS"} if family == "BNS" else {"CRPC", "BNSS"}
    refs = [(code, section) for code, section in refs if code in allowed]
    if not refs:
        return []

    matches = []
    for row in load_crosswalk():
        if row.get("family") != family:
            continue
        new_section = _norm_section(row["new_section"])
        old_section = _norm_section(row["old_section"])
        if all(
            (_section_matches(section, old_section) if code in {"IPC", "CRPC"} else _section_matches(section, new_section))
            for code, section in refs
        ):
            matches.append(row)
            if len(matches) >= limit:
                break
    return matches


def _citation(row: dict) -> dict:
    new_code, old_code = row["new_code"], row["old_code"]
    excerpt = (
        f"{new_code} section {row['new_section']} — {row['new_heading']} | "
        f"{old_code} section {row['old_section']} — {row['old_heading']}. "
        f"{row['source_note']}"
    )
    return {
        "law_name": f"NCRB corresponding-section table: {new_code} / {old_code}",
        "section": f"{new_code} {row['new_section']} ↔ {old_code} {row['old_section']}",
        "source_url": row["source_url"],
        "document_date": "",
        "excerpt": excerpt[:600],
    }


def crosswalk_answer(query: str) -> dict | None:
    rows = lookup_crosswalk(query)
    if not rows:
        return None
    mappings = []
    for row in rows:
        mappings.append(
            f"NCRB table lists {row['new_code']} section {row['new_section']} "
            f"({row['new_heading'] or 'heading not provided in table'}) beside "
            f"{row['old_code']} section {row['old_section']} "
            f"({row['old_heading'] or 'heading not provided in table'})."
        )
    caveat = (
        "The NCRB table is marked 'For Reference only'. This is a section cross-reference, "
        "not confirmation that the provisions have identical ingredients, exceptions, "
        "punishment, or application. Check the full Acts and the incident date."
    )
    return {
        "issue": "Request for an official section cross-reference",
        "case_type": "criminal",
        "laws": [f"{row['new_law']} Section {row['new_section']}" for row in rows],
        "analysis": " ".join(mappings) + " " + caveat,
        "steps": [
            "Open the cited NCRB table and verify the row.",
            "Read the full current and former Act provisions; do not rely on the cross-reference alone.",
            "Confirm the incident date and any applicable transitional or saving provisions.",
        ],
        "risk_level": "MEDIUM — cross-reference only; legal applicability not assessed",
        "strategy": "Use this table as a navigation aid, then verify the full statutory text and facts.",
        "notice_applicable": False,
        "follow_up_questions": ["What is the relevant incident date and jurisdiction?"] ,
        "citations": [_citation(row) for row in rows],
    }
