"""Intent-aware retrieval expansion with statute references only when user-specified."""
import re
from dataclasses import dataclass

# ─── Precise intent expansion ─────────────────────────────────────────────────
_INTENT_MAP: dict[str, list[str]] = {
    # Expand the issue in ordinary language. Do not inject statute numbers:
    # applicability depends on date, jurisdiction and facts.
    "lost": ["lost property missing mobile police report device block CEIR"],
    "kho": ["lost property missing mobile police report device block CEIR"],
    "stolen": ["theft stolen property police report investigation"],
    "chori": ["theft stolen property police report investigation"],
    "fraud": ["deception financial loss complaint evidence"],
    "scam": ["online scam fraud cybercrime complaint evidence"],
    "threat": ["threat personal safety police complaint"],
    "cheat": ["deception fraud money dispute evidence"],
    "fake": ["false representation fraud recruitment complaint"],
    "cyber": ["online account cybercrime financial fraud reporting"],
    "hack": ["unauthorized access digital account cybercrime complaint"],
    "harass": ["harassment safety complaint workplace or online"],
    "blackmail": ["blackmail extortion threat complaint evidence"],
    "arrest": ["arrest process police custody rights legal assistance"],
    "bail": ["bail application process court police case"],
    "deposit": ["security deposit return tenancy agreement deductions landlord tenant"],
    "rent": ["rent agreement tenancy landlord tenant"],
    "evict": ["eviction tenancy termination notice state rent control process"],
    "landlord": ["landlord tenant dispute rent agreement deposit possession"],
    "flat": ["flat tenancy rent agreement deposit possession"],
    "bijli": ["electricity disconnection utility landlord tenant safety"],
    "phone": ["mobile phone lost stolen defective product consumer issue"],
    "product": ["defective goods replacement refund consumer complaint"],
    "refund": ["refund consumer complaint service deficiency"],
    "amazon": ["ecommerce order consumer complaint refund replacement"],
    "flipkart": ["ecommerce order consumer complaint refund replacement"],
    "delivery": ["delivery failure consumer complaint order"],
    "warranty": ["warranty defective product replacement repair"],
    "defective": ["defective goods consumer complaint repair replacement refund"],
    "fired": ["employment termination worker classification notice"],
    "salary": ["unpaid salary wages employment type payroll complaint"],
    "job": ["employment dispute worker classification contract"],
    "pf": ["provident fund employer contribution EPFO complaint"],
    "resign": ["resignation notice period employment contract"],
    "layoff": ["employment layoff retrenchment classification notice"],
    "naukri": ["employment termination workplace contract"],
    "noise": ["noise nuisance public complaint local rules"],
    "water": ["water supply municipal service complaint"],
    "society": ["housing society apartment ownership resident dispute"],
    "documents": ["documents evidence contract receipts communications"],
    "money": ["money recovery civil claim agreement evidence"],
    "divorce": ["family law divorce marriage jurisdiction"],
    "property": ["property title possession tenancy civil dispute"],
    "accident": ["motor accident insurance claim police report"],
    "medical": ["medical treatment service complaint records"],
    "loan": ["loan repayment lender recovery account statement"],
}

_ANCHORS: dict[str, str] = {
    "rent": "rental agreement tenant landlord deposit termination possession",
    "consumer": "consumer complaint defective goods refund service issue commission",
    "criminal": "criminal complaint police process investigation theft fraud cybercrime",
    "employment": "employment relationship wages termination worker classification",
    "general": "civil procedure legal remedy jurisdiction limitation",
}

_NOISE = {"please","hello","hi","kindly","sir","madam","actually","basically",
          "just","want","need","help","me","tell","kya","mujhe","mere","mera",
          "karo","batao","chahiye","hai","hain","nahi","nhi","tha","the","thi",
          "aur","or","bhi","toh","to","se","ke","ka","ki","ne","par","pe"}

_AMOUNT_RE  = re.compile(r"(?:rs\.?|rupees?|₹)\s*([\d,]+)", re.I)
_SECTION_RE = re.compile(r"section\s+(\d+[\w.-]*)", re.I)
_ACT_RE     = re.compile(r"([A-Z][a-zA-Z\s]+(?:Act|Code),\s*\d{4})")
_LAW_SECTION_RE = re.compile(r"\b(IPC|BNS|BNSS|CrPC)\s*(?:section\s*)?(\d+[\w.-]*)", re.I)


@dataclass
class QueryContext:
    original: str
    cleaned: str
    case_type: str
    entities: dict
    primary_query: str
    metadata_filters: dict
    sub_queries: list[str]
    intent_keywords: list[str]


def _extract_entities(text: str) -> dict:
    e: dict = {}
    if a := _AMOUNT_RE.findall(text):
        e["amounts"] = [x.replace(",", "") for x in a]
    if s := _SECTION_RE.findall(text):
        e["sections"] = s
    if ac := _ACT_RE.findall(text):
        e["acts"] = ac
    if refs := _LAW_SECTION_RE.findall(text):
        e["law_section_refs"] = [(law.upper(), section) for law, section in refs]
    return e


def _clean(query: str) -> str:
    return " ".join(w for w in query.lower().split()
                    if w not in _NOISE and len(w) > 1)


def _expand_intent(query: str) -> list[str]:
    q = query.lower()
    expansions = []
    for trigger, terms in _INTENT_MAP.items():
        if trigger in q:
            expansions.extend(terms)
    return expansions[:3]


def _build_primary(cleaned: str, case_type: str,
                   entities: dict, expansions: list[str]) -> str:
    parts = [cleaned]
    if "sections" in entities:
        parts.append("section " + " ".join(entities["sections"]))
    if "law_section_refs" in entities:
        parts.extend(f"{law} Section {section}" for law, section in entities["law_section_refs"])
    if "acts" in entities:
        parts.extend(entities["acts"])
    # Specific intent expansion takes priority over generic category anchor —
    # prevents a weak/'general' classification from dragging retrieval
    # toward unrelated case law.
    if expansions:
        parts.append(expansions[0])
    if case_type in _ANCHORS and not (case_type == "general" and expansions):
        parts.append(_ANCHORS[case_type])
    return " ".join(parts)


def _decompose(query: str) -> list[str]:
    parts = re.split(r"\band\b|\balso\b|\bmoreover\b|\baur\b|\bplus\b",
                     query, flags=re.I)
    return [p.strip() for p in parts if len(p.strip()) > 15] if len(parts) > 1 else []


def understand_query(query: str, case_type: str = "unknown") -> QueryContext:
    """Intent-aware query understanding. <2ms. No LLM."""
    cleaned    = _clean(query)
    entities   = _extract_entities(query)
    expansions = _expand_intent(query)
    filters: dict = {}
    if case_type != "unknown":
        filters["category"] = case_type
    if "acts" in entities:
        filters["law_name_hint"] = entities["acts"][0]
    return QueryContext(
        original=query, cleaned=cleaned, case_type=case_type,
        entities=entities,
        primary_query=_build_primary(cleaned, case_type, entities, expansions),
        metadata_filters=filters,
        sub_queries=_decompose(query),
        intent_keywords=expansions,
    )
