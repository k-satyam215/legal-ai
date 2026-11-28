"""
legal_advisor_v2.py v4 — Final legal reasoning engine.
All ChatGPT gaps fixed:
- Law section enforcer (hard rule)
- Professional tone (no casual language)
- Structured output with risk field
- Mode separation (standard vs deep)
- Follow-up questions mandatory
- Grounded citations only
"""
import json, re, logging
from backend.core.llm import call_llm
from backend.core.security import prepare_for_prompt, sanitize_text, MAX_QUERY_CHARS, MAX_CONTEXT_CHARS
from backend.core.security import redact_sensitive_identifiers
from backend.core.injection_scanner import scan as scan_injection
from backend.core.prompts import (
    LEGAL_ADVISOR_SYSTEM, LEGAL_ADVISOR_USER,
    DEEP_ANALYSIS_SYSTEM, DEEP_ANALYSIS_USER,
)
from backend.v2.query_understanding import understand_query
from backend.v2.smart_retriever import smart_retrieve, build_optimized_context

logger = logging.getLogger(__name__)

_FALLBACK = {
    "issue": "The issue could not be assessed from the available source context.",
    "case_type": "general",
    "laws": ["Insufficient legal context"],
    "analysis": "I could not verify enough current, jurisdiction-relevant source material to assess this safely.",
    "steps": ["Check a current official source for the relevant state/UT.", "Consult a qualified lawyer about the specific facts."],
    "risk_level": "MEDIUM — unable to assess from available sources",
    "strategy": "Verify the applicable source and facts before taking legal action.",
    "notice_applicable": False,
    "follow_up_questions": ["Which state/UT and date are relevant?", "What official documents or notices do you have?"],
    "citations": [],
}

_DEEP_FALLBACK = {
    **_FALLBACK,
    "primary_law": "Insufficient legal context",
    "legal_interpretation": "The available sources do not support a case-specific legal interpretation.",
    "scenario_analysis": {
        "best_case": "Not assessed from the available sources.",
        "worst_case": "Not assessed from the available sources.",
        "edge_cases": ["State/UT and incident date may change which rules apply."],
    },
    "alternative_remedies": [],
    "risk_factors": ["Relevant current sources were not retrieved."],
    "timeline_estimate": "Not estimated; verify any deadline with an official source or qualified lawyer.",
}

_VALID_CT = {"rent","consumer","criminal","employment","general"}
_VALID_RL = {"LOW","MEDIUM","HIGH","low","medium","high"}
_REQ_STD  = {"issue","case_type","laws","analysis","steps","risk_level","strategy","notice_applicable","follow_up_questions","citations"}
_REQ_DEEP = _REQ_STD | {"primary_law","legal_interpretation","scenario_analysis","alternative_remedies","risk_factors","timeline_estimate"}

# ─── Section enforcer ─────────────────────────────────────────────────────────
_SECTION_PATTERN = re.compile(r"\b\d+[A-Za-z]?\b")

def _enforce_sections(data: dict) -> dict:
    """Hard rule: if no digit in any law entry, flag as insufficient."""
    laws = data.get("laws", [])
    if not laws:
        data["laws"] = ["Insufficient legal context"]
        return data
    has_section = any(_SECTION_PATTERN.search(l) for l in laws)
    if not has_section:
        data["laws"] = ["Insufficient legal context — no applicable sections found in retrieved documents"]
    return data

# ─── Risk normalizer ──────────────────────────────────────────────────────────
def _normalize_risk(risk_val) -> str:
    """Ensure risk field format: 'LOW — reason'"""
    if not isinstance(risk_val, str):
        return "MEDIUM — unable to assess"
    r = risk_val.strip().upper()
    if r in ("HIGH","MEDIUM","LOW"):
        return f"{r} — see analysis"
    for level in ("HIGH","MEDIUM","LOW"):
        if r.startswith(level):
            return risk_val.strip()
    return f"MEDIUM — {risk_val[:40]}"

# ─── Grounded citations ────────────────────────────────────────────────────────
def _grounded_laws(docs: list[dict]) -> list[str]:
    out, seen = [], set()
    for doc in docs:
        meta = doc.get("metadata", {})
        law, sec = meta.get("law_name",""), meta.get("section","")
        if law and law not in ("Unknown Law","Unknown",""):
            entry = f"{law}" + (f", {sec}" if sec and sec not in ("General","Full Act","Full Judgment","") else "")
            if entry not in seen: seen.add(entry); out.append(entry)
        for ref in re.findall(
            r"(?:IPC|BNS|CrPC|BNSS|TPA|CPC|Section)\s*\d+[A-Za-z]?",
            doc.get("text",""), re.I
        )[:2]:
            ref = ref.strip()
            if ref not in seen and len(ref) > 3 and law:
                seen.add(ref); out.append(f"{law}, {ref}")
    return out[:5]


def _grounded_citations(docs: list[dict]) -> list[dict]:
    """Return source references only for passages actually retrieved."""
    out, seen = [], set()
    for doc in docs:
        meta = doc.get("metadata", {})
        law = meta.get("law_name", "")
        source = meta.get("source", "")
        section = meta.get("section", "")
        key = (source, section, law)
        if not law or not source or key in seen:
            continue
        seen.add(key)
        text = doc.get("text", "").strip()
        out.append({
            "law_name": law,
            "section": section if section not in ("General", "Full Act", "Full Judgment") else "",
            "source_url": source,
            "document_date": meta.get("date", ""),
            "excerpt": text[:360],
        })
    return out[:5]

# ─── Template enrichment ──────────────────────────────────────────────────────
def _enrich(data: dict, case_type: str, is_deep: bool = False) -> dict:
    # Never fill missing legal authorities/remedies from a category template;
    # those can be stale or jurisdiction-specific. Use retrieved evidence only.
    return data

# ─── Key normalizer ────────────────────────────────────────────────────────
# prompts.py's LLM-facing JSON schema (situation_summary, legal_view, risk)
# and this module's validator schema (issue, analysis, risk_level) drifted
# apart over separate edits. Bridge the alternate key names here instead of
# silently losing real model output to the fallback-fill step below.
def _normalize_keys(data: dict, case_type: str, is_deep: bool = False) -> dict:
    if "issue" not in data and data.get("situation_summary"):
        data["issue"] = data["situation_summary"]
    if "analysis" not in data and data.get("legal_view"):
        data["analysis"] = data["legal_view"]
    if is_deep and "legal_interpretation" not in data and data.get("legal_view"):
        data["legal_interpretation"] = data["legal_view"]
    if "risk_level" not in data and data.get("risk"):
        data["risk_level"] = data["risk"]
    # case_type comes from the upstream classifier/router param — trust that
    # over the model re-guessing (or omitting) it in its own JSON.
    if case_type in _VALID_CT:
        data["case_type"] = case_type
    return data

# ─── Validate ─────────────────────────────────────────────────────────────────
def _validate(data: dict, case_type: str, docs: list[dict], is_deep: bool = False) -> dict:
    fb  = _DEEP_FALLBACK if is_deep else _FALLBACK
    req = _REQ_DEEP if is_deep else _REQ_STD

    for k in req:
        if k not in data: data[k] = fb[k]

    if data.get("case_type") not in _VALID_CT:
        data["case_type"] = case_type if case_type in _VALID_CT else "general"

    for k in ("laws","steps","follow_up_questions"):
        if not isinstance(data.get(k), list): data[k] = []
    if is_deep:
        for k in ("alternative_remedies","risk_factors"):
            if not isinstance(data.get(k), list): data[k] = []

    # Normalize risk format (LLM may return either 'risk' or 'risk_level')
    risk_src = data.get("risk_level", data.get("risk", "MEDIUM"))
    data["risk_level"] = _normalize_risk(risk_src)
    data.pop("risk", None)

    # Cap lists
    data["steps"] = data["steps"][:4] if is_deep else data["steps"][:3]
    data["follow_up_questions"] = data["follow_up_questions"][:2]
    if is_deep: data["alternative_remedies"] = data.get("alternative_remedies",[])[:3]

    # Ground laws
    grounded = _grounded_laws(docs)
    data["laws"] = grounded or ["Insufficient legal context — no citation from retrieved sources"]
    data["citations"] = _grounded_citations(docs)
    if is_deep:
        data["primary_law"] = grounded[0] if grounded else "Insufficient legal context — no primary source retrieved"
        data["scenario_analysis"] = {
            "best_case": "Not assessed. A qualified professional must review the full facts and current law.",
            "worst_case": "Not assessed. This tool does not predict case outcomes.",
            "edge_cases": [
                "Applicable rules may depend on the state/UT and incident date.",
                "The retrieved sources may not cover every amendment or exception.",
            ],
        }
        data["alternative_remedies"] = []
        data["timeline_estimate"] = "Not estimated. Verify any deadline with a current official source or qualified lawyer."

    # Enforce sections
    data = _enforce_sections(data)

    # Template enrichment
    data = _enrich(data, data["case_type"], is_deep)

    # Trim analysis to 2 sentences
    analysis = data.get("analysis","")
    sentences = re.split(r'(?<=[.!?])\s+', analysis.strip())
    max_s = 3 if is_deep else 2
    data["analysis"] = " ".join(sentences[:max_s])

    data["notice_applicable"] = bool(data.get("notice_applicable", False))
    return data

# ─── JSON parser ──────────────────────────────────────────────────────────────
def _parse(raw: str) -> dict:
    raw = raw.strip().replace("```json","").replace("```","").strip()
    try: return json.loads(raw)
    except Exception: pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try: return json.loads(m.group())
        except Exception: pass
    raise ValueError("No valid JSON in LLM response")

# ─── Standard ─────────────────────────────────────────────────────────────────
def get_legal_advice_v2(query: str, case_type: str = "general") -> dict:
    """Standard mode: fast, structured, grounded. Target: <1200ms."""
    query = redact_sensitive_identifiers(sanitize_text(query, MAX_QUERY_CHARS))
    is_inj, score = scan_injection(query)
    if is_inj:
        logger.warning(f"[LegalAdvisor] Blocked suspected prompt injection (score={score:.2f})")
        fb = dict(_FALLBACK); fb["case_type"] = case_type
        fb["issue"] = "Request could not be processed as a legal query."
        fb["analysis"] = "Please describe your legal issue in plain language."
        return _enrich(fb, case_type)
    try:
        ctx     = understand_query(query, case_type=case_type)
        docs    = smart_retrieve(ctx, final_k=3)
        if not docs:
            data = dict(_FALLBACK)
            data["case_type"] = case_type
            data["issue"] = "No approved source passage was retrieved."
            data["analysis"] = "I could not find evidence in the current legal corpus to answer this safely. Check an official source or consult a qualified lawyer."
            data["steps"] = ["Check the current primary source for your jurisdiction.", "Consult a qualified lawyer for advice about your facts."]
            return _validate(data, case_type, [], is_deep=False)
        context = build_optimized_context(docs, max_chars=900)
        raw = call_llm(
            messages=[
                {"role":"system","content":LEGAL_ADVISOR_SYSTEM},
                {"role":"user","content":LEGAL_ADVISOR_USER.format(
                    context=prepare_for_prompt(context, MAX_CONTEXT_CHARS),
                    query=prepare_for_prompt(query, MAX_QUERY_CHARS),
                    case_type=case_type)},
            ],
            temperature=0.0, max_tokens=900,
        )
        data = _parse(raw)
        data = _normalize_keys(data, case_type, is_deep=False)
        return _validate(data, case_type, docs, is_deep=False)
    except Exception as e:
        logger.error(f"[LegalAdvisor] {type(e).__name__}: {e} | raw_len={len(locals().get('raw','') or '')}")
        fb = dict(_FALLBACK); fb["case_type"] = case_type
        return _enrich(fb, case_type)

# ─── Deep ─────────────────────────────────────────────────────────────────────
def get_deep_analysis(query: str, case_type: str = "general", extra_context: str = "") -> dict:
    """Deep mode: interpretation, edge cases, alternatives. Target: <2000ms."""
    query = redact_sensitive_identifiers(sanitize_text(query, MAX_QUERY_CHARS))
    extra_context = redact_sensitive_identifiers(sanitize_text(extra_context, MAX_QUERY_CHARS))
    is_inj, score = scan_injection(query)
    if not is_inj and extra_context:
        is_inj, score = scan_injection(extra_context)
    if is_inj:
        logger.warning(f"[DeepAnalysis] Blocked suspected prompt injection (score={score:.2f})")
        fb = dict(_DEEP_FALLBACK); fb["case_type"] = case_type
        fb["issue"] = "Request could not be processed as a legal query."
        fb["analysis"] = "Please describe your legal issue in plain language."
        return _enrich(fb, case_type, is_deep=True)
    try:
        ctx     = understand_query(query, case_type=case_type)
        docs    = smart_retrieve(ctx, final_k=4)
        if not docs:
            data = dict(_DEEP_FALLBACK)
            data["case_type"] = case_type
            data["issue"] = "No approved source passage was retrieved."
            data["analysis"] = "The current corpus did not return a source that supports a legal analysis. I cannot assess scenarios or timelines from the available evidence."
            data["legal_interpretation"] = data["analysis"]
            data["scenario_analysis"] = {
                "best_case": "Not assessed from the available sources.",
                "worst_case": "Not assessed from the available sources.",
                "edge_cases": ["Jurisdiction and incident date may affect the applicable law."],
            }
            data["alternative_remedies"] = []
            data["risk_factors"] = ["Relevant legal sources were not retrieved."]
            data["timeline_estimate"] = "Not assessed from the available sources."
            data["steps"] = ["Check the current primary source for your jurisdiction.", "Consult a qualified lawyer for advice about your facts."]
            data["strategy"] = "Verify the applicable law and dates with a qualified professional."
            return _validate(data, case_type, [], is_deep=True)
        context = build_optimized_context(docs, max_chars=1200)
        raw = call_llm(
            messages=[
                {"role":"system","content":DEEP_ANALYSIS_SYSTEM},
                {"role":"user","content":DEEP_ANALYSIS_USER.format(
                    context=prepare_for_prompt(context, MAX_CONTEXT_CHARS),
                    query=prepare_for_prompt(query, MAX_QUERY_CHARS),
                    case_type=case_type,
                    extra_context=prepare_for_prompt(extra_context, MAX_QUERY_CHARS) or "None")},
            ],
            temperature=0.1, max_tokens=1500,
        )
        data = _parse(raw)
        data = _normalize_keys(data, case_type, is_deep=True)
        return _validate(data, case_type, docs, is_deep=True)
    except Exception as e:
        logger.error(f"[DeepAnalysis] {type(e).__name__}: {e} | raw_len={len(locals().get('raw','') or '')}")
        fb = dict(_DEEP_FALLBACK); fb["case_type"] = case_type
        return _enrich(fb, case_type, is_deep=True)
