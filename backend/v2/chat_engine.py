"""Retrieval-grounded Hinglish chat with per-session memory and follow-ups."""
import re, logging
from backend.core.config import LLM_PROVIDER
from backend.core.llm import call_llm
from backend.v2.legal_advisor_v2 import get_deep_analysis
from backend.core.security import prepare_for_prompt, sanitize_text, redact_sensitive_identifiers, MAX_QUERY_CHARS, MAX_HISTORY_CHARS
from backend.core.injection_scanner import scan as scan_injection
from backend.core.prompts import CHAT_SYSTEM, CHAT_USER
from backend.core.statute_crosswalk import crosswalk_answer
from backend.v2.memory import format_history_for_llm, is_followup, get_memory
from backend.v2.query_understanding import understand_query
from backend.v2.smart_retriever import smart_retrieve, build_optimized_context

logger = logging.getLogger(__name__)

_INTENTS: list[tuple[str, list[str]]] = [
    ("phone_stolen",    ["phone chori","mobile chori","chheen liya","snatched","phone stolen"]),
    ("phone_lost",      ["phone kho","mobile kho","phone lost","phone nahi mila","gum ho"]),
    ("deposit_refund",  ["deposit nahi","security deposit","kiraya wapas","deposit return"]),
    ("consumer_complaint", ["consumer complaint","refund nahi","defective","amazon nahi","flipkart nahi","wrong product"]),
    ("salary_unpaid",   ["salary nahi","payment nahi","wages nahi","paisa nahi diya","salary due"]),
    ("fir_refused",     ["fir nahi","police nahi sun","complaint nahi li","fir refuse"]),
    ("eviction",        ["evict","ghar se nikal","bijli band","khali karo","forceful eviction"]),
    ("cyber_fraud",     ["online fraud","cyber fraud","upi fraud","bank se paisa","otp diya","online scam"]),
    ("documents",       ["kaunse documents","papers chahiye","kya proof","documents list"]),
]

_DEEP_RE = re.compile(
    r"(section|law|act|ipc|crpc|bnss|legal notice|court|sue|rights kya|"
    r"compensation|damages|magistrate|advocate|vakil|high court|procedure|kab tak)", re.I)


def _detect_intent(msg: str) -> str | None:
    m = msg.lower()
    for intent, patterns in _INTENTS:
        if any(p in m for p in patterns): return intent
    return None


def _citations_from_docs(docs: list[dict]) -> list[dict]:
    citations, seen = [], set()
    for doc in docs:
        meta = doc.get("metadata", {})
        law = meta.get("law_name", "")
        source = meta.get("source", "")
        section = meta.get("section", "")
        key = (law, source, section)
        if not law or not source or key in seen:
            continue
        seen.add(key)
        citations.append({
            "law_name": law,
            "section": section if section not in ("General", "Full Act", "Full Judgment") else "",
            "source_url": source,
            "document_date": meta.get("date", ""),
            "excerpt": doc.get("text", "")[:360],
        })
    return citations[:5]


def chat_response(message: str, history: list[dict],
                  case_type: str = "general", session_id: str = "default") -> dict:
    try:
        message = redact_sensitive_identifiers(sanitize_text(message, MAX_QUERY_CHARS))
        history = [{**turn, "content": redact_sensitive_identifiers(turn.get("content", ""))} for turn in history]
        is_inj, score = scan_injection(message)
        if is_inj:
            logger.warning(f"[Chat] Blocked suspected prompt injection (score={score:.2f})")
            return {"reply":"I can only help with legal questions. Please describe your legal issue in plain language.",
                    "quick_card":None,"needs_deep_advice":False,"suggested_action":None,"detected_intent":None}
        # Known intents are labels only. They never trigger hard-coded legal
        # advice; every legal response must pass through retrieval.
        intent = _detect_intent(message)
        # Official section correspondence tables are a deterministic citation
        # source for explicit IPC/BNS or CrPC/BNSS mapping questions.
        mapped = crosswalk_answer(message)
        if mapped:
            return {
                "reply": mapped["analysis"],
                "quick_card": None,
                "needs_deep_advice": False,
                "suggested_action": None,
                "detected_intent": "statute_crosswalk",
                "citations": mapped["citations"],
            }

        if LLM_PROVIDER == "retrieval":
            evidence = get_deep_analysis(message, case_type=case_type)
            return {
                "reply": evidence["analysis"] if evidence["citations"] else
                    "Is sawal ke liye source corpus mein kaafi evidence nahi mila. Aap exact Act, section ya state/UT bata sakte hain.",
                "quick_card": None,
                "needs_deep_advice": False,
                "suggested_action": None,
                "detected_intent": intent,
                "citations": evidence["citations"],
            }

        # 2. Format history
        hist_text = format_history_for_llm(history, max_turns=4)
        followup  = is_followup(message, history)

        # 3. Inject case state context for follow-ups
        mem = get_memory()
        ctx = mem.get_context(session_id)
        case_state_ctx = ctx.get("case_state","")
        if case_state_ctx and followup:
            enhanced_msg = f"[Context: {case_state_ctx}]\n\nQuestion: {message}"
        else:
            enhanced_msg = message

        # Retrieve evidence for chat as well as the structured advisor. Empty
        # retrieval is an abstention condition; it is not sent to the LLM.
        ctx = understand_query(enhanced_msg, case_type=case_type)
        docs = smart_retrieve(ctx, final_k=3)
        if not docs:
            reply = "Mujhe available corpus mein is sawal ko support karne wala source nahi mila. Main section ya legal process guess nahi karunga. Official source ya qualified lawyer se verify karein."
            return {
                "reply": reply,
                "quick_card": None,
                "needs_deep_advice": False,
                "suggested_action": None,
                "detected_intent": intent,
                "citations": [],
            }
        context = build_optimized_context(docs, max_chars=900)
        citations = _citations_from_docs(docs)

        # 4. LLM call
        raw = call_llm(
            messages=[
                {"role":"system","content":CHAT_SYSTEM},
                {"role":"user","content":CHAT_USER.format(
                    history=prepare_for_prompt(hist_text, MAX_HISTORY_CHARS),
                    context=prepare_for_prompt(context, MAX_HISTORY_CHARS),
                    message=prepare_for_prompt(enhanced_msg, MAX_QUERY_CHARS))},
            ],
            temperature=0.15, max_tokens=450,
        )

        reply      = raw.strip()
        needs_deep = bool(_DEEP_RE.search(message)) or (len(message.split()) > 8 and not followup)

        # 5. Store in memory
        mem.add_turn(session_id, "user", message)
        mem.add_turn(session_id, "assistant", reply)

        return {
            "reply": reply,
            "quick_card": None,
            "needs_deep_advice": needs_deep,
            "suggested_action": "For detailed legal analysis with law sections, use the 'Deep Analysis' tab." if needs_deep else None,
            "detected_intent": intent,
            "citations": citations,
        }
    except Exception as e:
        logger.error(f"[Chat] {e}")
        return {"reply":"A technical error occurred. Please try again.",
                "quick_card":None,"needs_deep_advice":False,"suggested_action":None,"detected_intent":None,"citations":[]}
