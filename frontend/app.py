"""AI Legal Advisor India — Streamlit Frontend v3"""
import json, logging, os, sys, uuid
from datetime import date
from html import escape
from pathlib import Path
from urllib.parse import urlsplit
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
from backend.core.config import LLM_PROVIDER
from backend.core.evidence import approved_source_url
from backend.core.security import MAX_QUERY_CHARS, redact_sensitive_identifiers
from backend.core.telemetry import record, snapshot, workflow_trace
from backend.services.case_workspace import CASE_FIELDS, action_guide, case_packet, load_case, save_case
from backend.services.guided_help import (
    CYBER_HELP, EMERGENCY_URL, GUIDES, SOURCE_REVIEWED, export_checklist, next_step, suggest_topics,
)

logging.basicConfig()
logging.getLogger("backend.core.telemetry").setLevel(logging.INFO)


def h(value) -> str:
    """Escape dynamic text before it is embedded in HTML-enabled markdown."""
    return escape(str(value or ""), quote=True)


def render_citations(items: list[dict]) -> None:
    """Show source metadata, linking only to the two ingested public domains."""
    if not items:
        st.info("No source citations were attached. Treat this response as insufficiently grounded.")
        return
    with st.expander(f"Evidence and source links ({len(items)})"):
        for item in items:
            title = item.get("law_name") or "Source document"
            section = item.get("section", "")
            url = item.get("source_url", "")
            meta, link = "", ""
            if approved_source_url(url):
                host = urlsplit(url).hostname
                source_type = (
                    "Official cross-reference" if "ncrb" in host else
                    "Statutory text" if "indiacode" in host else "Legal archive"
                )
                date = item.get("document_date")
                label = f"{source_type} · {host}" + (f" · {date}" if date else "")
                meta = f'<p class="evidence-meta">{h(label)}</p>'
                link = f'<a href="{h(url)}" target="_blank" rel="noopener noreferrer">Open original source ↗</a>'
            section_html = f"<p>{h(section)}</p>" if section else ""
            excerpt = item.get("excerpt")
            excerpt_html = f"<blockquote>{h(excerpt)}</blockquote>" if excerpt else ""
            st.markdown(
                f'<article class="evidence-card">{meta}<h3>{h(title)}</h3>'
                f'{section_html}{excerpt_html}{link}</article>',
                unsafe_allow_html=True,
            )


def run_traced(workflow, *args, **kwargs):
    with workflow_trace() as trace:
        result = workflow(*args, **kwargs)
    st.session_state["latest_workflow_trace"] = trace
    return result


st.set_page_config(page_title="AI Legal Advisor — India", page_icon="⚖️",
                   layout="wide", initial_sidebar_state="auto")

style = Path(__file__).with_name("workspace.css").read_text(encoding="utf-8-sig")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="⚖️ Loading AI Legal Advisor...")
def load_backend():
    from backend.rag.loader import initialize
    index_ready = True
    try:
        initialize()
    except Exception as exc:
        logging.getLogger(__name__).warning("Search index unavailable (%s)", type(exc).__name__)
        index_ready = False
    from backend.v2.router_v2 import route_query_v2, route_deep_analysis
    from backend.v2.chat_engine import chat_response
    from backend.services.notice_generator import generate_notice_text, generate_notice_pdf_bytes
    from backend.services.timeline_generator import generate_timeline
    return route_query_v2, route_deep_analysis, chat_response, generate_notice_text, generate_notice_pdf_bytes, generate_timeline, index_ready

try:
    route_query_v2, route_deep_analysis, chat_response, gen_notice_text, gen_notice_pdf_bytes, gen_timeline, INDEX_READY = load_backend()
    READY = True
except Exception as e:
    logging.getLogger(__name__).error("Backend unavailable (%s)", type(e).__name__)
    READY = False

from backend.core.rate_limit import is_allowed

def _rate_guard(max_requests: int = 20, window_seconds: int = 60) -> tuple[bool, int]:
    """Per-session (browser tab) sliding-window cap across all LLM-backed
    tabs, shared with the FastAPI layer's limiter. Generous for real use,
    tight enough to stop a script (or an abusive user) from burning Groq
    quota/cost on this shared deployment."""
    allowed, retry = is_allowed(f"ui:session:{st.session_state.sid}", max_requests, window_seconds)
    if allowed:
        allowed, retry = is_allowed("ui:shared", 120, window_seconds)
    if not allowed:
        record("ui_guard", "rate_limited")
    return allowed, retry


DEFAULT_EXAMPLE = "What is the BNS equivalent of IPC section 420?"


def queue_example(question: str) -> None:
    st.session_state.chat_hist.append({"role": "user", "content": question})
    st.session_state._pend = question


for k, v in [("chat_hist",[]),("last_adv",None),("last_deep",None),("sid",str(uuid.uuid4())[:12])]:
    if k not in st.session_state: st.session_state[k] = v
st.session_state.chat_hist = st.session_state.chat_hist[-40:]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="workspace-brand">
      <span class="workspace-logo" aria-hidden="true">§</span>
      <div><strong>Legal AI</strong><small>India</small></div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("### Try an example")
    for ex in [
        DEFAULT_EXAMPLE,
        "IPC section 420 ka BNS equivalent kya hai?",
        "आईपीसी की धारा ४२० का समकक्ष बीएनएस में क्या है?",
    ]:
        st.button(ex, key=f"sb_{ex}", use_container_width=True, on_click=queue_example, args=(ex,))
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.chat_hist = []
        st.rerun()
    if st.button("Clear analysis", use_container_width=True):
        st.session_state.last_adv = None
        st.session_state.last_deep = None
        st.rerun()
    st.divider()
    st.markdown(
        '<div class="sidebar-privacy">For legal information only. Verify sources before relying on them.</div>',
        unsafe_allow_html=True,
    )

mode_label = "Source lookup" if LLM_PROVIDER == "retrieval" else "Assisted research"
st.markdown(f"""
<div class="workspace-hero">
  <div class="hero-copy">
    <div class="mode-label">{mode_label}</div>
    <h1>Legal research<br>for India</h1>
    <p>Find practical next steps, review sources, and draft notices in one workspace.</p>
  </div>
  <div class="hero-visual" aria-hidden="true"><span class="hero-orbits"></span><span class="hero-symbol">§</span></div>
</div>
""", unsafe_allow_html=True)
st.markdown(
    '<div class="privacy-note">Use fictional facts in this public demo. Leave out identifying or confidential information.</div>',
    unsafe_allow_html=True,
)
if LLM_PROVIDER == "groq":
    st.caption("Groq processes redacted questions. Automated redaction can miss identifying details.")

if not READY:
    st.error("The application could not start. Please try again later.")
    st.stop()
if not INDEX_READY:
    st.info("Document search is temporarily unavailable. Section crosswalk, notice drafts and the checklist are still available.")

tab_help, tab_chat, tab_ask, tab_deep, tab_notice, tab_tl, tab_ops = st.tabs(
    ["Start a case", "Chat", "Quick Analysis", "Source Review", "Notice", "Checklist", "Observability"]
)

with tab_help:
    st.markdown("### What happened?")
    st.markdown(f"If anyone is in immediate danger in India, call **112**. [Emergency services]({EMERGENCY_URL})")
    st.caption("Use general details on the public demo. Keep names, addresses, ID numbers and private documents out.")
    with st.expander("Resume a saved case"):
        st.caption("Choose a Legal AI JSON export. Opening it replaces the current intake and checklist. Search sources again after restoring.")
        uploaded_case = st.file_uploader("Case file", type=["json"], key="case_upload")

        def restore_case():
            try:
                notes, guide, completed = load_case(st.session_state.case_upload.getvalue())
            except ValueError as exc:
                st.session_state["case_import_error"] = str(exc)
                return
            for key in GUIDES:
                st.session_state.pop(f"guide_progress_{key}", None)
            for key in CASE_FIELDS:
                st.session_state[f"case_{key}"] = notes[key]
            st.session_state["case_topic"] = guide
            st.session_state["case_notes"] = notes
            st.session_state[f"guide_progress_{guide}"] = completed
            st.session_state.pop("case_sources", None)
            st.session_state.pop("case_import_error", None)

        st.button("Open saved case", disabled=uploaded_case is None, on_click=restore_case)
        if st.session_state.get("case_import_error"):
            st.error(st.session_state["case_import_error"])

    with st.form("case_intake"):
        description = st.text_area("Describe the problem", key="case_description", max_chars=500,
                                   placeholder="What happened? Who was involved, in general terms?")
        location = st.text_input("State or union territory (optional)", key="case_location", max_chars=80)
        events = st.text_area("Timeline and updates (optional)", key="case_events", max_chars=1000,
                              placeholder="One event per line. Include dates if you know them.")
        records = st.text_area("Records available (optional)", key="case_records", max_chars=500,
                               placeholder="List document types, such as a receipt or written notice.")
        outcome = st.text_input("What are you trying to resolve? (optional)", key="case_outcome", max_chars=300)
        saved = st.form_submit_button("Prepare my case", type="primary")
    if saved:
        if description.strip():
            st.session_state["case_notes"] = {
                key: redact_sensitive_identifiers(value.strip())
                for key, value in {"description": description, "location": location,
                                   "events": events, "records": records, "outcome": outcome}.items()
            }
            st.session_state.pop("case_sources", None)
        else:
            st.warning("Describe what happened to prepare a case.")
    notes = st.session_state.get("case_notes")
    if notes:
        suggested = suggest_topics(notes["description"])
        if suggested:
            st.info("Possible guides: " + ", ".join(GUIDES[key].title for key in suggested))
        else:
            st.caption("Your preparation plan is ready below. You can switch to a specific guide if one fits.")
        missing = [label for key, label in (
            ("location", "Which state or union territory is involved?"),
            ("events", "What happened first, and when?"),
            ("records", "What records or notices do you already have?"),
            ("outcome", "What outcome are you seeking?"),
        ) if not notes[key]]
        if missing:
            with st.expander("Details to confirm"):
                for question in missing:
                    st.write(question)
        if st.button("Search for relevant sources"):
            allowed, retry = _rate_guard()
            if allowed:
                from backend.v2.legal_advisor_v2 import get_deep_analysis
                with st.spinner("Reviewing candidate sources…"):
                    result = run_traced(get_deep_analysis, notes["description"], extra_context=notes["location"])
                st.session_state["case_sources"] = result.get("citations", [])
            else:
                st.warning(f"Please retry in {retry} seconds.")
        if "case_sources" in st.session_state:
            render_citations(st.session_state["case_sources"])

    topic = st.selectbox(
        "Choose a guide", tuple(GUIDES), index=None, format_func=lambda key: GUIDES[key].title,
        placeholder="Select a topic", key="case_topic",
    )
    if notes and not topic:
        topic = "other"
    if topic:
        guide = action_guide(notes or {}, topic) if notes else GUIDES[topic]
        st.markdown("### Your preparation plan" if topic == "other" and notes else f"### {guide.title}")
        if topic == "fraud":
            st.warning("If money moved without your permission, contact your bank now and report it promptly at 1930.")
            st.markdown(f"[I4C financial fraud reporting instructions]({CYBER_HELP[1]})")
        completed = set(st.multiselect(
            "Steps you have already taken", [step.title for step in guide.steps],
            key=f"guide_progress_{topic}",
        ))
        upcoming = next_step(guide, completed)
        if upcoming:
            st.markdown(
                f'<div class="strategy"><strong>Next step</strong> · {h(upcoming.title)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("You marked every step complete. Use the official service to follow up if the issue is still open.")

        for number, step in enumerate(guide.steps, 1):
            with st.expander(f"{number}. {step.title}", expanded=step == upcoming):
                st.write(step.detail)
                if step.source:
                    label, url = step.source
                    st.markdown(f"[{label}]({url})")

        with st.expander("What to keep ready"):
            for item in guide.records:
                st.markdown(f"- {item}")
        st.markdown(guide.local_check)
        st.download_button("Download checklist", export_checklist(guide, completed),
                           f"legal-ai-{topic}-checklist.txt", "text/plain", key=f"guide_export_{topic}")
        if notes:
            st.download_button(
                "Save case file", save_case(notes, topic, completed),
                "legal-ai-case.json", "application/json",
                help="Contains your submitted notes and progress. Keep the file private.",
            )
            st.download_button(
                "Download case summary",
                case_packet(notes, topic, completed, st.session_state.get("case_sources", [])),
                "legal-ai-case-summary.txt", "text/plain",
                help="Includes your submitted notes. Review before sharing.",
            )
        st.caption(f"Official references checked {SOURCE_REVIEWED:%d %B %Y}. Confirm the portal's current instructions before filing.")
        if (date.today() - SOURCE_REVIEWED).days >= 90:
            st.info("These references are due for review. Use the official source for current requirements.")

    if notes:
        def clear_case():
            fields = ("description", "location", "events", "records", "outcome", "topic", "notes", "sources", "upload", "import_error")
            for key in [*(f"case_{field}" for field in fields), *(f"guide_progress_{key}" for key in GUIDES)]:
                st.session_state.pop(key, None)

        st.button("Clear case", on_click=clear_case)


# ══ TAB 1: CHAT ═══════════════════════════════════════════════════════════════
with tab_chat:
    if not st.session_state.chat_hist:
        st.markdown("""
        <div class="empty-chat">
          <span class="empty-symbol" aria-hidden="true">§</span>
          <h2>Ask about a section</h2>
          <p>Enter a question below, or try an IPC-to-BNS lookup.</p>
        </div>
        """, unsafe_allow_html=True)
        st.button("Try a section lookup", type="primary", on_click=queue_example, args=(DEFAULT_EXAMPLE,))
    else:
        for msg in st.session_state.chat_hist:
            if msg["role"]=="user":
                st.markdown(f'<div class="chat-u">{h(msg["content"])}</div><div class="clr"></div>',unsafe_allow_html=True)
            else:
                css = "quick" if msg.get("qc") else "chat-b"
                st.markdown(f'<div class="{css}">{h(msg["content"])}</div><div class="clr"></div>',unsafe_allow_html=True)
                if msg.get("citations"):
                    render_citations(msg["citations"])
                if msg.get("nd"):
                    st.markdown("<div style='clear:both;margin:0 0 4px 6px;font-size:.77em;color:#4299e1'>💡 See Source Review for more evidence</div>",unsafe_allow_html=True)

    pend = getattr(st.session_state,"_pend",None)
    if pend:
        del st.session_state._pend
        ok, retry = _rate_guard()
        if not ok:
            st.session_state.chat_hist.append({"role":"assistant","content":f"⏳ Thoda ruk jao, bahut jaldi-jaldi requests bhej rahe ho. {retry} second baad phir try karo."})
        else:
            hist_api = [{"role":m["role"],"content":m["content"]} for m in st.session_state.chat_hist[:-1]]
            with st.spinner("Finding sources…"):
                res = run_traced(chat_response, pend, hist_api, session_id=st.session_state.sid)
            st.session_state.chat_hist.append({"role":"assistant","content":res["reply"],"qc":res.get("quick_card"),"nd":res.get("needs_deep_advice"),"citations":res.get("citations",[])})
        st.rerun()

    inp = st.chat_input("Apna legal issue likho...", max_chars=MAX_QUERY_CHARS)
    if inp:
        inp = inp.strip()
        inp = redact_sensitive_identifiers(inp[:MAX_QUERY_CHARS])
        st.session_state.chat_hist.append({"role":"user","content":inp})
        ok, retry = _rate_guard()
        if not ok:
            st.session_state.chat_hist.append({"role":"assistant","content":f"⏳ Thoda ruk jao, bahut jaldi-jaldi requests bhej rahe ho. {retry} second baad phir try karo."})
        else:
            hist_api = [{"role":m["role"],"content":m["content"]} for m in st.session_state.chat_hist[:-1]]
            with st.spinner("Finding sources…"):
                res = run_traced(chat_response, inp, hist_api, session_id=st.session_state.sid)
            st.session_state.chat_hist.append({"role":"assistant","content":res["reply"],"qc":res.get("quick_card"),"nd":res.get("needs_deep_advice"),"citations":res.get("citations",[])})
        st.rerun()

# ══ TAB 2: QUICK ANALYSIS ════════════════════════════════════════════════════
with tab_ask:
    st.markdown('<div class="surface-note">Review relevant citations and verify whether they apply to your question.</div>', unsafe_allow_html=True)

    if st.session_state.last_adv:
        a = st.session_state.last_adv
        risk = a.get("risk_level","medium")
        ri = {"low":"🟢","medium":"🟡","high":"🔴"}.get(risk,"🟡")
        st.markdown(f'<span class="issue">⚠️ {h(a.get("issue"))}</span>',unsafe_allow_html=True)
        st.markdown(f'<span class="strategy">🎯 {h(a.get("strategy"))}</span>',unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        with c1: st.metric("Case Type", a.get("case_type","").upper())
        with c2: st.metric("Risk", f"{ri} {risk.upper()}")
        with c3: st.metric("Notice", "✅" if a.get("notice_applicable") else "❌")
        if a.get("laws"):
            st.markdown("**⚖️ Laws**")
            st.markdown(" ".join(f'<span class="law-chip">{h(l)}</span>' for l in a["laws"]),unsafe_allow_html=True)
        render_citations(a.get("citations", []))
        st.markdown(f'<div class="card" style="line-height:1.7">{h(a.get("analysis"))}</div>',unsafe_allow_html=True)
        st.markdown("**📌 Steps**")
        for i,s in enumerate(a.get("steps",[]),1):
            st.markdown(f'<div class="step"><b>{i}.</b> {h(s)}</div>',unsafe_allow_html=True)
        if a.get("follow_up_questions"):
            st.markdown("**❓ Follow-up**")
            for q in a["follow_up_questions"]:
                st.markdown(f'<div class="fq">💭 {h(q)}</div>',unsafe_allow_html=True)

    q = st.chat_input("Legal question likhein...", key="ask_inp")
    if q:
        ok, retry = _rate_guard()
        if not ok:
            st.warning(f"⏳ Thoda ruk jao, bahut jaldi-jaldi requests bhej rahe ho. {retry} second baad phir try karo.")
        else:
            with st.spinner("⚖️ Analyzing..."):
                st.session_state.last_adv = run_traced(route_query_v2, q.strip())
            st.rerun()

# ══ TAB 3: DEEP ANALYSIS ════════════════════════════════════════════════════
with tab_deep:
    st.markdown('<div class="surface-note">Describe a situation to review candidate passages from the corpus.</div>', unsafe_allow_html=True)

    dq  = st.text_area("Situation detail mein describe karein:", height=90,
                        placeholder="Example: Landlord ne 50000 deposit liya 2 saal pehle. Flat vacate kiya 3 mahine pehle. Koi written agreement nahi. Rent receipts hain mujhe.")
    ext = st.text_input("Extra context (optional):", placeholder="Amount: ₹50,000 | State: Delhi | Duration: 3 months")

    if st.button("Review sources", type="primary", use_container_width=True):
        if dq.strip():
            ok, retry = _rate_guard()
            if not ok:
                st.warning(f"⏳ Thoda ruk jao, bahut jaldi-jaldi requests bhej rahe ho. {retry} second baad phir try karo.")
            else:
                with st.spinner("Reviewing sources…"):
                    st.session_state.last_deep = run_traced(route_deep_analysis, dq.strip(), extra_context=ext)
                st.rerun()
        else: st.warning("Please describe your situation.")

    if st.session_state.last_deep:
        d    = st.session_state.last_deep
        risk = d.get("risk_level","medium")
        ri   = {"low":"🟢","medium":"🟡","high":"🔴"}.get(risk,"🟡")
        st.markdown(f'<span class="issue">⚠️ {h(d.get("issue"))}</span>',unsafe_allow_html=True)
        st.markdown(f'<span class="strategy">🎯 {h(d.get("strategy"))}</span>',unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        with c1: st.metric("Case Type", d.get("case_type","").upper())
        with c2: st.metric("Risk", f"{ri} {risk.upper()}")
        with c3: st.metric("Timeline", d.get("timeline_estimate","N/A").split(".", 1)[0].split(";", 1)[0])
        st.markdown(f'<div class="deep-card"><div class="field-label">PRIMARY LAW</div><div style="font-weight:600">{h(d.get("primary_law"))}</div></div>',unsafe_allow_html=True)
        if d.get("laws"):
            st.markdown(" ".join(f'<span class="law-chip">{h(l)}</span>' for l in d["laws"]),unsafe_allow_html=True)
        render_citations(d.get("citations", []))
        st.markdown(f'<div class="deep-card"><div class="field-label">LEGAL INTERPRETATION</div><div style="line-height:1.7;margin-top:6px">{h(d.get("legal_interpretation"))}</div></div>',unsafe_allow_html=True)
        sa = d.get("scenario_analysis",{})
        if sa:
            st.markdown("**📊 Scenario Analysis**")
            c1,c2 = st.columns(2)
            with c1: st.markdown(f'<div class="best"><div style="font-size:.75em;color:#68d391">✅ BEST CASE</div>{h(sa.get("best_case"))}</div>',unsafe_allow_html=True)
            with c2: st.markdown(f'<div class="worst"><div style="font-size:.75em;color:#fc8181">⚠️ WORST CASE</div>{h(sa.get("worst_case"))}</div>',unsafe_allow_html=True)
            for ec in sa.get("edge_cases",[]):
                st.markdown(f'<div class="edge"><span style="font-size:.75em;color:#b794f4">🔀 EDGE: </span>{h(ec)}</div>',unsafe_allow_html=True)
        st.markdown("**📌 Steps**")
        for i,s in enumerate(d.get("steps",[]),1):
            st.markdown(f'<div class="step-deep"><b>{i}.</b> {h(s)}</div>',unsafe_allow_html=True)
        if d.get("alternative_remedies"):
            st.markdown("**🔄 Alternatives**")
            st.markdown(" ".join(f'<span class="law-alt">{h(a)}</span>' for a in d["alternative_remedies"]),unsafe_allow_html=True)
        if d.get("risk_factors"):
            st.markdown("**⚠️ Risk Factors**")
            for rf in d["risk_factors"]:
                st.markdown(f'<div class="step" style="border-left-color:#fc8181">⚠️ {h(rf)}</div>',unsafe_allow_html=True)
        if d.get("follow_up_questions"):
            st.markdown("**❓ Questions to Strengthen Case**")
            for q in d["follow_up_questions"]:
                st.markdown(f'<div class="fq">💭 {h(q)}</div>',unsafe_allow_html=True)

# ══ TAB 4: NOTICE ═══════════════════════════════════════════════════════════
with tab_notice:
    st.markdown("### Draft a notice")
    st.warning("The draft is assembled on the app server without a model call. Use placeholders on the public demo and have a qualified lawyer review the draft before sending.")
    adv   = st.session_state.last_adv or st.session_state.last_deep
    _map  = {"rent":"deposit_refund","consumer":"consumer_complaint","employment":"employment_termination"}
    _typs = ["deposit_refund","eviction","consumer_complaint","employment_termination","general"]
    c1,c2 = st.columns(2)
    with c1:
        def_i   = _typs.index(_map.get(adv.get("case_type",""),"general")) if adv else 0
        ntype   = st.selectbox("Type", _typs, index=def_i)
        sname   = st.text_input("Your Name")
        saddr   = st.text_area("Your Address", height=70)
    with c2:
        rname   = st.text_input("Recipient Name")
        raddr   = st.text_area("Recipient Address", height=70)
        relief  = st.text_input("Relief (e.g. ₹50,000 refund)")
    facts   = st.text_area("Key Facts", height=85, placeholder="Vacated flat 1-Jan-2025. Deposit ₹50,000. Not returned despite 3 months.")
    law_ref = st.text_input("Law reference (optional, unverified)")
    if st.button("Generate draft", type="primary"):
        if not all(value.strip() for value in (sname, saddr, rname, raddr, facts, relief)):
            st.warning("Complete all required fields.")
        else:
            st.session_state["show_notice_draft"] = True
            st.session_state["notice_draft"] = gen_notice_text(
                notice_type=ntype, sender_name=sname, sender_address=saddr,
                recipient_name=rname, recipient_address=raddr,
                facts=facts, relief=relief, law=law_ref or "",
            )

    if st.session_state.get("show_notice_draft", False):
        editable = st.text_area("Edit draft", key="notice_draft", height=400, max_chars=12000)
        if editable.strip():
            st.download_button("Download text", editable, "legal_notice.txt", "text/plain")
            st.download_button(
                "Download PDF", gen_notice_pdf_bytes(editable),
                "legal_notice.pdf", "application/pdf",
            )
        st.button(
            "Clear draft", on_click=st.session_state.update,
            kwargs={"show_notice_draft": False, "notice_draft": ""},
        )

# ══ TAB 5: TIMELINE ══════════════════════════════════════════════════════════
with tab_tl:
    st.markdown("### Case preparation checklist")
    st.info("This organizes records and verification tasks. It does not estimate legal deadlines, hearings or court timelines.")
    if st.button("Show checklist", type="primary"):
        for item in gen_timeline("general", "", ""):
            with st.expander(f"{item['phase']} — {item['title']}"):
                st.write(item["description"])


with tab_ops:
    st.subheader("Workflow observability")
    st.caption("This running instance only. Latency is p95 over up to 256 timed events per workflow. Counts reset when the process restarts.")
    st.button("Refresh metrics")
    report = snapshot()
    workflows = report["workflows"]
    if not workflows:
        st.info("Run a lookup, analysis, or notice draft to see metrics.")
    else:
        counts = {}
        for row in workflows.values():
            for outcome, count in row["outcomes"].items():
                counts[outcome] = counts.get(outcome, 0) + count

        col_source, col_abstain, col_guard, col_error = st.columns(4)
        col_source.metric("Cited results", counts.get("sources", 0) + counts.get("crosswalk", 0))
        col_abstain.metric("Abstentions", counts.get("abstained", 0))
        col_guard.metric("Blocked or limited", counts.get("blocked", 0) + counts.get("rate_limited", 0))
        col_error.metric("Workflow errors", counts.get("error", 0))
        rows = [
            {"Workflow": workflow.replace("_", " ").title(),
             "Events": row["total"], "p95 (ms)": row["p95_ms"],
             "Timed samples": row["latency_samples"],
             "Decisions": ", ".join(f"{key.replace('_', ' ')}: {value}" for key, value in sorted(row["outcomes"].items()))}
            for workflow, row in workflows.items()
        ]
        columns = ("Workflow", "Events", "p95 (ms)", "Timed samples", "Decisions")
        table = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        for row in rows:
            cells = (str(row[column]) if row[column] is not None else "—" for column in columns)
            table.append("| " + " | ".join(cells) + " |")
        st.markdown("\n".join(table))
        st.download_button("Export metrics JSON", json.dumps(report, indent=2),
                           "legal-ai-metrics.json", "application/json")
    latest = st.session_state.get("latest_workflow_trace")
    if latest:
        with st.expander("Latest request in this session"):
            st.code(latest["trace_id"], language=None)
            for span in latest["spans"]:
                operation = span["operation"].replace("_", " ").title()
                st.write(f"{operation} · {span['outcome']} · {span['duration_ms']} ms")
    st.caption("Metrics and request spans omit questions, drafts and session identifiers.")
