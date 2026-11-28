"""Legal notice generator — text + PDF output."""
import os
import logging
from datetime import datetime
from html import escape
from backend.core.llm import call_llm
from backend.core.security import prepare_for_prompt, sanitize_text, redact_sensitive_identifiers, MAX_QUERY_CHARS
from backend.core.prompts import NOTICE_SYSTEM, NOTICE_USER

logger = logging.getLogger(__name__)

try:
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


def generate_notice_text(
    notice_type, sender_name, sender_address,
    recipient_name, recipient_address, facts, relief, law,
) -> str:
    try:
        notice_type      = sanitize_text(notice_type, 100)
        sender_name      = sanitize_text(sender_name, 200)
        sender_address   = sanitize_text(sender_address, 500)
        recipient_name   = sanitize_text(recipient_name, 200)
        recipient_address= sanitize_text(recipient_address, 500)
        facts            = redact_sensitive_identifiers(sanitize_text(facts, MAX_QUERY_CHARS))
        relief           = redact_sensitive_identifiers(sanitize_text(relief, 300))
        law              = redact_sensitive_identifiers(sanitize_text(law, 300))
        draft = call_llm(
            messages=[
                {"role": "system", "content": NOTICE_SYSTEM},
                {"role": "user", "content": NOTICE_USER.format(
                    notice_type=notice_type, sender_name="[SENDER_NAME]",
                    sender_address="[SENDER_ADDRESS]", recipient_name="[RECIPIENT_NAME]",
                    recipient_address="[RECIPIENT_ADDRESS]", facts=prepare_for_prompt(facts, MAX_QUERY_CHARS),
                    relief=relief, law=law,
                )},
            ]
        )
        for token, value in (
            ("[SENDER_NAME]", sender_name), ("[SENDER_ADDRESS]", sender_address),
            ("[RECIPIENT_NAME]", recipient_name), ("[RECIPIENT_ADDRESS]", recipient_address),
        ):
            draft = draft.replace(token, value)
        return draft
    except Exception as e:
        logger.error(f"[NoticeGenerator] {e}")
        date = datetime.now().strftime("%d %B %Y")
        return f"""DRAFT LEGAL NOTICE — REVIEW REQUIRED\n\nDate: {date}\n\nFrom:\n{sender_name}\n{sender_address}\n\nTo:\n{recipient_name}\n{recipient_address}\n\nWHEREAS, {facts}\n\nThe sender requests: {relief}. User-provided legal reference (not verified): {law}.\n\nPlease have a qualified lawyer verify the facts, applicable law, forum, and any response deadline before sending. No deadline or legal consequence is asserted by this draft.\n\nYours faithfully,\n{sender_name}\nDate: {date}"""


def generate_notice_pdf(notice_text: str, sender_name: str, output_path: str = "legal_notice.pdf") -> str:
    if not REPORTLAB_AVAILABLE:
        raise ImportError("reportlab not installed. Run: pip install reportlab")

    doc    = SimpleDocTemplate(output_path)
    styles = getSampleStyleSheet()

    title_style  = ParagraphStyle("T", parent=styles["Title"],  alignment=TA_CENTER, spaceAfter=20, fontSize=14)
    normal_style = ParagraphStyle("N", parent=styles["Normal"], spaceAfter=10, leading=18, alignment=TA_JUSTIFY)
    bold_style   = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica-Bold", spaceAfter=6)

    content = [Paragraph("LEGAL NOTICE", title_style), Spacer(1, 10)]
    for line in notice_text.split("\n"):
        line = line.strip()
        if not line:
            content.append(Spacer(1, 6))
            continue
        # reportlab's Paragraph interprets a subset of HTML/XML markup in its
        # input string. notice_text can contain raw LLM output or user-typed
        # facts/relief text (via routes.py), so unescaped '&', '<', '>' can
        # either crash PDF generation (malformed tag) or render unintended
        # markup. Escape before handing the line to Paragraph; this changes
        # nothing for ordinary text.
        safe_line = escape(line, quote=False)
        if line.isupper() and len(line) < 80:
            content.append(Paragraph(safe_line, bold_style))
        else:
            content.append(Paragraph(safe_line, normal_style))

    doc.build(content)
    logger.info(f"[NoticeGenerator] PDF saved: {output_path}")
    return output_path
