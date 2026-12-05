"""Legal notice generator — text + PDF output."""
from io import BytesIO
import logging
from datetime import datetime, timedelta, timezone
from backend.core.telemetry import observe
from html import escape
from backend.core.security import sanitize_text, redact_sensitive_identifiers, MAX_QUERY_CHARS

logger = logging.getLogger(__name__)

try:
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


@observe("notice")
def generate_notice_text(
    notice_type, sender_name, sender_address,
    recipient_name, recipient_address, facts, relief, law,
) -> str:
    sender_name = sanitize_text(sender_name, 200)
    sender_address = sanitize_text(sender_address, 500)
    recipient_name = sanitize_text(recipient_name, 200)
    recipient_address = sanitize_text(recipient_address, 500)
    facts = redact_sensitive_identifiers(sanitize_text(facts, MAX_QUERY_CHARS))
    relief = redact_sensitive_identifiers(sanitize_text(relief, 300))
    law = redact_sensitive_identifiers(sanitize_text(law, 300))
    date = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%d %B %Y")
    paragraphs = [
        "DRAFT LEGAL NOTICE — REVIEW REQUIRED",
        f"Date: {date}",
        f"From:\n{sender_name}\n{sender_address}",
        f"To:\n{recipient_name}\n{recipient_address}",
        f"Subject: {sanitize_text(notice_type, 100).replace('_', ' ').capitalize()}",
        f"Facts supplied by the sender:\n{facts}",
        f"Requested resolution:\n{relief}",
    ]
    if law and law != "applicable law":
        paragraphs.append(f"User-supplied legal reference (unverified): {law}")
    paragraphs.extend([
        "Have a qualified lawyer review the facts, law, and any deadline before sending.",
        f"Yours faithfully,\n{sender_name}",
    ])
    return "\n\n".join(paragraphs)


def _write_notice_pdf(notice_text: str, destination) -> None:
    if not REPORTLAB_AVAILABLE:
        raise ImportError("reportlab not installed. Run: pip install reportlab")

    doc    = SimpleDocTemplate(destination)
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



@observe("notice_pdf")
def generate_notice_pdf_bytes(notice_text: str) -> bytes:
    buffer = BytesIO()
    _write_notice_pdf(notice_text, buffer)
    return buffer.getvalue()


def generate_notice_pdf(notice_text: str, sender_name: str, output_path: str = "legal_notice.pdf") -> str:
    _write_notice_pdf(notice_text, output_path)
    return output_path
