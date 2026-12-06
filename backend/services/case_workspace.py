"""Assemble a case packet from user-provided notes, without inferring facts."""
from backend.core.evidence import approved_source_url
from backend.core.security import redact_sensitive_identifiers
from backend.services.guided_help import GUIDES, export_checklist


def case_packet(notes: dict[str, str], topic: str, completed: set[str], citations: list[dict]) -> str:
    sections = [
        ("Issue described", notes.get("description", "")),
        ("State or union territory", notes.get("location", "")),
        ("Timeline and updates", notes.get("events", "")),
        ("Records available", notes.get("records", "")),
        ("Desired outcome", notes.get("outcome", "")),
    ]
    lines = ["Legal AI case summary", "User-reported notes for review", ""]
    for label, value in sections:
        lines.extend([label, redact_sensitive_identifiers(value.strip()) or "To confirm", ""])
    lines.append("Candidate sources for verification")
    links = [item["source_url"] for item in citations if approved_source_url(item.get("source_url", ""))]
    lines.extend(list(dict.fromkeys(links)) or ["No matching source attached."])
    lines.extend(["", export_checklist(GUIDES[topic], completed)])
    return "\n".join(lines)
