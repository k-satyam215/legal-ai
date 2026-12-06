"""Assemble a case packet from user-provided notes, without inferring facts."""
import json
from dataclasses import replace

from backend.core.evidence import approved_source_url
from backend.core.security import redact_sensitive_identifiers
from backend.services.guided_help import GUIDES, Step, export_checklist



def action_guide(notes: dict[str, str], topic: str):
    """Adapt the general preparation plan to the details the user provided."""
    guide = GUIDES[topic]
    if topic != "other":
        return guide

    steps = []
    if not notes.get("location", "").strip():
        steps.append(Step("Identify the location involved",
                          "Record the state or union territory and district where the matter happened. Keep exact addresses private."))
    if not notes.get("events", "").strip():
        steps.append(guide.steps[0])
    else:
        steps.append(Step("Check your timeline against the records",
                          "Separate confirmed events from estimates. If you received a notice, note when it arrived and read any deadline shown on it."))
    if not notes.get("records", "").strip():
        steps.append(Step("Gather the records you already have",
                          "Save copies of relevant messages, receipts, agreements or notices privately. Keep originals intact."))
    if not notes.get("outcome", "").strip():
        steps.append(Step("Write down the outcome you want",
                          "State what you need resolved, such as a reply, payment, correction or a copy of a document."))
    steps.append(Step("Search for relevant sources",
                      "Use the workspace search. Check the original source, its date and scope before acting on a passage."))
    steps.append(guide.steps[-1])
    return replace(guide, steps=tuple(steps))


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
    lines.extend(["", export_checklist(action_guide(notes, topic), completed)])
    return "\n".join(lines)



CASE_FIELDS = {"description": 500, "location": 80, "events": 1000, "records": 500, "outcome": 300}
CASE_FILE_LIMIT = 16_384


def save_case(notes: dict[str, str], topic: str, completed: set[str]) -> str:
    return json.dumps({
        "format": "legal-ai-case", "version": 1, "notes": notes, "guide": topic,
        "completed": [step.title for step in action_guide(notes, topic).steps if step.title in completed],
    }, ensure_ascii=False, indent=2)


def load_case(content: bytes) -> tuple[dict[str, str], str, list[str]]:
    if len(content) > CASE_FILE_LIMIT:
        raise ValueError("Case file is too large.")
    try:
        document = json.loads(content.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("Choose a valid Legal AI JSON case file.") from exc
    if not isinstance(document, dict) or document.get("format") != "legal-ai-case" or type(document.get("version")) is not int or document["version"] != 1:
        raise ValueError("Unsupported case file format or version.")
    notes = document.get("notes")
    topic = document.get("guide")
    completed = document.get("completed")
    if not isinstance(notes, dict) or set(notes) != set(CASE_FIELDS) or not isinstance(topic, str) or topic not in GUIDES:
        raise ValueError("Case fields or guide are invalid.")
    if any(not isinstance(notes[key], str) or len(notes[key]) > limit for key, limit in CASE_FIELDS.items()):
        raise ValueError("A case field is invalid or too long.")
    cleaned = {key: redact_sensitive_identifiers(value.strip()) for key, value in notes.items()}
    if not cleaned["description"] or not isinstance(completed, list) or any(not isinstance(step, str) for step in completed):
        raise ValueError("Case description or progress is invalid.")
    return cleaned, topic, [step.title for step in action_guide(cleaned, topic).steps if step.title in completed]
