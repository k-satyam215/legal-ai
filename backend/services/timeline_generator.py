"""Privacy-preserving case-preparation checklist; does not predict legal dates."""

from backend.core.telemetry import observe

_CHECKLIST = [
    {"phase": "Preparation", "title": "Organize records", "description": "Keep relevant agreements, receipts, messages and official documents together. Redact copies before sharing them.", "estimated_days_from_start": None, "is_critical": False},
    {"phase": "Preparation", "title": "Write a dated fact summary", "description": "List events in order and separate what you know from what you assume.", "estimated_days_from_start": None, "is_critical": False},
    {"phase": "Verification", "title": "Check current requirements", "description": "Verify the applicable state/UT rule, process and any deadline with a current official source or qualified lawyer.", "estimated_days_from_start": None, "is_critical": True},
    {"phase": "Follow-up", "title": "Record confirmed next dates", "description": "Add only dates given by an official notice, authority or qualified professional. This tool does not estimate court or response timing.", "estimated_days_from_start": None, "is_critical": False},
]


@observe("checklist")
def generate_timeline(case_type: str, facts: str, outcome: str) -> list[dict]:
    # Keep the signature for the current API/UI, but do not transmit legal facts
    # or generate deadlines/outcome forecasts from model memory.
    del case_type, facts, outcome
    return [dict(item) for item in _CHECKLIST]
