"""Versioned, information-only action guides for common problems in India."""
from dataclasses import dataclass
from datetime import date
import re
from unicodedata import normalize

SOURCE_REVIEWED = date(2026, 12, 6)
EMERGENCY_URL = "https://www.mha.gov.in/emergency-response-support-system-erss"
NALSA = ("NALSA legal aid and eligibility FAQ", "https://nalsa.gov.in/faqs/")
CEIR = ("Department of Telecommunications · CEIR blocking form",
        "https://ceir.gov.in/Request/CeirUserBlockRequestDirect.jsp")
RBI = ("Reserve Bank of India · responding to unauthorized payments",
       "https://rbi.org.in/commonman/images/FAME202426022024.pdf#page=34")
CYBER = ("National Cyber Crime Reporting Portal", "https://cybercrime.gov.in/")
CYBER_HELP = ("I4C financial cyber fraud reporting", "https://cybercrime.gov.in/webform/Crime_NodalGrivanceList.aspx")
CONSUMER = ("National Consumer Helpline · filing guidance", "https://consumerhelpline.gov.in/public/index.php/about")
LABOUR = ("Ministry of Labour · SAMADHAN eligibility and process", "https://samadhan.labour.gov.in/documents/FAQ.pdf")


@dataclass(frozen=True)
class Step:
    title: str
    detail: str
    source: tuple[str, str] | None = None


@dataclass(frozen=True)
class Guide:
    title: str
    steps: tuple[Step, ...]
    records: tuple[str, ...]
    local_check: str


GUIDES = {
    "fraud": Guide(
        "Online payment fraud",
        (
            Step("Contact your bank or payment provider immediately",
                 "Use the official app or customer-service number to report the unauthorized transaction and ask what can be secured.", RBI),
            Step("Report financial cyber fraud promptly",
                 "Call the national cybercrime helpline 1930. Follow the reporting instructions and keep your acknowledgement number.", CYBER_HELP),
            Step("Submit or track the complaint",
                 "Use the official portal for your complaint and follow its instructions. Keep any bank and portal references together.", CYBER),
        ),
        ("Transaction reference and timestamp", "Bank or wallet correspondence", "Screenshots kept privately"),
        "The bank and reporting authority can explain dispute and reporting options. Recovery depends on the facts and payment status.",
    ),
    "phone": Guide(
        "Lost or stolen phone",
        (
            Step("Protect your number and accounts",
                 "Contact your mobile provider through an official channel to protect the number and arrange a replacement SIM."),
            Step("Keep a copy of the police report",
                 "Report the loss or theft to the police and retain the report or FIR copy for the CEIR request.", CEIR),
            Step("Request handset blocking",
                 "Use CEIR after checking the form requirements. It lists the police report, an active reissued SIM, identity proof and device information. Keep the request ID.", CEIR),
        ),
        ("Police report or FIR copy", "Device IMEI if available", "Purchase record if available"),
        "If there are unauthorized payments as well, use the Online payment fraud guide promptly.",
    ),
    "consumer": Guide(
        "Purchase, service or refund complaint",
        (
            Step("Record what was promised and what happened",
                 "Keep the order, terms, payment proof and the outcome you want in a short dated summary."),
            Step("Raise a written complaint with the seller or provider",
                 "Use its official support channel, state the requested resolution, and keep the complaint reference and reply."),
            Step("Use the National Consumer Helpline if needed",
                 "Lodge a grievance through the official portal or call 1915. Keep the reference and check the portal for follow-up options.", CONSUMER),
        ),
        ("Invoice and payment proof", "Product or service terms", "Seller correspondence and complaint reference"),
        "If the grievance remains unresolved, ask about the appropriate Consumer Commission and confirm applicability and filing requirements.",
    ),
    "wages": Guide(
        "Unpaid or delayed wages",
        (
            Step("Make a pay-period record",
                 "Note the periods worked, amounts expected and amounts received. Keep the agreement, payslips and notices privately."),
            Step("Request a written explanation",
                 "If it is safe to contact the employer, ask payroll or HR for a written breakdown and payment status."),
            Step("Confirm the right labour complaint channel",
                 "Check the SAMADHAN process or ask the relevant labour office which route applies to your work and location.", LABOUR),
        ),
        ("Employment terms", "Payslips or attendance records", "Dates and written communications"),
        "Worker status and workplace location can change the route. Use the authority's guidance before filing.",
    ),
    "rent": Guide(
        "Rental deposit dispute",
        (
            Step("Collect the tenancy and handover records",
                 "Keep the agreement, deposit proof, handover photos, key-return record and messages. Note disputed deductions separately."),
            Step("Ask for a written breakdown and resolution",
                 "If safe, request the refund status and an itemized explanation of any deductions. Keep any reply."),
            Step("Check local options with legal aid",
                 "Give a qualified adviser the property state, agreement and dates. NALSA can guide you toward an appropriate legal services office. Its helpline is 15100.", NALSA),
        ),
        ("Rent agreement and deposit proof", "Move-out and handover record", "Written requests and deduction breakdown"),
        "State rules and agreement terms matter. Confirm the applicable forum, deadlines and remedies with a qualified adviser.",
    ),
    "other": Guide(
        "Another legal issue",
        (
            Step("Write a short factual timeline",
                 "Privately note what happened, the location, dates, documents and the result you need."),
            Step("Ask a qualified adviser which route applies",
                 "Contact NALSA at 15100 for guidance on approaching an appropriate legal services authority and checking eligibility.", NALSA),
        ),
        ("Dates and location", "Documents and notices", "What you would like resolved"),
        "Use Source Review to explore the available corpus. Have a qualified adviser confirm applicable steps for your facts.",
    ),
}

_HINTS = {
    "fraud": (
        "upi fraud", "payment fraud", "unauthorized debit", "unauthorised debit",
        "online scam", "cyber fraud", "पैसे कट गए", "ऑनलाइन ठगी", "paise kat gaye",
    ),
    "phone": (
        "phone lost", "lost my phone", "mobile lost", "stolen phone", "phone was stolen",
        "phone kho", "mobile kho", "phone chori", "फोन खो", "मोबाइल चोरी", "फोन चोरी",
    ),
    "consumer": (
        "refund nahi", "refund refused", "refund denied", "defective", "damaged order",
        "wrong item", "seller won't refund", "रिफंड नहीं", "खराब सामान",
    ),
    "wages": (
        "salary nahi", "unpaid wages", "unpaid salary", "salary not paid",
        "wages unpaid", "wages delayed", "salary delayed", "वेतन नहीं", "सैलरी नहीं",
    ),
    "rent": (
        "rental deposit", "landlord deposit", "security deposit", "rent deposit",
        "kiraya deposit", "डिपॉजिट", "किराये की जमा",
    ),
}


def suggest_topics(description: str) -> tuple[str, ...]:
    """Conservative routing hints. The user selects the guide."""
    text = " ".join(normalize("NFKC", description[:500]).casefold().split())
    matches = []
    for topic, hints in _HINTS.items():
        if any(re.search(r"(?<!\w)" + re.escape(hint) + r"(?!\w)", text) for hint in hints):
            matches.append(topic)
    return tuple(matches)


def next_step(guide: Guide, completed: set[str]) -> Step | None:
    return next((step for step in guide.steps if step.title not in completed), None)



def export_checklist(guide: Guide, completed: set[str]) -> str:
    """Export only the curated workflow and completion flags."""
    lines = [guide.title, "", "Action checklist"]
    for step in guide.steps:
        mark = "x" if step.title in completed else " "
        lines.extend([f"[{mark}] {step.title}", f"    {step.detail}"])
        if step.source:
            label, url = step.source
            lines.append(f"    {label}: {url}")
    lines.extend(["", "What to keep ready", *(f"- {item}" for item in guide.records),
                  "", guide.local_check, "", f"References checked: {SOURCE_REVIEWED.isoformat()}"])
    return "\n".join(lines) + "\n"
