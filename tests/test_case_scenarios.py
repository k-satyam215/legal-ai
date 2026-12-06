"""Synthetic regression scenarios for routing and first-step behavior."""
import pytest

from backend.services.case_workspace import action_guide
from backend.services.guided_help import next_step, suggest_topics


@pytest.mark.parametrize(("description", "topics"), [
    ("My phone was stolen", ("phone",)),
    ("Mera mobile kho gaya", ("phone",)),
    ("मेरा फोन चोरी हो गया", ("phone",)),
    ("Unexpected unauthorized debit on my card", ("fraud",)),
    ("UPI fraud ho gaya", ("fraud",)),
    ("मेरे खाते से पैसे कट गए", ("fraud",)),
    ("I got the wrong item", ("consumer",)),
    ("Shop refund nahi de rahi", ("consumer",)),
    ("मुझे खराब सामान मिला", ("consumer",)),
    ("Salary not paid this month", ("wages",)),
    ("Employer salary nahi de raha", ("wages",)),
    ("इस महीने वेतन नहीं मिला", ("wages",)),
    ("My landlord kept the security deposit", ("rent",)),
    ("Landlord deposit nahi de raha", ("rent",)),
    ("मकान मालिक ने डिपॉजिट रोक लिया", ("rent",)),
    ("My phone was stolen and there was an unauthorized debit", ("fraud", "phone")),
    ("फोन चोरी हुआ और पैसे कट गए", ("fraud", "phone")),
    ("UPI fraud and seller refund denied", ("fraud", "consumer")),
    ("Someone moved the boundary fence", ()),
    ("Mujhe inheritance ke papers chaiye", ()),
    ("मेरे घर में चोरी हो गई", ()),
    ("My employer changed the shift schedule", ()),
    ("Electricity meter reading is disputed", ()),
    ("मुझे अदालत का नोटिस मिला", ()),
])
def test_intake_triage_scenarios(description, topics):
    assert suggest_topics(description) == topics
    # The user selects a specific guide. Intake always provides a preparation plan first.
    guide = action_guide({"description": description}, "other")
    assert next_step(guide, set()).title == "Identify the location involved"
