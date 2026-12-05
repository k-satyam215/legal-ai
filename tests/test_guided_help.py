from urllib.parse import urlsplit

import pytest

from backend.services.guided_help import GUIDES, export_checklist, next_step, suggest_topics


@pytest.mark.parametrize(("description", "expected"), [
    ("Mera phone kho gaya", ("phone",)),
    ("फोन खो गया", ("phone",)),
    ("My UPI fraud and lost my phone", ("fraud", "phone")),
    ("Order arrived but refund denied", ("consumer",)),
    ("Boss ne salary nahi di", ("wages",)),
    ("Landlord deposit nahi de raha", ("rent",)),
    ("I need help with inheritance", ()),
    ("", ()),
])
def test_suggested_guides_are_conservative(description, expected):
    assert suggest_topics(description) == expected


def test_checklist_progress_and_export():
    guide = GUIDES["phone"]
    assert next_step(guide, set()) == guide.steps[0]
    done = {guide.steps[0].title}
    assert next_step(guide, done) == guide.steps[1]
    output = export_checklist(guide, done)
    assert f"[x] {guide.steps[0].title}" in output
    assert f"[ ] {guide.steps[1].title}" in output
    assert "https://ceir.gov.in/" in output
    assert next_step(guide, {step.title for step in guide.steps}) is None


@pytest.mark.parametrize("guide", GUIDES.values())
def test_every_guide_has_a_verified_authority_link(guide):
    urls = [urlsplit(step.source[1]) for step in guide.steps if step.source]
    assert urls
    expected_hosts = {
        "rbi.org.in", "cybercrime.gov.in", "consumerhelpline.gov.in",
        "samadhan.labour.gov.in", "ceir.gov.in", "nalsa.gov.in",
    }
    assert all(url.scheme == "https" and not url.username and url.hostname in expected_hosts for url in urls)
