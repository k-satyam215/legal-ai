from backend.services.case_workspace import case_packet


def test_case_packet_keeps_user_facts_and_labels_missing_details():
    result = case_packet({"description": "A fence was moved.", "events": "Saturday: noticed a change."}, "other", set(), [])
    assert "A fence was moved." in result
    assert "Saturday: noticed a change." in result
    assert "State or union territory\nTo confirm" in result
    assert "No matching source attached." in result
    assert "https://nalsa.gov.in/faqs/" in result


def test_case_packet_omits_untrusted_links():
    result = case_packet({}, "other", set(), [{"source_url": "https://example.com/untrusted"}])
    assert "example.com" not in result


def test_general_action_plan_adapts_to_intake():
    from backend.services.case_workspace import action_guide

    missing = action_guide({}, "other")
    prepared = action_guide({"location": "Bihar", "events": "Monday", "records": "Receipt", "outcome": "Written answer"}, "other")
    assert missing.steps[0].title == "Identify the location involved"
    assert prepared.steps[0].title == "Check your timeline against the records"
    assert any(step.title == "Search for relevant sources" for step in prepared.steps)
    assert "Identify the location involved" in case_packet({}, "other", set(), [])


def test_portable_case_round_trip_restores_notes_and_progress():
    from backend.services.case_workspace import CASE_FIELDS, load_case, save_case

    notes = dict.fromkeys(CASE_FIELDS, "")
    notes["description"] = "मेरा फोन खो गया"
    completed = {"Protect your number and accounts"}
    payload = save_case(notes, "phone", completed)
    assert load_case(payload.encode("utf-8")) == (notes, "phone", list(completed))


def test_invalid_portable_case_files_are_rejected():
    import pytest

    from backend.services.case_workspace import CASE_FILE_LIMIT, load_case

    for data in (b"x" * (CASE_FILE_LIMIT + 1), b"[]", b"{broken", b'{"format":"legal-ai-case","version":2}'):
        with pytest.raises(ValueError):
            load_case(data)
