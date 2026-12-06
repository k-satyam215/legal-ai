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
