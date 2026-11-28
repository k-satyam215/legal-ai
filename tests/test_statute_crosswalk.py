import json
from pathlib import Path

from backend.core.statute_crosswalk import crosswalk_answer, load_crosswalk, lookup_crosswalk


def test_ipc_420_is_listed_as_bns_318_4_with_reference_only_caveat():
    result = crosswalk_answer("IPC section 420 ka corresponding BNS section kya hai?")
    assert result is not None
    assert result["laws"] == ["Bharatiya Nyaya Sanhita, 2023 Section 318(4)"]
    assert "For Reference only" in result["analysis"]
    assert result["citations"][0]["source_url"].startswith("https://www.ncrb.mha.gov.in/")


def test_crpc_154_cross_reference_points_to_bnss_173():
    result = crosswalk_answer("CrPC section 154 corresponding BNSS section")
    assert result is not None
    assert result["laws"] == ["Bharatiya Nagarik Suraksha Sanhita, 2023 Section 173"]
    assert "For Reference only" in result["analysis"]


def test_mapping_is_exact_and_not_triggered_for_general_legal_question():
    assert lookup_crosswalk("IPC 420 and BNS section 318 corresponding")
    assert lookup_crosswalk("Landlord is not returning my deposit") == []
    assert lookup_crosswalk("IPC section 420 punishment") == []


def test_unknown_section_does_not_invent_a_cross_reference():
    assert crosswalk_answer("IPC section 999999 corresponding BNS section") is None


def test_dataset_has_300_source_linked_pairs_and_explicit_review_status():
    path = Path("data_pipeline/evaluation/criminal_law_crosswalk_test_300.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 300
    assert len({row["id"] for row in rows}) == 300
    assert {row["family"] for row in rows} == {"BNS", "BNSS"}
    assert all(row["source_url"].startswith("https://www.ncrb.mha.gov.in/") for row in rows)
    assert all(row["human_reviewed"] is False for row in rows)
    assert all("For Reference only" in row["source_note"] for row in rows)


def test_runtime_table_contains_expected_official_cross_references():
    rows = load_crosswalk()
    assert len(rows) > 1000
    assert any(row["family"] == "BNS" and row["old_section"] == "420" and row["new_section"] == "318(4)" for row in rows)
    assert any(row["family"] == "BNSS" and row["old_section"] == "154" and row["new_section"] == "173" for row in rows)


def test_router_uses_official_crosswalk_without_calling_llm(monkeypatch):
    from backend.v2 import router_v2

    def unexpected(*args, **kwargs):
        raise AssertionError("Crosswalk lookup must not call the classifier or answer LLM")

    monkeypatch.setattr(router_v2, "classify_query_v2", unexpected)
    monkeypatch.setattr(router_v2, "get_legal_advice_v2", unexpected)
    result = router_v2.route_query_v2("IPC section 420 corresponding BNS section")
    assert result["classification"]["case_type"] == "criminal"
    assert result["request_id"]
    assert "For Reference only" in result["analysis"]
    assert result["citations"][0]["source_url"].startswith("https://www.ncrb.mha.gov.in/")


def test_chat_uses_crosswalk_without_retrieval_or_llm(monkeypatch):
    from backend.v2 import chat_engine

    monkeypatch.setattr(chat_engine, "scan_injection", lambda _: (False, 0.0))

    def unexpected(*args, **kwargs):
        raise AssertionError("Crosswalk lookup must bypass retrieval and model generation")

    monkeypatch.setattr(chat_engine, "smart_retrieve", unexpected)
    monkeypatch.setattr(chat_engine, "call_llm", unexpected)
    result = chat_engine.chat_response("CrPC section 154 corresponding BNSS section", [], session_id="crosswalk-test")
    assert result["detected_intent"] == "statute_crosswalk"
    assert "BNSS section 173" in result["reply"]
    assert result["citations"][0]["source_url"].startswith("https://www.ncrb.mha.gov.in/")


def test_crosswalk_prediction_evaluator_reports_accuracy_and_coverage(tmp_path):
    from data_pipeline.evaluation.evaluate_crosswalk_predictions import score

    dataset = tmp_path / "gold.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    rows = [
        {"id": "one", "family": "BNS", "expected_new_section": "318(4)", "expected_old_section": "420"},
        {"id": "two", "family": "BNSS", "expected_new_section": "173", "expected_old_section": "154"},
    ]
    preds = [
        {"id": "one", "predicted_new_section": "318 (4)", "predicted_old_section": "420"},
        {"id": "two", "abstained": True},
    ]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    predictions.write_text("".join(json.dumps(row) + "\n" for row in preds), encoding="utf-8")
    result = score(dataset, predictions)
    assert result["coverage"] == 0.5
    assert result["exact_pair_accuracy_all_rows"] == 0.5
    assert result["exact_pair_accuracy_answered_rows"] == 1.0


def test_crosswalk_prediction_evaluator_rejects_unknown_ids(tmp_path):
    from data_pipeline.evaluation.evaluate_crosswalk_predictions import score
    import pytest

    dataset = tmp_path / "gold.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    dataset.write_text(json.dumps({"id": "known", "family": "BNS", "expected_new_section": "1", "expected_old_section": "1"}) + "\n", encoding="utf-8")
    predictions.write_text(json.dumps({"id": "unknown", "predicted_new_section": "1", "predicted_old_section": "1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown row id"):
        score(dataset, predictions)
