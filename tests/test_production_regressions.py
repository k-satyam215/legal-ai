from backend.services.notice_generator import generate_notice_pdf_bytes, generate_notice_text
from backend.v2 import chat_engine, legal_advisor_v2


def test_deep_review_rejects_unrelated_retrieval(monkeypatch):
    monkeypatch.setattr(legal_advisor_v2, "smart_retrieve", lambda *args, **kwargs: [
        {"text": "A case concerning a criminal prosecution and bail.",
         "metadata": {"law_name": "Criminal case", "source": "https://indiankanoon.org/doc/1/"}},
    ])

    result = legal_advisor_v2.get_deep_analysis(
        "A tenant returned the keys and has not received their refundable deposit.",
        "rent",
    )

    assert result["citations"] == []
    assert not result["notice_applicable"]
    assert "Not estimated" in result["timeline_estimate"]


def test_hosted_chat_returns_candidate_source_without_generation(monkeypatch):
    passage = "Records identify the deposit paid by the tenant after signing."
    url = "https://indiankanoon.org/doc/1/"
    monkeypatch.setattr(chat_engine, "LLM_PROVIDER", "retrieval")
    monkeypatch.setattr(legal_advisor_v2, "smart_retrieve", lambda *args, **kwargs: [
        {"text": passage, "metadata": {"law_name": "Candidate ruling", "source": url}},
    ])

    def unexpected_provider_call(*args, **kwargs):
        raise AssertionError("Source-only mode should not call the LLM")

    monkeypatch.setattr(chat_engine, "call_llm", unexpected_provider_call)
    result = chat_engine.chat_response("Tenant requests deposit refund.", [])

    assert result["citations"][0]["source_url"] == url
    assert result["citations"][0]["excerpt"] == passage


def test_notice_uses_supplied_facts_and_exports_current_text():
    draft = generate_notice_text(
        "deposit_refund", "[Tenant]", "[Tenant address]", "[Landlord]",
        "[Landlord address]", "Keys were returned.", "Refund the deposit.", "",
    )

    assert "Keys were returned." in draft
    assert "Refund the deposit." in draft
    assert "undamaged" not in draft
    assert "unverified" not in draft
    assert generate_notice_pdf_bytes(draft + "\nEdited <fact> & note.").startswith(b"%PDF")
