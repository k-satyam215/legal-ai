"""Tests for backend.v2.chat_engine — retrieval-grounded chat and intent labels."""
from backend.v2.chat_engine import chat_response, _detect_intent


class TestDetectIntent:
    def test_phone_lost_detected(self):
        assert _detect_intent("mera phone kho gaya hai") == "phone_lost"

    def test_phone_stolen_detected(self):
        assert _detect_intent("kisi ne mera phone chori kar liya") == "phone_stolen"

    def test_deposit_refund_detected(self):
        assert _detect_intent("security deposit wapas nahi mil raha") == "deposit_refund"

    def test_consumer_complaint_detected(self):
        assert _detect_intent("amazon se refund nahi mil raha") == "consumer_complaint"

    def test_salary_unpaid_detected(self):
        assert _detect_intent("company ne salary nahi diya 2 mahine se") == "salary_unpaid"

    def test_fir_refused_detected(self):
        assert _detect_intent("police fir nahi le rahi") == "fir_refused"

    def test_eviction_detected(self):
        assert _detect_intent("landlord force se ghar se nikal raha hai") == "eviction"

    def test_cyber_fraud_detected(self):
        assert _detect_intent("online fraud ho gaya OTP diya tha") == "cyber_fraud"

    def test_documents_detected(self):
        assert _detect_intent("kaunse documents chahiye FIR ke liye") == "documents"

    def test_no_intent_returns_none(self):
        assert _detect_intent("xyz random text with no signal words") is None

class TestChatResponse:
    def test_known_intent_is_label_not_static_legal_answer(self, mock_llm, mock_retriever_rent):
        result = chat_response("mera phone kho gaya", [])
        assert result["quick_card"] is None
        assert result["detected_intent"] == "phone_lost"
        assert mock_llm["chat"].called

    def test_phone_stolen_uses_retrieved_context(self, mock_llm, mock_retriever_rent):
        result = chat_response("mera phone chori ho gaya", [])
        assert result["quick_card"] is None
        assert result["detected_intent"] == "phone_stolen"
        assert mock_llm["chat"].called

    def test_llm_path_for_unmatched_intent(self, mock_llm, mock_retriever_rent):
        result = chat_response("kya mujhe vakil ki zaroorat padegi is case me", [])
        assert result["quick_card"] is None
        assert isinstance(result["reply"], str)
        assert len(result["reply"]) > 0

    def test_llm_exception_returns_safe_error_message(self, monkeypatch, mock_retriever_rent):
        def boom(*a, **k):
            raise RuntimeError("LLM down")
        monkeypatch.setattr("backend.v2.chat_engine.call_llm", boom)

        result = chat_response("ek naya sawal hai jo intent match nahi karega bilkul", [])
        assert "technical error" in result["reply"].lower()
        assert result["needs_deep_advice"] is False

    def test_needs_deep_advice_for_legal_keywords(self, mock_llm, mock_retriever_rent):
        result = chat_response("Is case me konsi section lagti hai aur court me kya hoga", [])
        assert result["needs_deep_advice"] is True

    def test_response_has_all_required_keys(self, mock_llm, mock_retriever_rent):
        result = chat_response("kuch general sawal hai is bare me detail me batao please", [])
        assert set(result.keys()) == {"reply", "quick_card", "needs_deep_advice", "suggested_action", "detected_intent", "citations"}
