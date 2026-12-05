"""Offline release gates for source policy and operational telemetry."""
import json
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import pytest

from backend.core import telemetry
from backend.core.evidence import approved_source_url, evidence_candidates
from backend.v2.chat_engine import chat_response
from backend.v2.router_v2 import route_deep_analysis


@pytest.mark.parametrize(("url", "allowed"), [
    ("https://indiacode.nic.in/handle/123456789/1", True),
    ("https://www.ncrb.mha.gov.in/uploads/source.html", True),
    ("https://indiankanoon.org/doc/123/", True),
    ("http://indiankanoon.org/doc/123/", False),
    ("https://example.org/doc/123/", False),
    ("https://indiankanoon.org/", False),
    ("https://indiankanoon.org:8443/doc/123/", False),
    ("https://indiankanoon.org/document name", False),
])
def test_source_policy(url, allowed):
    assert approved_source_url(url) is allowed


def test_evidence_requires_topical_overlap_and_provenance():
    question = "A fictional tenant asks about a withheld deposit."
    relevant = {"text": "A tenant requests the deposit.", "metadata": {"source": "https://indiankanoon.org/doc/123/"}}
    unrelated = {**relevant, "text": "The court records a criminal hearing."}
    unverified = {**relevant, "metadata": {"source": "https://example.org/reference"}}
    assert evidence_candidates(question, [unrelated, unverified, relevant]) == [relevant]


@pytest.fixture
def isolated_telemetry(monkeypatch):
    monkeypatch.setattr(telemetry, "_counts", defaultdict(Counter))
    monkeypatch.setattr(telemetry, "_latencies", defaultdict(lambda: deque(maxlen=256)))


def test_crosswalk_records_decision_without_input(isolated_telemetry, caplog):
    query = "What is the BNS equivalent of IPC section 420?"
    with caplog.at_level("INFO", logger=telemetry.__name__):
        response = chat_response(query, [])
    row = telemetry.snapshot()["workflows"]["chat"]
    assert response["citations"]
    assert "_outcome" not in response
    assert row["outcomes"] == {"crosswalk": 1}
    event = json.loads(caplog.records[-1].message)
    assert set(event) == {"event", "operation", "outcome", "duration_ms"}
    assert query not in caplog.text


def test_source_failure_is_counted_without_exposing_failure_text(monkeypatch, isolated_telemetry, caplog):
    from backend.v2 import legal_advisor_v2

    def fail(*args, **kwargs):
        raise RuntimeError("private test placeholder")

    monkeypatch.setattr(legal_advisor_v2, "smart_retrieve", fail)
    response = route_deep_analysis("Landlord tenant rent deposit")
    assert not response["citations"]
    assert not response["notice_applicable"]
    assert "_outcome" not in response
    assert telemetry.snapshot()["workflows"]["source_review"]["outcomes"] == {"error": 1}
    assert "private test placeholder" not in caplog.text


def test_concurrent_metrics_use_bounded_latency_window(isolated_telemetry):
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda n: telemetry.record("notice", "completed", n), range(300)))
    row = telemetry.snapshot()["workflows"]["notice"]
    assert row["total"] == 300
    assert row["latency_samples"] == 256
    assert 250 <= row["p95_ms"] < 300
