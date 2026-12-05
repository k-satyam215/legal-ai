import logging

from backend.core import telemetry
from data_pipeline.evaluation.crosswalk_regression import evaluate


def test_crosswalk_release_matrix():
    report = evaluate()
    assert report["total"] >= 40
    assert not report["failures"], report["failures"]


def test_nested_workflows_correlate_without_leaking_arguments(caplog):
    @telemetry.observe("retrieval")
    def retrieve():
        return []

    @telemetry.observe("source_review")
    def review(question):
        retrieve()
        return {"citations": []}

    with caplog.at_level(logging.INFO, logger=telemetry.__name__):
        with telemetry.workflow_trace() as trace:
            review("private synthetic question")

    assert len(trace["trace_id"]) == 32
    assert [span["operation"] for span in trace["spans"]] == ["retrieval", "source_review"]
    assert trace["spans"][-1]["outcome"] == "abstained"
    assert trace["trace_id"] in caplog.text
    assert "private synthetic question" not in caplog.text

    with telemetry.workflow_trace() as independent:
        assert independent["spans"] == []
        assert independent["trace_id"] != trace["trace_id"]
