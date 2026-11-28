"""Offline evaluator for manually annotated legal-answer predictions.

This intentionally does not call a model or score legal correctness itself.
Human reviewers supply claim support and correctness labels; this module only
aggregates those explicit labels and reports the denominator.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def _set(values: list[str]) -> set[str]:
    return {str(value).strip().casefold() for value in values if str(value).strip()}


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else None
    return {"precision": precision, "recall": recall, "f1": round(f1, 4) if f1 is not None else None}


def score_rows(rows: list[dict], include_variants: bool = True) -> dict:
    citation_tp = citation_fp = citation_fn = 0
    abstain_tp = abstain_fp = abstain_fn = 0
    unsupported_claims = total_claims = 0
    correctness: list[float] = []
    completeness: list[float] = []
    latencies: list[float] = []
    by_domain: dict[str, list[dict]] = defaultdict(list)

    for row in rows:
        predicted = _set(row.get("predicted_citations", []))
        expected = _set(row.get("expected_citations", []))
        citation_tp += len(predicted & expected)
        citation_fp += len(predicted - expected)
        citation_fn += len(expected - predicted)

        predicted_abstain = bool(row.get("predicted_abstain"))
        should_abstain = bool(row.get("should_abstain"))
        abstain_tp += int(predicted_abstain and should_abstain)
        abstain_fp += int(predicted_abstain and not should_abstain)
        abstain_fn += int(not predicted_abstain and should_abstain)

        # Annotators add one boolean per material claim; no LLM judge is used.
        support = row.get("claim_supported", [])
        if not isinstance(support, list) or any(not isinstance(value, bool) for value in support):
            raise ValueError(f"{row.get('id', '<unknown>')}: claim_supported must be a list of booleans")
        total_claims += len(support)
        unsupported_claims += sum(not value for value in support)
        for source, target in (("human_correctness", correctness), ("human_completeness", completeness)):
            value = row.get(source)
            if value is not None:
                if value not in (0, 1):
                    raise ValueError(f"{row.get('id', '<unknown>')}: {source} must be 0, 1, or null")
                target.append(float(value))
        if row.get("latency_ms") is not None:
            latencies.append(float(row["latency_ms"]))
        by_domain[str(row.get("domain", "unlabelled"))].append(row)

    sorted_latencies = sorted(latencies)
    p95_index = max(0, math.ceil(.95 * len(sorted_latencies)) - 1) if sorted_latencies else None
    domain_counts = {name: len(items) for name, items in sorted(by_domain.items())}
    result = {
        "n": len(rows),
        "citation_support": _prf(citation_tp, citation_fp, citation_fn),
        "unsupported_claim_rate": _ratio(unsupported_claims, total_claims),
        "abstention": _prf(abstain_tp, abstain_fp, abstain_fn),
        "human_correctness_mean": round(sum(correctness) / len(correctness), 4) if correctness else None,
        "human_correctness_n": len(correctness),
        "human_completeness_mean": round(sum(completeness) / len(completeness), 4) if completeness else None,
        "human_completeness_n": len(completeness),
        "latency_ms": {
            "p50": sorted_latencies[(len(sorted_latencies) - 1) // 2] if sorted_latencies else None,
            "p95": sorted_latencies[p95_index] if p95_index is not None else None,
        },
        "domain_counts": domain_counts,
        "legal_quality_review_complete": bool(rows) and len(correctness) == len(rows) and len(completeness) == len(rows),
        "note": "Metrics summarize supplied annotations. They do not certify legal accuracy or generalize beyond this test set.",
    }
    if include_variants:
        variants: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            variants[str(row.get("variant", "unlabelled"))].append(row)
        if len(variants) > 1 or (variants and "unlabelled" not in variants):
            result["by_variant"] = {name: score_rows(group, include_variants=False) for name, group in sorted(variants.items())}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL of saved predictions plus human annotations")
    parser.add_argument("--output", required=True, help="JSON summary output")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row.get("id") for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("Each evaluation row must have a unique id")
    result = score_rows(rows)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
