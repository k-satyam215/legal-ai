"""Offline regression report for the shipped NCRB cross-reference feature."""
import json
from collections import defaultdict
from pathlib import Path

from backend.core.evidence import approved_source_url
from backend.core.statute_crosswalk import crosswalk_answer

CASES = Path(__file__).with_name("crosswalk_policy_cases.jsonl")


def evaluate() -> dict:
    strata = defaultdict(lambda: {"passed": 0, "total": 0})
    failures = []
    with CASES.open(encoding="utf-8") as cases:
        for line in cases:
            if not line.strip():
                continue
            case = json.loads(line)
            result = crosswalk_answer(case["query"])
            citations = result["citations"] if result else []
            expected = case["sections"]
            actual = [citation["section"] for citation in citations]
            passed = actual == expected and all(
                approved_source_url(citation["source_url"])
                and citation["source_url"].endswith(case["source"])
                for citation in citations
            )
            passed = passed and (bool(result) == bool(expected))
            if result:
                passed = passed and "For Reference only" in result["analysis"]
            row = strata[case["group"]]
            row["total"] += 1
            row["passed"] += int(passed)
            if not passed:
                failures.append({"id": case["id"], "expected": expected, "returned": actual})
    return {
        "passed": sum(row["passed"] for row in strata.values()),
        "total": sum(row["total"] for row in strata.values()),
        "groups": dict(strata),
        "failures": failures,
    }


def main():
    report = evaluate()
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return int(not report["total"] or bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
