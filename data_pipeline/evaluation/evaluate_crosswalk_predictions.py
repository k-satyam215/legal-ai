"""Score predictions against the frozen 300-row criminal-law crosswalk set.

Predictions JSONL schema:
{"id":"bns-...","predicted_new_section":"318(4)","predicted_old_section":"420","abstained":false}

This evaluator measures section-pair lookup only. It does not measure legal
reasoning, advice correctness, or whether a correspondence is legally
equivalent. Do not score the gold file as if it were model output.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def normalize_section(value: object) -> str:
    return re.sub(r"\s+", "", str(value or "")).upper()


def score(dataset_path: Path, prediction_path: Path) -> dict:
    gold_rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pred_rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = {row["id"]: row for row in gold_rows}
    predictions: dict[str, dict] = {}
    for row in pred_rows:
        row_id = row.get("id")
        if row_id not in gold:
            raise ValueError(f"Prediction contains unknown row id: {row_id!r}")
        if row_id in predictions:
            raise ValueError(f"Duplicate prediction for row id: {row_id}")
        predictions[row_id] = row
    if not gold:
        raise ValueError("Gold dataset is empty")

    by_family: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "answered": 0, "exact_pair": 0})
    answered = exact = 0
    for row_id, truth in gold.items():
        family = truth["family"]
        metrics = by_family[family]
        metrics["total"] += 1
        pred = predictions.get(row_id, {})
        if pred.get("abstained") or not pred:
            continue
        answered += 1
        metrics["answered"] += 1
        if (
            normalize_section(pred.get("predicted_new_section")) == normalize_section(truth["expected_new_section"])
            and normalize_section(pred.get("predicted_old_section")) == normalize_section(truth["expected_old_section"])
        ):
            exact += 1
            metrics["exact_pair"] += 1

    total = len(gold)
    return {
        "scope": "official NCRB section-pair lookup only; not legal accuracy",
        "total_gold_rows": total,
        "predictions_submitted": len(predictions),
        "coverage": round(answered / total, 4),
        "exact_pair_accuracy_all_rows": round(exact / total, 4),
        "exact_pair_accuracy_answered_rows": round(exact / answered, 4) if answered else None,
        "by_family": {
            family: {
                **values,
                "coverage": round(values["answered"] / values["total"], 4) if values["total"] else 0.0,
                "exact_pair_accuracy": round(values["exact_pair"] / values["total"], 4) if values["total"] else 0.0,
            }
            for family, values in sorted(by_family.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data_pipeline/evaluation/criminal_law_crosswalk_test_300.jsonl")
    parser.add_argument("--predictions", required=True, help="Model/system prediction JSONL")
    args = parser.parse_args()
    print(json.dumps(score(Path(args.dataset), Path(args.predictions)), indent=2))


if __name__ == "__main__":
    main()
