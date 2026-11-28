"""Create source-disjoint train/validation/test JSONL splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def split_rows(rows: list[dict], seed: int = 41) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("review_status") != "approved":
            raise ValueError(f"{row.get('id', '<unknown>')}: only human-approved rows can be split")
        source_id = row.get("source_id")
        if not source_id:
            raise ValueError(f"{row.get('id', '<unknown>')}: source_id is required for leakage control")
        groups[str(source_id)].append(row)
    source_ids = sorted(groups)
    random.Random(seed).shuffle(source_ids)
    n = len(source_ids)
    if n < 3:
        raise ValueError("Need at least three independent source documents to create all splits")
    train_end = max(1, min(n - 2, int(n * .70)))
    val_end = max(train_end + 1, min(n - 1, int(n * .85)))
    selected = {
        "train": set(source_ids[:train_end]),
        "validation": set(source_ids[train_end:val_end]),
        "test": set(source_ids[val_end:]),
    }
    outputs = {name: [row for sid in sorted(ids) for row in groups[sid]] for name, ids in selected.items()}
    sets = [{row["source_id"] for row in split} for split in outputs.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Source leakage detected")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Reviewed JSONL with source_id and review_status=approved")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    source_path = Path(args.input)
    rows = [json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    outputs = split_rows(rows, args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split in outputs.items():
        target = out_dir / f"{name}.jsonl"
        target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split), encoding="utf-8")
        print(f"{name}: {len(split)} rows, {len({row['source_id'] for row in split})} sources")
    manifest = {
        "seed": args.seed,
        "input_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "source_counts": {name: len({row['source_id'] for row in split}) for name, split in outputs.items()},
        "row_counts": {name: len(split) for name, split in outputs.items()},
        "source_disjoint": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
