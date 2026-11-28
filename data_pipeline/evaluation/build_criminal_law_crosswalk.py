"""Build an official-table-derived BNS/IPC and BNSS/CrPC crosswalk set.

The NCRB tables explicitly say "For Reference only". This script preserves
that limitation in every row and does not claim that mapped provisions are
legally identical. It stores section identifiers and short table headings,
not full statutory provisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup


SOURCES = {
    "BNS": {
        "new_law": "Bharatiya Nyaya Sanhita, 2023",
        "old_law": "Indian Penal Code, 1860",
        "url": "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/SectionTableBNS.html",
        "old_code": "IPC",
        "new_code": "BNS",
    },
    "BNSS": {
        "new_law": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "old_law": "Code of Criminal Procedure, 1973",
        "url": "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/SectionTableBNSS.html",
        "old_code": "CrPC",
        "new_code": "BNSS",
    },
}
SECTION_AT_START = re.compile(
    r"^\s*(?:section\s*)?(\d+[A-Za-z]?(?:\s*\([^)]+\))*)\s*(?:[.):-]\s*)?(.*)$",
    re.IGNORECASE,
)
REFERENCE_ONLY = "NCRB table is marked 'For Reference only'; this correspondence does not establish identical legal effect or applicability."


def parse_section_cell(value: str) -> tuple[str, str] | None:
    value = " ".join(value.replace("\xa0", " ").split())
    if value.lower() in {"new section", "new sub-section", "deleted", "—", "-"}:
        return None
    match = SECTION_AT_START.match(value)
    if not match:
        return None
    section = re.sub(r"\s+", "", match.group(1))
    description = match.group(2).strip(" .:-–")
    if not section or section.lower() in {"new", "deleted"}:
        return None
    return section, description


def fetch_pairs(family: str) -> tuple[list[dict], str]:
    source = SOURCES[family]
    response = requests.get(source["url"], timeout=45, headers={"User-Agent": "legal-ai-crosswalk-dataset/1.0"})
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    soup = BeautifulSoup(response.content, "html.parser")
    tables = soup.find_all("table")
    if not tables:
        raise RuntimeError(f"No HTML table found at {source['url']}")

    # NCRB publishes both directions. Read the first direction only so rows
    # are not duplicated in the runtime lookup or test split.
    rows = []
    for tr in tables[0].find_all("tr"):
        cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
        if len(cells) >= 2:
            rows.append(cells[:2])
    if not rows or source["new_law"].casefold() not in rows[0][0].casefold():
        raise RuntimeError(f"Unexpected table orientation for {family}; refusing to guess mapping direction")

    pairs, seen = [], set()
    for current_cell, old_cell in rows[1:]:
        current = parse_section_cell(current_cell)
        old = parse_section_cell(old_cell)
        if not current or not old:
            continue
        new_section, new_description = current
        old_section, old_description = old
        key = (new_section, old_section)
        if key in seen:
            continue
        seen.add(key)
        row_id = hashlib.sha256(f"{family}|{new_section}|{old_section}".encode()).hexdigest()[:16]
        pairs.append({
            "id": f"{family.lower()}-{row_id}",
            "family": family,
            "new_law": source["new_law"],
            "new_code": source["new_code"],
            "new_section": new_section,
            "new_heading": new_description,
            "old_law": source["old_law"],
            "old_code": source["old_code"],
            "old_section": old_section,
            "old_heading": old_description,
            "source_url": source["url"],
            "source_sha256": digest,
            "source_note": REFERENCE_ONLY,
            "review_status": "official_table_extracted_not_independently_reviewed",
            "human_reviewed": False,
        })
    return pairs, digest


def build_test_rows(pairs: dict[str, list[dict]], count: int) -> list[dict]:
    per_family = count // len(pairs)
    remainder = count % len(pairs)
    selected = []
    for index, (family, rows) in enumerate(pairs.items()):
        take = per_family + (1 if index < remainder else 0)
        if len(rows) < take:
            raise RuntimeError(f"{family} has only {len(rows)} eligible pairs; {take} required")
        # Spread examples across each table instead of taking its opening rows.
        indexes = [round(i * (len(rows) - 1) / max(take - 1, 1)) for i in range(take)]
        selected.extend(rows[i] for i in indexes)

    test_rows = []
    for row in selected:
        question = (
            f"NCRB ke corresponding-section table ke mutabik, {row['old_code']} section "
            f"{row['old_section']} ke saamne kaunsa {row['new_code']} section listed hai?"
        )
        test_rows.append({
            **row,
            "query": question,
            "expected_new_section": row["new_section"],
            "expected_old_section": row["old_section"],
            "expected_answer": (
                f"The NCRB table lists {row['new_code']} section {row['new_section']} beside "
                f"{row['old_code']} section {row['old_section']}. {REFERENCE_ONLY}"
            ),
            "benchmark_scope": "section-crosswalk lookup only; not a legal-advice or legal-equivalence benchmark",
        })
    return test_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--test-output", default="data_pipeline/evaluation/criminal_law_crosswalk_test_300.jsonl")
    parser.add_argument("--runtime-output", default="backend/core/data/statute_crosswalk.jsonl")
    args = parser.parse_args()
    if args.count < 2:
        raise SystemExit("--count must be at least 2")

    parsed = {}
    for family in SOURCES:
        parsed[family], digest = fetch_pairs(family)
        print(f"{family}: {len(parsed[family])} source-derived pairs; sha256={digest}")
    test_rows = build_test_rows(parsed, args.count)
    runtime_rows = [row for family_rows in parsed.values() for row in family_rows]
    write_jsonl(Path(args.test_output), test_rows)
    write_jsonl(Path(args.runtime_output), runtime_rows)
    print(f"Wrote {len(test_rows)} test rows and {len(runtime_rows)} runtime crosswalk rows")


if __name__ == "__main__":
    main()
