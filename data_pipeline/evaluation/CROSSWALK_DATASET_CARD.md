---
pretty_name: Indian Criminal Law Section Crosswalk (300-query test set)
task_categories:
  - text-retrieval
language:
  - en
  - hi
tags:
  - legal-information
  - india
  - section-crosswalk
  - source-derived
---

# Indian Criminal Law Section Crosswalk — 300 Query Set

This is a **narrow section-crosswalk lookup set**, not a legal-advice benchmark.
It contains 150 rows derived from the NCRB BNS↔IPC table and 150 from the NCRB
BNSS↔CrPC table. Each question asks which current-code section the NCRB table
lists beside a former-code section. The answer is a transcription of that
table relationship, not a claim that two provisions have identical legal
elements, punishments, exceptions, or applicability.

## Sources and provenance

- BNS↔IPC: https://www.ncrb.mha.gov.in/uploads/SankalanPortal/SectionTableBNS.html
- BNSS↔CrPC: https://www.ncrb.mha.gov.in/uploads/SankalanPortal/SectionTableBNSS.html
- Both source tables state **“For Reference only.”**
- `build_criminal_law_crosswalk.py` fetches the official tables, extracts rows
  with section identifiers on both sides, records SHA-256 hashes and URLs,
  and deterministically selects 150 examples from each table.
- The generator also writes the full extracted table rows used by the app's
  explicit crosswalk lookup feature.

## Review and limitations

`human_reviewed` is `false` on every row. These records are **official-table
derived and machine-extracted, not independently reviewed by an advocate**.
The extraction script checks orientation and structure, but this is not a
legal opinion or a general legal correctness test. The source table's own
reference-only caveat applies. The dataset does not include full statutory
text, personal data, case outcomes, or general legal Q&A.

Do not use this set to claim overall Indian-law accuracy, evaluate legal
advice quality, or train a model as a source of law. Keep it frozen as a
retrieval/cross-reference test split. If any discrepancy is found, preserve
the source hash and report the row ID and source URL.

## Fields

- `id`: stable row identifier derived from code family and section pair.
- `family`, `new_code`, `new_section`, `old_code`, `old_section`: extracted
  section identifiers.
- `new_heading`, `old_heading`: short headings as shown in the official table.
- `query`: synthetic English/Hinglish lookup question.
- `expected_new_section`, `expected_old_section`: exact table identifiers.
- `expected_answer`: source-scoped answer with the reference-only caveat.
- `source_url`, `source_sha256`, `source_note`: provenance.
- `human_reviewed`, `review_status`: explicit review state.
- `benchmark_scope`: states what the test does and does not evaluate.
