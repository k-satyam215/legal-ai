# Training data

This directory intentionally contains no generated legal answers or copied statutes. Create JSONL from reviewed, licensed primary-source passages. `data_pipeline/evaluation/seed_questions.jsonl` contains 24 question prompts only; it has no legal answer labels and is not a gold evaluation set. Have independent reviewers curate labels and outputs. Keep each source document together when splitting; `data_pipeline/evaluation/prepare_splits.py` prevents a source from appearing in multiple splits.

Each row must contain:

```json
{"id":"qa-0001","source_id":"official-source-doc-id","source_url":"https://...","jurisdiction":"India","effective_from":"YYYY-MM-DD","effective_to":null,"question":"User-style Hinglish question","context":"Exact reviewed excerpt(s) with section labels","answer":"Human-reviewed concise response","citations":["Act, section"],"review_status":"approved","reviewer":"reviewer-id"}
```

Treat teacher-generated rows as `draft`; a reviewer must confirm the answer is supported, current, properly scoped, and correctly cited before changing the status to `approved`. Remove personal/case data. Verify source license and model license before redistribution.
