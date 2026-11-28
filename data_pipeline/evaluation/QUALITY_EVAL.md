# Beyond the smoke evaluation

`eval_v2.py` is a live integration smoke check. Its eight examples, keyword-hit rate and required-field checks do not measure legal correctness. It also invokes the live router, so results can vary with model, retrieval index, cache and provider behavior. Do not report those numbers as legal accuracy.

Use `quality_eval.py` for saved, manually annotated outputs. Each JSONL row should include:

```json
{"id":"case-001","variant":"rag","domain":"consumer","predicted_citations":["Consumer Protection Act, 2019 section 35"],"expected_citations":["Consumer Protection Act, 2019 section 35"],"predicted_abstain":false,"should_abstain":false,"claim_supported":[true,true,false],"human_correctness":1,"human_completeness":0,"latency_ms":840}
```

The labels above illustrate the format only; they are not a legal-answer gold label. Obtain independent human review and adjudication. Keep questions, outputs and personal facts out of committed benchmark artifacts. Report source disjointness, exact model/index/prompt versions, reviewer protocol, and limitations. Use `variant` values such as `base`, `rag`, `finetuned`, and `finetuned_rag` to get separate aggregates.

To prepare training/validation/test splits from an approved QA JSONL:

```bash
python data_pipeline/evaluation/prepare_splits.py --input reviewed_qa.jsonl --output-dir training/data --seed 41
```

Then create `train.jsonl` and `validation.jsonl` using source-disjoint splits and run QLoRA on a compatible Linux GPU environment. Keep a separate human-reviewed, frozen test set; never tune on it.
