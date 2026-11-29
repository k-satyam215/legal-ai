# Kaggle QLoRA run guide

Notebook: [training/notebooks/legal-ai-qwen25-qlora-crosswalk.ipynb](notebooks/legal-ai-qwen25-qlora-crosswalk.ipynb)

## Run it

1. Download the notebook or open it from the GitHub repository and import it into Kaggle.
2. In notebook settings, enable Internet and select a GPU accelerator. Kaggle documents GPU selection under Notebook Settings → Accelerator; available hardware can vary by account and queue.
3. Choose **Save & Run All** and let the full notebook finish.
4. Download the output folder `legal-ai-crosswalk-run` from the completed Kaggle version. Keep the metrics JSON, prediction CSV, manifest, and adapter ZIP together.
5. Review failed predictions and the actual run metadata before adding any model-training claim to the resume.

The notebook pins the public test dataset and crosswalk table to immutable revisions. It excludes all 300 test pairs from the training candidates, then splits the remaining 749 pairs by family into train and validation. The base model and adapter are evaluated on the same 300 rows with deterministic decoding.

## What this run measures

It measures exact section-pair lookup and whether both codes can be parsed from a generated answer. It does not measure legal advice quality, legal reasoning, RAG, or whether two provisions have the same legal effect. The source tables are marked “For Reference only,” and these machine-extracted rows are not independently advocate-reviewed. The source-document split is not independent because train and test derive from the same two NCRB tables.

This is a Kaggle experiment only. It does not upload the adapter or integrate it into the live app. Qwen2.5-1.5B-Instruct is listed under Apache-2.0 on its model card; review the current terms before redistribution.

## Current status

The notebook is prepared but has **not** been executed on Kaggle. No adapter or model-comparison numbers exist yet. Do not describe the model as fine-tuned until a completed run and its artifacts have been checked.
