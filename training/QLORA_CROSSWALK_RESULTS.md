# QLoRA crosswalk experiment results

Run: Kaggle notebook `Legal AI - Qwen2.5 QLoRA Crosswalk`, completed 2026-11-29 (Asia/Kolkata). The notebook is [available on Kaggle](https://www.kaggle.com/code/ksatyam215/legal-ai-qwen2-5-qlora-crosswalk).

## Setup

- Base: `Qwen/Qwen2.5-1.5B-Instruct`; QLoRA NF4 4-bit with LoRA rank 16.
- Hardware: Kaggle Tesla T4 (14.56 GiB reported VRAM); deterministic greedy decoding.
- Data: 637 training, 112 validation, and 300 frozen test pairs (150 BNS↔IPC, 150 BNSS↔CrPC). All 300 exact test pairs were excluded from training. The split is pair-disjoint, not source-document-disjoint; all examples come from two NCRB tables.
- Training: seed 41, 3 epochs, per-device batch 2, gradient accumulation 8, learning rate 2e-4; 117 optimizer steps, 644.5 seconds. Best validation loss: 0.08103.
- Scoring: exact-pair match requires both expected section codes in the answer. Coverage means both codes could be parsed. Caveat rate checks for the NCRB “For Reference only” statement.

## Results

| Model | Exact pair | Coverage | Reference-only caveat | Mean latency | Generated tokens/s | Peak allocated GPU memory |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0/300 (0%) | 1/300 (0.33%) | 1/300 (0.33%) | 0.880 s/query | 58.52 | 0.513 GiB |
| QLoRA | 45/300 (15%) | 300/300 (100%) | 300/300 (100%) | 1.272 s/query | 34.87 | 0.984 GiB |

| Family | Base exact pair | QLoRA exact pair |
|---|---:|---:|
| BNS↔IPC (n=150) | 0/150 (0%) | 10/150 (6.67%) |
| BNSS↔CrPC (n=150) | 0/150 (0%) | 35/150 (23.33%) |

The adapter improved this narrow test over a base model that almost never returned parseable section pairs, but 15% exact-pair accuracy is still poor. It must not be presented as a reliable legal lookup system. Higher coverage and caveat compliance do not mean answers are correct.

## Limitations and artifact status

The source tables say “For Reference only”; rows are machine-extracted and have not been independently reviewed by an advocate. Test pairs are withheld, but training and test rows share source tables, so this is not source-document-disjoint evaluation. It does not measure general legal reasoning, legal advice correctness, retrieval quality, citation correctness, or performance in the deployed app. Speed is a single Kaggle notebook run, not a serving benchmark. The adapter was not integrated into the live app or published on Hugging Face. Kaggle saved the adapter archive, metrics JSON, predictions CSV, and run manifest under `/kaggle/working/legal-ai-crosswalk-run/`; download the archive from the Kaggle session before its temporary working files are lost.
