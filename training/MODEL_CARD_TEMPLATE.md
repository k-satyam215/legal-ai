# [Adapter name]

## Intended use

Optional response-format/style adapter for the Legal AI RAG prototype. It is not a legal knowledge base, lawyer, or source of current law. Always serve behind retrieval, citation display, and abstention behavior.

## Training data

- Dataset/revision/hash: [fill in]
- Number of approved examples and source documents: [fill in]
- Reviewer protocol and agreement: [fill in]
- Split method: source-disjoint 70/15/15, seed [fill in]
- Personal-data screening and source-license review: [fill in]

## Base model and license

- Checkpoint/revision: [fill in]
- License and permitted redistribution: [link and review]
- Adapter/config hash: [fill in]

## Evaluation

Report a frozen source-disjoint test set, base vs RAG vs adapter vs adapter+RAG results, legal reviewer agreement, supported citation precision/recall, unsupported-claim rate, abstention, and latency with hardware. Attach failure examples and confidence intervals. Do not report a single “legal accuracy” claim.

## Limitations

[Domains, states, languages, dates and source types not represented. Known failure cases.]

## Safety

Not for legal advice, emergency response, case outcome decisions, or autonomous filing. Do not use the adapter without retrieved evidence. Escalate high-impact or time-sensitive issues to a qualified professional.
