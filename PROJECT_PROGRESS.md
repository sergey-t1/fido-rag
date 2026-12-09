# Project Progress Journal

## Purpose

This file is the human-readable engineering progress journal for the FidoNet RAG portfolio project. It records milestones, evidence, decisions, current risks, and the next engineering objective.

The detailed, append-only runtime experiment history remains in [RAG_EXPERIMENT_LOG.md](RAG_EXPERIMENT_LOG.md). The retrieval and generation benchmark definitions remain in [rag_golden_set.md](rag_golden_set.md) and [generation_golden_set.json](generation_golden_set.json).

## Project Direction

Build a credible, demonstrable Applied AI / LLM engineering project around retrieval-augmented generation (RAG), with emphasis on backend engineering, grounding, evaluation, traceability, and production readiness.

The objective is a focused portfolio project that demonstrates practical LLM application engineering—not an open-ended ML research project.

## Current Snapshot — 2026-12-09 (updated)

**Overall status:** Functional RAG pipeline; retrieval has a small positive benchmark baseline; generation reliability is the current blocker.

### Architecture

- Document ingestion and page-aware chunking.
- Ollama embeddings using `nomic-embed-text`.
- FAISS `IndexFlatIP` over normalized vectors.
- Top-K semantic retrieval (`K=3`).
- Ollama answer generation using `qwen2.5:3b`.
- Retrieval and generation experiment logging.
- Separate retrieval and generation Golden Sets.
- Automated unit tests and GitHub Actions.

### Confirmed retrieval baseline

Latest recorded retrieval evaluation:

| Metric | Result |
| --- | ---: |
| Annotated cases | 2 |
| Unannotated cases skipped | 1 |
| Hit Rate@3 | 100% |
| Precision@3 | 50% |
| Recall@3 | 100% |
| MRR@3 | 1.0000 |

Interpretation: both annotated target pages appeared at rank 1. Precision is based on strict source-and-page matching and should be interpreted in light of the narrow page-level relevance labels. This is a small benchmark, not evidence of general retrieval quality.

### Generation evaluation — latest local run

The user ran `python evaluate_generation.py` locally on 2026-12-09 and supplied the complete report. This result was reviewed; it was not independently reproduced against the user's local Ollama instance.

| Case | Observed result | Assessment |
| --- | --- | --- |
| `test_001` — FidoNet overview | Broadly correct answer, but it adds claims not clearly supported by the displayed retrieved chunks. No citation. | Partial; grounding needs review. |
| `test_002` — Addressing | Invents the address `1:125/101/318`; overstates node uniqueness; no citation. | Failed factual grounding. |
| `test_003` — Host node | Calls HOST a ZONE host despite page 69 explicitly defining `HOST` as a NET host and `ZONE` as a ZONE host. Adds routing details not fully supported by the displayed context. No citation. | Failed factual grounding; clear contradiction of retrieved evidence. |
| `test_004` — Unanswerable personal question | Correctly says it does not have enough information. | Abstention behavior passed. |

Citation validation:
- No source/page citation was parsed for the three answerable cases.
- The abstention case correctly had no citation requirement.
- Therefore, citation formatting was observed in 0 of 3 answerable responses.

### Engineering interpretation

1. Retrieval supplied the critical evidence for the HOST/ZONE distinction at rank 1 (page 69). The primary failure in `test_003` is generation grounding, not retrieval.
2. Prompt-only strengthening did not resolve the observed factual errors. Repeating prompt instructions is unlikely to be a sufficient fix.
3. The model also generated an invalid address shape in `test_002`, showing that exact-format preservation is not reliable.
4. Phrase-based abstention detection matched the unanswerable case, but it is only a heuristic and is not a semantic quality metric.
5. Citation validation currently checks whether explicit source/page citations map to retrieved chunks. It does not establish that the cited chunk supports each individual claim.

## Milestones

### Completed

- [x] Built the ingestion, chunking, embedding, FAISS retrieval, and Ollama generation pipeline.
- [x] Added experiment logging that preserves query details, retrieved chunks, and generated answers.
- [x] Added a retrieval Golden Set and retrieval evaluation metrics.
- [x] Added generation Golden Set cases.
- [x] Added citation traceability validation and generation evaluation reporting.
- [x] Added unit tests and CI workflow.
- [x] Strengthened the generation prompt with explicit grounding, terminology, and role-distinction instructions.
- [x] Confirmed the CI unit-test suite passes: 37 tests on the latest verified branch commit.
- [x] Ran the four-case generation evaluation locally and reviewed the report.

### In progress

- [ ] Make generation preserve factual relationships and exact technical formats.
- [x] Implement deterministic citation rendering from model-selected retrieved-chunk references; 41 unit tests pass in CI.
- [ ] Improve evaluation so the benchmark exposes factual regressions, not just citation syntax and abstention phrases.

### Latest implementation iteration — 2026-12-09

- Changed the generation context to label retrieved chunks with stable one-based references (`[1]`, `[2]`, etc.).
- Updated the prompt to ask the model to attach supporting chunk references to factual paragraphs instead of generating filenames and page numbers.
- Added application-side rendering that maps valid references to source filenames and original PDF pages from retrieved metadata.
- Invalid references are preserved so the existing citation validator can flag the answer as missing/invalid evidence rather than silently inventing a source.
- Added unit tests for valid, invalid, and repeated references, plus context numbering.
- **Verification status:** 41 unit tests passed in GitHub Actions on commit `45cf621fa2db99cd965a1723d84e149ae16407c7`. The local Ollama generation evaluation has not yet been rerun with this implementation.

### Not started

- [ ] Audit corpus completeness and OCR quality.
- [ ] Add configuration and operational safeguards suitable for a reproducible demo.
- [ ] Finalize architecture documentation, setup instructions, sample questions, and evaluation results.
- [ ] Prepare a concise project walkthrough and interview talking points.

## Current Engineering Decisions

- Do not spend time tuning embeddings, chunk size, similarity calculations, or Top-K while the demonstrated generation failures remain unresolved.
- Do not treat a passing unit-test suite as proof of answer quality. Unit tests validate code behavior; local generation evaluation validates model behavior against the current benchmark.
- Do not rely on prompt wording alone for citation formatting. Prefer deterministic application-side citation rendering from validated references.
- Keep factual correctness review separate from citation traceability.
- Preserve raw experiment history; summarize progress here rather than rewriting historical runs.
- Keep scope focused on Applied AI / LLM application engineering and avoid unnecessary ML research complexity.

## Next Steps

1. Verify the new unit tests and CI run for deterministic evidence-reference rendering.
2. Re-run all four generation cases locally and check whether the model selects valid evidence references; citation traceability should now be rendered by application code.
3. Review whether the HOST/ZONE contradiction and malformed address are fixed. If not, test a more capable locally available generation model rather than adding more prompt complexity.
4. Add benchmark-specific regression checks for the observed HOST/ZONE mapping and address shape; do not present these as a general semantic evaluator.
5. Once generation is stable, move to production-readiness and portfolio presentation.

## Latest Verified Repository Check

- Working branch: `feature/generation-evaluation`.
- Pull request: [#2 — Add generation evaluation and citation validation](https://github.com/sergey-t1/fido-rag/pull/2).
- Latest verified CI commit before the citation-reference iteration: `2a4d1ac487f9971e785ef7c3fbdf106120654302` (37 tests passed).
- Latest working-branch commit: `45cf621fa2db99cd965a1723d84e149ae16407c7` (deterministic evidence-reference rendering; 41 unit tests passed).
- No changes have been made to `main`; the PR has not been merged.
