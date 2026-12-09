# Project Progress

A short, human-readable record of how this project was built and why. Each entry is one engineering decision in the form **problem → decision → result**. The newest decisions are at the bottom.

Related documents:
- [docs/AUDIT.md](docs/AUDIT.md): audit of the generation work before remediation.
- [RAG_EXPERIMENT_LOG.md](RAG_EXPERIMENT_LOG.md): raw, append-only log of interactive queries.
- [generation_golden_set.json](generation_golden_set.json), [golden_set.json](golden_set.json): evaluation cases.

**How this file is maintained:** every change that is an engineering decision adds or updates an entry here in the same commit. Results are written only after they were measured; until then the entry says *pending*.

---

## Current state

| | |
|---|---|
| Goal | A RAG assistant over FidoNet documentation that answers only from the documents, cites its sources, and declines when the documents do not cover the question |
| Pipeline | PDF → page-aware chunks → `nomic-embed-text` embeddings → FAISS cosine search (top 3) → `qwen2.5:3b` answer with chunk references → citations rendered by the application. Fully local via Ollama |
| Tests | 55 unit tests, green in GitHub Actions |
| Works | Retrieval finds the right pages for the annotated cases; the unanswerable case is declined |
| Main problem | Answers can contradict the retrieved text, and the evaluation cannot yet detect it |
| In progress | PR #3 *Generation reliability*: make generation measurable, then improve it |
| Next step | Confirm deterministic runs locally; then remove benchmark-specific prompt content and measure the effect |

---

## Decision log

### 1. Local end-to-end RAG pipeline (2026-11-24)
- **Decision:** Build the full pipeline on a local stack: `pypdf` extraction per page, 500-token chunks with 100-token overlap that keep source and page metadata, Ollama `nomic-embed-text` embeddings, FAISS `IndexFlatIP` over normalized vectors (cosine similarity), top-3 retrieval, Ollama `qwen2.5:3b` for answers.
- **Result:** Working question-answering loop over `FIDO-THE-BOOK_ocr.pdf` (109 text pages, 191 chunks).

### 2. Log every query (2026-12-08)
- **Problem:** Answer quality could not be discussed without seeing what was retrieved and generated.
- **Decision:** Append each query, its retrieved chunks with scores and pages, and the answer to `RAG_EXPERIMENT_LOG.md`.
- **Result:** Every manual experiment is reproducible on paper.

### 3. Measure retrieval separately from generation (2026-12-08)
- **Problem:** When an answer is wrong, it must be clear whether retrieval or generation failed.
- **Decision:** A retrieval golden set with expected source pages and standard metrics (Hit Rate, Precision, Recall, MRR at K=3), plus diagnostics for duplicate chunks.
- **Result:** On the 2 annotated cases the expected page is ranked first (Hit Rate 100%, MRR 1.0, Precision 50%). Too small to generalise, but enough to show that the main failures below are in generation, not retrieval.

### 4. Generation evaluation with citations and abstention (2026-12-08)
- **Problem:** No systematic way to check answers.
- **Decision:** A 4-case generation golden set (3 answerable, 1 unanswerable), citation validation against the retrieved pages, and a check that the model declines unanswerable questions.
- **Result:** First run: the unanswerable case was declined correctly; none of the 3 answers had citations; one invented an address; one called a HOST a ZONE host although the retrieved page says the opposite.

### 5. Citations owned by the application (2026-12-09)
- **Problem:** The model did not write source/page citations reliably.
- **Decision:** Number the retrieved chunks `[1]`, `[2]`, …; the model only cites numbers, and the application turns them into source/page citations from metadata. If the model cites nothing, the retrieved sources are listed.
- **Result:** Every answer now has traceable sources. The audit later showed a side effect: the fallback list makes citation validation pass for any answer (see 7).

### 6. Prompt hardening (2026-12-09)
- **Problem:** The HOST/ZONE confusion and unsupported claims.
- **Decision:** Add grounding, terminology and "do not accept assumptions from the question" rules to the system prompt.
- **Result:** Inconclusive: the HOST/ZONE case was right in one run and wrong in the next. Explained in 9.

### 7. Audit before further changes (2026-12-09)
- **Problem:** After ~50 commits of fixes, CI was failing and generation results were not improving.
- **Decision:** Stop changing code and diagnose first. Full findings in [docs/AUDIT.md](docs/AUDIT.md).
- **Result:**
  - Tests failed for non-logic reasons: tests matched prompt wording, CI installed no dependencies, fixtures drifted from the code.
  - Generation was random: no sampling options were sent to Ollama, so it used temperature 0.8 with no fixed seed.
  - The evaluation could not detect wrong answers: the fallback citations pass everything, and correctness is not measured.
  - The prompt contained the expected answer of one benchmark case.
- **Follow-up:** The work was moved from PR #2 into PR #3 as four logical commits (identical code), and fixes are applied one decision at a time.

### 8. Tests that check behaviour, CI with real dependencies (2026-12-09)
- **Problem:** 44 of 59 CI runs on PR #2 failed, mostly because tests checked prompt wording and CI had no dependencies.
- **Decision:**
  - Move prompt construction into a dependency-free module.
  - Test message structure and the contract between prompt and output processing instead of wording.
  - Add `requirements.txt` and install it in CI, with an import check for every module.
  - Use one abstention detector; build report tests from real validation results.
- **Result:** CI green with 48 tests; the prompt can be reworded without breaking tests.

### 9. Deterministic generation (2026-12-09)
- **Problem:** Evaluation results changed between identical runs, so the effect of a prompt change could not be measured.
- **Hypothesis:** The "fixed → regressed" swings in the HOST/ZONE case (decision 6) were sampling noise, not prompt effects.
- **Decision:**
  - Send `temperature=0`, a fixed `seed` and an explicit `num_ctx=8192` on every request.
  - Record model, options, token counts, raw output and latency in the evaluation report.
- **Result:** *Pending.* Two consecutive local evaluation runs should produce identical reports apart from latency.

---

## Known issues (from the audit, not yet fixed)

- The system prompt contains the expected answer of benchmark case `test_003`.
- Citation validation passes any answer once the fallback source list is appended.
- Citation rendering does not handle `[1, 2]` and splits sentences when a reference is mid-sentence.
- Phrases like "the documents do not specify…" are not recognised as declining.
- Factual correctness is not measured; the golden sets are very small (4 generation cases, 2 annotated retrieval cases).
- Overlapping chunks from the same page can take two of the three context slots.

## Next steps

1. Confirm determinism locally (decision 9) and keep that run as the baseline.
2. Prompt: remove benchmark-specific content and reduce the rules; compare against the baseline.
3. Citations: render references at paragraph end, support `[1, 2]`, and report model-cited and fallback citations separately.
4. Evaluation: more cases, fact-level checks, several runs per case with pass rates.
5. Separate PR: README, architecture and setup documentation.
