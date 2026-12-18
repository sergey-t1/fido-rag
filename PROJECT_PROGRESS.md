# Project Progress

A short, human-readable record of how this project was built and why. Each entry is one engineering decision in the form **problem → decision → result**. The newest decisions are at the bottom.

Related documents:
- [docs/AUDIT.md](docs/AUDIT.md): audit of the generation work before remediation.
- [README.md](README.md): what the project is, results, how to run it.
- `logs/queries.jsonl` (local, gitignored): one trace per interactive question (decision 23).
- [generation_golden_set.json](generation_golden_set.json): the 33 evaluation cases, used for both retrieval and generation.

**How this file is maintained:** every change that is an engineering decision adds or updates an entry here in the same commit. Results are written only after they were measured; until then the entry says *pending*.

---

## Current state

| | |
|---|---|
| Goal | A RAG assistant over FidoNet documentation that answers only from the documents, cites its sources, and declines when the documents do not cover the question |
| Pipeline | PDF → page-aware chunks → `nomic-embed-text` embeddings → hybrid search: FAISS cosine + BM25 keyword, fused by reciprocal rank (top 5) → `qwen3.5:4b` answer with chunk references → citations rendered by the application. Evaluated by a `gemma4:12b` judge. Fully local via Ollama |
| Tests | 160 unit tests, green in GitHub Actions |
| Works | Hybrid search finds an expected page for all 30 answerable questions; `qwen3.5:4b` reaches 83% fact score and 93% faithfulness and cites sources in every answer (JSON mode: every paragraph cited, 98% faithfulness, 76% fact score). Usable from the terminal and from AI agents over MCP; every question traced |
| Main problem | A 4B model does not notice conflicting sources; JSON answers are fully cited but less complete |
| In progress | Nothing open: PRs #3–#6 merged |
| Next step | Optional: a larger generation model for conflict detection, reranking if retrieval misses return |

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
- **Result:** Confirmed. Two consecutive local runs of the 4-case evaluation produced identical reports apart from latency. The earlier swings were sampling noise, and this run is now the baseline for every later change.

### 10. Deterministic baseline reviewed (2026-12-09)
- **Problem:** Before changing the prompt, we need to know exactly how the current system fails.
- **Decision:** Review the baseline run case by case against the retrieved text.
- **Result:**
  - **The model never cites chunk references.** None of the 3 answers contains `[n]`, so every citation shown is the fallback list and the "Passed" citation status means nothing.
  - **It accepts facts from the question.** test_001 says BBSs communicate via modems; the retrieved text does not mention modems.
  - **It completes cut-off text.** A chunk ends with "This process continues until", and the answer adds "all FidoMail is delivered".
  - **It turns a question in the source into a fact.** Page 61 asks "Should there be a host … to handle mail interactions with other networks?"; test_003 states this as the host's responsibility.
  - **The HOST/ZONE confusion did not occur** with deterministic sampling.
  - **Retrieval wastes context:** for test_002 two of the three slots are overlapping chunks of the same page.
  - The unanswerable question was declined correctly.
- **Consequence:** Prompt changes cannot be judged while the report hides whether the model cited anything. Citations are therefore fixed and made measurable before the prompt is changed.

### 11. Architecture review against current practice (2026-12-09)
- **Problem:** Development was slow. Before continuing, check whether earlier choices, not only bugs, were the cause.
- **Constraints:** Fully local (no cloud models), 32 GB RAM.
- **Kept:** Local Ollama stack (no API keys, reproducible demo); exact FAISS search (191 chunks do not need a vector database); page metadata; application-owned citations; separate retrieval and generation evaluation.
- **Found:**
  - **Evaluation is the main reason progress was slow.** 3 answerable cases and regex checks cannot show whether a change helps, so changes were judged from single runs.
  - **The generation model is too weak and outdated.** `qwen2.5:3b` ignores most prompt rules in the baseline; newer local models fit in 32 GB.
  - **Bug: embeddings are built without task prefixes.** `nomic-embed-text` expects `search_document:` on indexed text and `search_query:` on queries; neither is sent.
  - **Retrieval is minimal.** Top-3 dense search with no keyword search, no reranking and no de-duplication, although the corpus relies on exact terms such as `HOST` and `NODELIST.BBS`.
  - **Prompt-only control.** Twelve prose rules for a small model; structured output (a JSON schema of claims with chunk references) would enforce citations.
  - **Chunking.** Pages are split independently, so sentences crossing a page boundary are cut; the OCR text is noisy.
  - **Packaging.** Scripts without configuration, API or container setup.
- **Decision:** Measure before optimising, and choose the model before tuning the prompt. New order: measurable citations → larger golden set with automatic fact checks by a local judge model → model comparison → retrieval fixes → prompt and structured output → packaging in a separate PR.

### 12. Citations measured on what the model wrote (2026-12-09)
- **Problem:** Citation checks parsed the rendered answer, which includes the fallback source list added by the application, so every answer passed. References such as `[1, 2]` were not recognised, and rendering inserted citation blocks mid-sentence.
- **Decision:**
  - Check citations on the raw model output. An answer passes only when every paragraph that is not a refusal cites at least one valid chunk and no reference is out of range.
  - Report whether the model cited anything, cited/total paragraphs, cited pages and whether an expected page was cited; add a run summary.
  - Recognise `[1]`, `[1, 2]`, `[1][2]` and `[1] [2]`.
  - Render citations once at the end of each paragraph. Label the fallback list "not cited by the model".
  - Treat an answer that declines only one part of the question as an answer.
- **Result:** Re-scoring the baseline run: citations passed **0/3** answers (previously reported 3/3), and the model cited a chunk in **0/3**. This is the honest starting point for comparing models.

### 13. A golden set that can show progress (2026-12-09)
- **Problem:** 3 answerable questions cannot show whether a change helps, and one case expected a fact (modems) that the retrieved text did not contain.
- **Decision:** Read the whole corpus and write 33 cases, reviewed by the author. Each case lists atomic expected facts, PDF pages, and `must_not_claim` statements that would be wrong.
  - 26 factual questions across addressing, routing, events, limits, access control and operations, including 3 whose answer spans several pages and one HOST/ZONE terminology check.
  - 2 cases where the book contradicts itself (password length 8 vs 15; network size 2400 vs 2500 nodes); the answer should report the conflict.
  - 1 false-premise question (Kermit "dropped" in Version 12; it was not).
  - 3 questions the book cannot answer, checked against the full text (a question about IFNA's founder was replaced because the book partly answers it).
  - 1 overview question replacing the old modem-presupposing case.
- **Result:** The benchmark now covers the failure modes seen so far. Reading the full corpus also showed that the host's role in inter-net delivery *is* documented (pages 62, 66, 86); in the baseline those pages were simply not retrieved, so test_003 was partly a retrieval miss.

### 14. Automatic fact checking with a local judge (2026-12-09)
- **Problem:** With 33 cases, reading every answer by hand for every change is not practical, and phrase-based checks cannot tell whether an answer is right.
- **Decision:**
  - A second local model acts as a judge and makes two independent checks: which expected facts the answer states and whether it asserts any `must_not_claim` statement (correctness), and whether each claim in the answer is supported by the retrieved excerpts (faithfulness). Faithfulness catches content that is true somewhere in the book but was not in the retrieved text.
  - The judge runs with temperature 0, a fixed seed and a JSON schema as output format, so its output is always valid JSON of the expected shape. A failed judge call is recorded for that case and the run continues.
  - The runner now also reports whether an expected page was retrieved, which separates retrieval misses from generation errors.
  - The runner takes `--model`, `--judge-model`, `--cases` and `--no-judge`, checks that the Ollama models are pulled before starting, and writes a JSON record of each run (answers, pages, scores; no book text) to `eval_results/`.
- **Not done, on purpose:** repeating each case several times. With temperature 0 and a fixed seed, repeats return identical answers (decision 9), so they add time but no information; more questions give a better estimate than repeats.
- **Caveat:** A judge is a model and can be wrong, and it may favour answers from its own model family. Its verdicts on the first run will be spot-checked by hand before the scores are trusted.
- **Result:** *Pending* the first local run.

### 15. Models sized for the hardware (2026-12-16)
- **Problem:** The machine is an Apple M1 Pro with 32 GB of unified memory. A 27B judge would generate about 10 tokens per second there, making a 33-case judged run take hours, and the judge and the generation model would not fit in memory together.
- **Decision:**
  - Generation candidate `qwen3.5:4b` (about 3.4 GB): the current generation of the same size class as the `qwen2.5:3b` baseline, so a comparison isolates the model rather than the hardware budget.
  - Judge `gemma4:12b` (about 8 GB): three times larger than the model it grades and from a different family, which reduces the risk of the judge favouring answers from its own family.
  - Both fit in memory at once, so Ollama does not reload models between calls.
  - Newer models have a thinking mode. Before a run, the evaluation asks Ollama which models support it and sends `think` only to those (other models reject the field). Thinking is off for generation by default, to keep the comparison fair and fast; the judge's default was changed to off as well in decision 16. Any `<think>` text that still appears in an answer is removed.
- **Result:** A single-case run (q03) finished in under a minute with correct judge verdicts. A full run stalled on the second case for over five minutes.

### 16. Bounded output and per-step timing (2026-12-16)
- **Problem:** The full run stalled with no sign of whether generation or the judge was slow. Nothing limited answer length, so a looping model could write until the 8192-token window was full, and the judge would then grade that text.
- **Decision:** Cap generated answers at 768 tokens and judge replies at 1536 (`num_predict`); a judge reply cut at the limit is recorded as a judge error for that case. The runner prints the time, token counts and stop reason of every generation and judge step.
- **Result:** On q01–q02, generation took 5–8 s per case, but the judge took about 110 s per case and reported errors. The likely cause is the judge's thinking mode: thinking tokens count against the 1536-token reply limit, so replies were cut. Judge thinking is now off by default (`--judge-think on` restores it), and the runner prints the judge's token count and error text per case.
- **Confirmed:** With thinking off, the judge took 26–40 s per case (420–600 completion tokens for two calls) instead of about 110 s, and the length errors disappeared. A full 33-case run takes roughly 20–25 minutes per model.

### 17. Judge output shape enforced by the schema (2026-12-16)
- **Problem:** For a case with no forbidden statements, the judge still returned a forbidden item with id 1; the run recorded an error for an item that did not exist.
- **Decision:** Build the fact-check JSON schema per case: each array has exactly as many items as were asked, and ids are limited to 1..n, so constrained decoding cannot invent or skip items. If nothing was asked, any returned items are ignored.
- **Result:** Both full 33-case runs finished; the judge returned an error for only one case (decision 18).

### 18. Metric fixes found by the first full runs (2026-12-16)
- **Problem:** Reading the first full runs showed two measurement errors. When a model put its references on a line of their own after a list (`[1]`), the list above it counted as uncited. And one judge reply (q09) was cut at the 1536-token limit because its reasons were long.
- **Decision:** A line that holds only references now cites the paragraphs written since the previous citation. Judge reasons are asked to be one short sentence, and the judge's reply limit is 2048 tokens.
- **Result:** Re-scoring both runs: answers with every paragraph cited went from 6 to 8 of 28 for `qwen2.5:3b` and from 16 to 18 of 28 for `qwen3.5:4b`.

### 19. Generation model chosen by measurement (2026-12-16)
- **Problem:** Choose the generation model on evidence, with the same retrieval, golden set, judge and settings for every candidate.
- **Decision:** Run the full judged evaluation for `qwen2.5:3b` and `qwen3.5:4b`, spot-check about 25 judge verdicts by hand, and pick the model. Full results: [docs/results/model-comparison.md](docs/results/model-comparison.md).
- **Result:** `qwen3.5:4b` is the new default.
  - It cites a chunk in 28 of 28 answers (3B: 14), cites every paragraph in 18 (3B: 8), and reaches 97% faithfulness to the retrieved text (3B: 91%). It never ran to the output limit (3B: 3 times) and asserted no forbidden claim (3B: 1).
  - Its fact score is only slightly higher (69% vs 64%), too small a gap to read much into on 30 answerable questions.
  - The judge was right on almost all checked verdicts; two were questionable (a statement about what the documents contain counted as unsupported, and one wrong label that did not change the score).
- **What both models miss, and what comes next:** Three answers fail because retrieval did not find the page (q10, q19, q24), and answers spread over several pages score 56%, so retrieval is now the main limit. Neither model reports conflicting sources or rejects a false premise; that is prompt work after retrieval.

### 20. A fast retrieval benchmark and three search modes (2026-12-16)
- **Problem:** Every retrieval idea so far could only be checked through a full judged run (about 20 minutes). The retrieval golden set had 2 annotated cases. The index did not record how it was embedded, so documents and queries could silently be embedded differently.
- **Decision:**
  - `evaluate_retrieval.py` now scores retrieval alone on the 30 answerable golden cases (Hit Rate, Recall, MRR, Precision, unique pages at K = 1, 3, 5, 10) for several search modes in one run, in seconds. Run records go to `eval_results/` without chunk text.
  - `build_index.py` writes `index_meta.json` (embedding model, task prefixes, dimension, chunk count and settings). Queries are embedded with the same prefix setting as the documents, and a mismatched index is refused. An index without the file is read as the old one, without prefixes.
  - `nomic-embed-text` gets the `search_document:` / `search_query:` prefixes it was trained with (decision 11). `--no-prefixes` rebuilds the old index for comparison.
  - Search modes: `vector` (FAISS), `keyword` (BM25, written in about 60 lines, no new dependency) and `hybrid` (top 20 from each fused by reciprocal rank fusion). The default stays `vector` until measured.
- **Result** (30 cases, local run on 2026-12-16; Hit Rate / Recall / MRR):

  | Retrieval | K = 1 hit | K = 3 | K = 5 | Misses at K = 3 |
  |---|---|---|---|---|
  | Vector, no prefixes (old index) | 73% | 90% / 80% / 0.81 | 93% / 83% / 0.82 | q10, q19, q24 |
  | Vector, task prefixes | 63% | 93% / 80% / 0.77 | 93% / 84% / 0.77 | q19, q24 |
  | Keyword (BM25) | 73% | 90% / 81% / 0.79 | 97% / 90% / 0.81 | q06, q08, q10 |
  | **Hybrid** (prefixes + BM25) | **80%** | **97% / 86% / 0.86** | **100% / 92% / 0.87** | q10 |

  - Hybrid search is the best on every metric. Vector and keyword search miss different questions, and fusing them leaves one miss at K = 3 and none at K = 5.
  - Task prefixes did not help vector search on their own: one more hit at K = 3, but the first result is right less often (63% vs 73%). The documented setting is kept because hybrid search was measured with it.
  - Caveat: the golden questions were written from the pages, so they may share more words with them than real users' questions do; this can flatter keyword search.
  - *Pending:* a judged generation run with hybrid search at K = 3 and K = 5 against the `qwen3.5:4b` baseline, before changing the default.

### 21. Hybrid search with five chunks becomes the default (2026-12-16)
- **Problem:** Decision 20 showed hybrid search finds the right pages more often, but better retrieval only matters if the answers get better. And more chunks give more coverage but a longer prompt for a 4B model.
- **Decision:** Judged runs with hybrid search at K = 3 and K = 5, everything else as in the `qwen3.5:4b` baseline (vector, K = 3). Full table: [docs/results/retrieval-comparison.md](docs/results/retrieval-comparison.md).
- **Result:** Hybrid with K = 5 is the new default.

  | | Vector, K = 3 | Hybrid, K = 3 | Hybrid, K = 5 |
  |---|---|---|---|
  | Expected page retrieved | 27/30 | 29/30 | 30/30 |
  | Fact score | 69% | 81% | 84% |
  | Multi-page fact score | 56% | 45% | 70% |
  | Faithfulness | 97% | 97% | 96% |
  | Generation time | 7.2 s | 7.8 s | 10.1 s |

  - The three retrieval failures (q10, q19, q24) now score 1.0, and the false-premise question q32 is answered correctly once the right pages are found.
  - K = 3 hybrid is worse on multi-page questions: keyword hits push out the second page. K = 5 has room for both.
  - Costs: about 900 more prompt tokens and 40% longer generation.
  - Fewer answers cite every paragraph (14/30 vs 18/28), mostly because of uncited lead-in lines; three answers lost facts with the longer context. Both go to the prompt work rather than being hidden by a metric change.

### 22. Structured answers: traceability against completeness (2026-12-17)
- **Problem:** After decision 21 the remaining errors are on the answer side: uncited lead-in lines, conflicting sources never reported (q27, q28), refusals followed by cited facts that count as answers (q29), and facts dropped with the longer context. The text prompt already asks for all of this; a 4B model does not follow it reliably. The prompt also still named the HOST/ZONE mapping, the expected answer of q03 (audit finding).
- **Decision:**
  - Remove the benchmark answer from the prompt; a contract test now fails if any system prompt names a technical term from the golden set.
  - Add a `json` answer format: Ollama's constrained decoding fills a JSON schema with `answerable`, `paragraphs` (each with chunk numbers, at least one, only existing ones) and `conflicts` (at least two chunk numbers). The application renders it as text with `[n]` references, so citation checks, page rendering and the judge stay unchanged. Invalid output is recorded as a format error, never passed off as an answer.
  - `num_predict` raised from 768 to 1024 for the longer JSON; no text answer reached 768 in decision 21.
  - The default stays `text` until a judged run compares the two formats with hybrid K = 5.
- **Result so far** (text format without the leak, hybrid K = 5, vs the decision 21 run with the leak):
  - q03, the case the leak answered, still scores 1.0: the model reads the mapping from the retrieved page.
  - Fact score 82.7% vs 83.8%, multi-page 59% vs 70%; faithfulness on the 27 cases judged in both runs 93% vs 97%.
  - Changing one prompt line changed the answers in 10 of 33 cases in both directions. Greedy decoding is repeatable for a fixed prompt but sensitive to any edit, so with 30 questions a difference of a few points is noise.
  - Three faithfulness checks timed out because the machine was busy (median generation 14 s instead of 10 s, up to 94 s). Calls to Ollama are now retried once on a timeout or dropped connection; they are deterministic, so a retry cannot change a result.
- **Result, `json` format** (same retrieval, same model):

  | | Text | JSON |
  |---|---|---|
  | Answers with every paragraph cited | 16/30 | **29/29** |
  | Faithfulness | 93% | **98%** |
  | Abstention matched | 31/33 | **32/33** |
  | Fact score | **83%** | 73% |
  | Invalid structured output | – | 0 |
  | Median generation time | 14 s (busy machine) | 9.6 s |

  - The schema does what the prompt could not: every paragraph is cited, there are no uncited lead-ins, and q29 is declined cleanly instead of a refusal followed by cited facts.
  - The cost is completeness: answers became terse sentences (q09, q13, q15 dropped from 1.0 to 0.5), and q32 was declined as unanswerable instead of correcting its false premise.
  - The `conflicts` field was never used: the 4B model does not notice that q27 and q28 have conflicting figures, with or without a place to report them.
- **Revision:** the JSON prompt asked for paragraphs of two to four sentences with conditions and examples, and to keep `answerable` true when the chunks contradict the question. Fact score 73% → 76%; citations 29/29, faithfulness 98% unchanged; q32 still declined.
- **Decision:** below the 80% stop rule set before the run, so `text` stays the default and `json` stays an option (`--answer-format json`). The trade-off is documented: JSON guarantees a source on every paragraph and the cleanest refusals; text gives more complete answers. For a reader who must verify every statement, JSON is the better choice; for completeness, text.

### 23. Packaging: README, query traces and an MCP server (2026-12-17)
- **Problem:** The repository had no README. The query journal (`RAG_EXPERIMENT_LOG.md`) was a tracked Markdown file that copied retrieved book text into git, and its 3-case golden set was superseded by the 33-case one. The assistant could only be used from a terminal.
- **Decision:**
  - README with results, architecture, quick start, key decisions and limitations.
  - The journal and its files are retired. `rag.py` now writes one JSON line per question to `logs/queries.jsonl` (gitignored): retrieved chunk ids, pages and scores, tokens, latency, citation status, answer; no document text.
  - `mcp_server.py` exposes `search_documentation` and `answer_question` over MCP (stdio), so agents can use cited search locally. Tool logic is plain functions with unit tests; the MCP SDK only registers them.
  - `storage/` is ignored as a whole, so `index_meta.json` is not committed by accident.
- **Result:** 160 unit tests; the MCP tools return the same answers, citation status and pages as the CLI.

### 24. Serve the configuration that was measured (2026-12-17)
- **Problem:** Checked from MCP Inspector, `answer_question` returned an empty answer reported as a success (`abstained: false`, `citation_status: not_required`). Every benchmark run had passed `--think off`, but `rag.py` and the MCP server left the think field out. Ollama then turns thinking on for `qwen3.5:4b`, the model spent the whole 1024-token budget reasoning and returned no answer text. The served pipeline was not the one the numbers describe. A second, smaller issue: the MCP SDK had moved to 2.x (`FastMCP` → `MCPServer`), and the unpinned dependency broke the import.
- **Decision:**
  - `generation.serving_generate()` binds the model and `DEFAULT_THINK = "off"` (sent only to models that report thinking); the CLI and the MCP server both use it.
  - An empty answer is an error (`EmptyAnswerError`, traced with `done_reason` and token count), never an answer.
  - The MCP server uses SDK 2.x, pinned `mcp>=2,<3`; a test builds it on the installed SDK in CI.
- **Result:** 165 unit tests. Re-checked in MCP Inspector: `search_documentation` returns ranked passages with pages, `answer_question` returns a cited answer. Lesson: an evaluation covers only the configuration it ran; serving code must share it, and a test now pins that.

### 25. Rules and hooks for the coding agent (2026-12-18)
- **Problem:** The project is built with an AI coding agent, but its rules lived only in conversations. An agent can quietly "fix" a failing score by editing the golden set, start a 30-minute LLM evaluation on a laptop, or leave tests broken after an edit.
- **Decision:**
  - `CLAUDE.md`: what the project is, its rules (local models only, measure before deciding, log decisions, the benchmark is not training data, serve what was measured, the user runs heavy jobs), commands and conventions.
  - Hooks in `.claude/settings.json`, as plain Python scripts with unit tests: `guard.py` blocks edits to `generation_golden_set.json`, `storage/`, `logs/`, `eval_results/` and `.env`, and blocks starting `evaluate_generation.py` (reading it or running its tests stays allowed); `run_tests.py` runs the unit tests after every Python edit and shows failures to the agent.
  - The rules that matter most are enforced by code, not only written down.
- **Result:** 173 unit tests. Checked end to end: the golden-set edit and the evaluation run are refused with a reason, and a broken edit returns the failing tests.

---

## Known issues

- The model does not report conflicting sources (q27, q28). With hybrid retrieval it does reject the false premise of q32.
- Uncited lead-in lines ("Based on the provided documents, here are…") lower the every-paragraph citation count.
- Phrases like "the documents do not specify…" are not recognised as declining, and a refusal followed by related cited facts (q29 at K = 5) counts as an answer.
- Overlapping chunks from the same page can take two of the five context slots.
- An index built before 2026-12-16 has no `index_meta.json` and is used without task prefixes; rebuild it with `python build_index.py`.
- Pages are chunked independently, so text crossing a page boundary is cut.

## Next steps

1. Retrieval: de-duplication and reranking only if later runs show retrieval misses again.
