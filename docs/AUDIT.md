# Audit: `feature/generation-evaluation` (PR #2)

**Date:** 2026-12-09
**Audited commit:** `12bcea1` (head of `feature/generation-evaluation`)
**Scope:** unit tests and CI history, generation pipeline, citation handling, evaluation harness, repository hygiene.
**Method:** full code read; local test run (`python -m unittest discover -s tests -v`, Python 3.13); failure logs of all 59 GitHub Actions runs on the branch; offline probes of citation rendering and validation; local Ollama configuration supplied by the author.
**No code was changed as part of this audit.**

---

## Summary

1. The test suite is red because of **one assertion that matches prompt text across a line break**. It is not a logic failure.
2. 44 of 59 CI runs failed. The failures come from four recurring causes: brittle prompt-text tests, missing dependency installation in CI, inline citation rendering, and hand-built fixtures that drift from the result schema. The commit workflow amplified all four: 52 of 52 commits touch exactly one file, so CI repeatedly tested half-applied changes.
3. Generation results are **non-deterministic**. No sampling options are sent to Ollama, so the model samples at the default temperature (0.8) without a fixed seed. Conclusions such as "test_003 fixed" and later "test_003 regressed" were drawn from single runs and are indistinguishable from sampling noise.
4. The evaluation harness **cannot detect bad answers**. After the fallback citation list is appended, any answer, including a fabricated one, gets citation status `passed`. Factual correctness is not measured at all.
5. The system prompt contains the expected answer of benchmark case `test_003` (the HOST/ZONE mapping). This is overfitting to the benchmark.

---

## 1. Tests and CI

### 1.1 Current failure (1 of 43)

`tests/test_generation_prompt.py:22` asserts that the substring `"does not explicitly establish"` occurs in the source text of `rag.py`. In `rag.py:31-32` the phrase is wrapped:

```
   If the question presupposes a mechanism or fact that the retrieved context does not
   explicitly establish, ...
```

With whitespace normalized, the assertion passes. This is the same failure class as § 1.2 (A).

### 1.2 CI history: 44 of 59 runs failed

| | Cause | Approx. failing runs | Evidence |
|---|---|---|---|
| A | Tests assert exact prompt wording against the `rag.py` source text | ~15 | `'exact address formats' not found`, `'associate each label only…' not found`, current failure. Rewording the prompt breaks the test; the test is then "aligned" to the new wording (commits `2a4d1ac`, `2a75f7f`). |
| B | CI installs no dependencies and there is no `requirements.txt` | ~8 | `ModuleNotFoundError: requests`, `faiss`, `generation_context`. Worked around with lazy imports (`ca4cb57`, `52a9168`) and a module split (`d55de05`) instead of installing dependencies. |
| C | Citation rendering replaces `[n]` inline with a multi-line block | ~13 | `'The zone is broad \nSource: …' != 'The zone is broad\nSource: …'`. Six consecutive whitespace-fix commits ended in a string patch for exactly one space (`citation_validation.py:72`). |
| D | Report tests build result dicts by hand, so they drift from the real schema | ~8 | `KeyError: 'invalid_references'`, `'Passed: Yes' not found` after the label became `Status: Passed`. |

### 1.3 Process issue

- All 52 commits on the branch modify a single file; 22 were pushed ≤5 s after the previous one.
- A code change and its test landed in separate commits, so CI ran on intermediate, inconsistent states, and fixes reacted to those states.
- `main` contains an accidental commit and its revert (`4f109f4`, `9af7e69`).

---

## 2. Generation pipeline

### 2.1 Non-deterministic sampling (primary cause of "flip-flopping" results)

`rag.py:63-74` sends no `options`. Local check by the author: Ollama 0.40.16, and `ollama show qwen2.5:3b --parameters` returns nothing, so Ollama defaults apply (temperature 0.8, no fixed seed). `RAG_EXPERIMENT_LOG.md` records test_003 as fixed (line 413) and then regressed (line 436) between single runs with only prompt-wording changes in between.

### 2.2 Context window: ruled out

Estimated prompt size for a 3-chunk query is ~1.9-2.1k tokens (system ~2.1k chars, context ~5.1k chars). Ollama ≥ 0.6.7 defaults to a 4096-token window, so the prompt is not truncated. An explicit `num_ctx` should still be set so that the result does not depend on the server version.

### 2.3 Prompt design

- **Benchmark leakage:** rule 5 (`rag.py:27-29`) contains the expected answer of `test_003` ("HOST defines a NET host and ZONE defines a ZONE host").
- **Contradiction with the benchmark:** rule 6 tells the model to reject facts presupposed by the question (the "modems" case), while `generation_golden_set.json` `test_001` expects the modem fact.
- **Instruction load:** 12 rules for a 3B-parameter model (`qwen2.5:3b`).

### 2.4 Citation rendering (`citation_validation.py`)

Verified with offline probes:

| Model output | Result |
|---|---|
| `"… country [1, 2]."` | `[1, 2]` is not matched (pattern accepts a single number only, line 13) and stays raw; the fallback source list is appended as well |
| `"The zone [1] is a country"` | Sentence is split by an inserted `\nSource: …\nPage: …` block (line 69) |
| Partial answer + abstention phrase | Rendering is skipped entirely (line 45); raw `[2]` remains and validation reports `not_required` |

---

## 3. Evaluation validity

| Issue | Location | Effect |
|---|---|---|
| Fallback citations make validation always pass | `citation_validation.py:49-56`, `:107-115` | `"FidoNet was invented in 1999 by Linus Torvalds."` gets status `passed` |
| Abstention regex misses the phrasing prompt rule 6 asks for | `citation_validation.py:14-20`, `evaluate_generation.py:11-17` | `"The documents do not specify…"` counts as an answer and passes via fallback |
| No factual-correctness metric | `evaluate_generation.py` | `expected_facts` are only printed for manual review |
| Benchmark too small | `generation_golden_set.json`, `golden_set.json` | 4 generation cases; 2 annotated retrieval cases |
| Golden sets disagree | `test_002` | Different question wording in the retrieval and generation sets; the generation wording retrieves page 87, but the label expects page 63 |
| Non-fact in expected facts | `test_003` | "Do not claim additional administrative responsibilities…" is an instruction, not a fact |
| Logic duplicated | 2 abstention regexes, 3 citation parsers (`citation_validation`, `evaluate_generation`, `experiment_log`) | Behaviour diverges between modules |

---

## 4. Repository hygiene

- No `README.md`, no `requirements.txt`.
- `INDEX_DIR = Path("storage")` and `DATA_DIR = Path("data")` are resolved relative to the working directory.
- Runtime experiment entries are appended to a tracked Markdown file (`RAG_EXPERIMENT_LOG.md`).
- `feature/retrieval-diagnostics` is stale: PR #1 was closed, and equivalent work reached `main` in `7c0866b`.
- Retrieval returns heavily overlapping chunks: `p63_c0` and `p63_c1` share ~430 of ~1040 characters, which spends one of three context slots on duplicate text.

---

## 5. Recommended remediation order

1. **Tests and CI.** Test prompt behaviour and structure instead of prose; add `requirements.txt` and install it in CI; one logical change per commit.
2. **Determinism.** Send `temperature: 0`, a fixed `seed` and an explicit `num_ctx`; record `prompt_eval_count` and `eval_count` in reports.
3. **Prompt.** Remove benchmark-specific content and reduce the rule set.
4. **Citations.** Render references at paragraph end, support `[1, 2]`, and report "model-cited" separately from "fallback".
5. **Evaluation.** Expand the golden sets, add a fact-level check (deterministic checks and/or LLM-as-judge), and run N repetitions per case, reporting pass rates.
6. **Packaging.** README, architecture notes, setup, evaluation results.
