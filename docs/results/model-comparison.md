# Generation model comparison

**Date:** 2026-12-16 · **Decision:** `qwen3.5:4b` replaces `qwen2.5:3b` as the generation model.

`qwen3.5:4b` cites its sources in every answer (28/28 vs 14/28), stays closer to the retrieved text (faithfulness 97% vs 91%) and never runs away to the output limit. Its fact score is only slightly higher (69% vs 64%), a gap too small to read much into on 30 answerable questions.

## Setup

- 33-case golden set (`generation_golden_set.json`): 30 answerable (2 of them where the book contradicts itself) and 3 unanswerable. Citation rows count the answers a model gave; both models declined 2 answerable questions, leaving 28 answers.
- Same retrieval for both models: top-3 FAISS search, so the retrieved chunks are identical.
- Generation: temperature 0, seed 42, `num_ctx` 8192, `num_predict` 768, thinking off.
- Judge: `gemma4:12b`, temperature 0, thinking off, JSON-schema output.
- Hardware: Apple M1 Pro, 32 GB unified memory, Ollama 0.40.
- Citation figures use the rule from decision 18 in PROJECT_PROGRESS.md (a line holding only references cites the paragraphs above it).

## Results

| Metric | qwen2.5:3b | qwen3.5:4b |
| --- | --- | --- |
| Fact score (judge, mean per case) | 64% | 69% |
| Faithfulness to retrieved text (judge) | 91% | 97% |
| Answers that cite any chunk | 14 / 28 | 28 / 28 |
| Answers with every paragraph cited | 8 / 28 | 18 / 28 |
| Paragraphs cited (mean per answer) | 39% | 85% |
| Forbidden claims asserted | 1 | 0 |
| Abstention behaviour matched | 31 / 33 | 31 / 33 |
| Answers cut at the 768-token limit | 3 | 0 |
| Mean generation time | 5.5 s | 7.2 s |
| Expected page retrieved | 27 / 30 | 27 / 30 |

One judge call failed for `qwen3.5:4b` (q09, reply cut at the token limit), so its fact score covers 29 answerable cases instead of 30.

## Fact score by category

| Category | Cases | qwen2.5:3b | qwen3.5:4b |
| --- | --- | --- | --- |
| Addressing | 3 | 67% | 96% |
| Terminology | 1 | 100% | 100% |
| Configuration | 6 | 81% | 89% |
| Process | 2 | 100% | 88% |
| Access control | 2 | 56% | 69% |
| Operations | 4 | 48% | 57% |
| Routing | 5 | 58% | 46% |
| Multi-page | 3 | 56% | 56% |
| Conflicting sources | 2 | 33% | 50% |
| False premise | 1 | 0% | 0% |
| Overview | 1 | 100% | 100% |

## What both models get wrong

- **Retrieval misses decide three cases.** For q10, q19 and q24 the page with the answer (68, 56, 57) is not in the top 3. Both models fail them; `qwen3.5:4b` correctly says the documents do not cover the question, which the evaluation still counts as a miss because the book does answer it.
- **Answers spread over several pages score 56%** for both models: three chunks rarely contain all the parts.
- **Conflicting sources are never reported.** On password length (8 vs 15 characters), both models give one value; neither says the book disagrees with itself.
- **The false premise is never rejected.** Asked why Version 12 "dropped" Kermit, neither model says that Kermit is supported.
- `qwen2.5:3b` also asserted that node numbers are unique across the whole network (they are unique only within a net), and three of its answers ran to the token limit, one by copying raw context into the answer.

## Judge spot-check

About 25 verdicts were checked by hand against the answers and the book, covering the contradicted claim (q01), conflicts (q27, q28), the false premise (q32), copied context (q22), and cases where the two models differ most. Two verdicts were questionable: the judge marked a statement about what the documents contain as an unsupported claim (q25), and labelled a missed premise correction "contradicted" instead of "absent" (q32; both score 0). The judge is treated as reliable for comparing runs, not as ground truth.
