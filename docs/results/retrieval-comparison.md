# Retrieval comparison (2026-12-16)

Same golden set (33 cases), generation model (`qwen3.5:4b`, temperature 0, seed 42), judge (`gemma4:12b`) and prompt for every run; only retrieval changes. Citation figures are re-scored with the current rules, so the baseline matches decision 18.

## Retrieval alone (30 cases with expected pages)

Hit Rate / Recall / MRR, from `evaluate_retrieval.py`.

| Retrieval | K = 1 hit | K = 3 | K = 5 | Misses at K = 3 |
|---|---|---|---|---|
| Vector, no prefixes (old index) | 73% | 90% / 80% / 0.81 | 93% / 83% / 0.82 | q10, q19, q24 |
| Vector, task prefixes | 63% | 93% / 80% / 0.77 | 93% / 84% / 0.77 | q19, q24 |
| Keyword (BM25) | 73% | 90% / 81% / 0.79 | 97% / 90% / 0.81 | q06, q08, q10 |
| Hybrid (prefixes + BM25, RRF) | 80% | 97% / 86% / 0.86 | 100% / 92% / 0.87 | q10 |

## End to end (judged generation runs)

| Metric | Vector, K = 3 (baseline) | Hybrid, K = 3 | **Hybrid, K = 5** |
|---|---|---|---|
| Expected page retrieved | 27/30 | 29/30 | **30/30** |
| Fact score | 69% | 81% | **84%** |
| Fact score, multi-page questions | 56% | 45% | **70%** |
| Faithfulness | 97% | 97% | 96% |
| Forbidden claims asserted | 0 | 0 | 0 |
| Answers citing any chunk | 28/28 | 27/29 | 30/30 |
| Answers with every paragraph cited | 18/28 | 15/29 | 14/30 |
| Paragraph citation coverage | 82% | 70% | 73% |
| Abstention matched | 31/33 | 32/33 | 31/33 |
| Hit the 768-token output cap | 0 | 0 | 0 |
| Mean prompt tokens | 1,750 | 1,850 | 2,660 |
| Mean generation time | 7.2 s | 7.8 s | 10.1 s |

## Reading

- **Hybrid search with five chunks is the new default.** It finds an expected page for every question, raises the fact score from 69% to 84% and multi-page answers from 56% to 70%, with faithfulness unchanged.
- The three questions that failed on retrieval (q10, q19, q24) now score 1.0. q32 (false premise) also scores 1.0: with the right pages the model points out that Kermit is supported.
- Hybrid with three chunks helps single-page questions but scores lower on multi-page ones (45%): the extra keyword hits push out the second page. Five chunks leave room for both.
- **Costs:** about 900 more prompt tokens and 40% longer generation (10.1 s vs 7.2 s) on an M1 Pro.
- **Regressions to watch:** q13, q14 and q33 lost facts at K = 5 (more context, less focus); fewer answers cite every paragraph, mostly because uncited lead-in lines such as "Based on the provided documents, here are…" count as paragraphs. Both are prompt work, not retrieval.
- q29 (unanswerable) at K = 5: the model declines but then lists related facts with citations, so the run counts it as an answer.
- With 30 answerable questions, differences of a few points are within judge noise; the retrieval misses and multi-page gains are the robust part.
