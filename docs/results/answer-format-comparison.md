# Answer format comparison (2026-12-17)

Hybrid retrieval with five chunks, `qwen3.5:4b` (temperature 0, seed 42), judge `gemma4:12b`, prompt without the benchmark leak. Only the answer format changes.

| Metric | Text | JSON | JSON, revised prompt |
|---|---|---|---|
| Answers with every paragraph cited | 16/30 | 29/29 | 29/29 |
| Faithfulness | 93% | 98% | 98% |
| Abstention matched | 31/33 | 32/33 | 32/33 |
| Fact score | 83% | 73% | 76% |
| Multi-page fact score | 59% | 66% | 63% |
| Invalid structured output | – | 0 | 0 |
| Median generation time | 14 s* | 9.6 s | 10.2 s |

\* The text run shared the machine with other work; three judge calls timed out, which led to the retry in `ollama_api.post_with_retry`.

## Reading

- The schema guarantees what the prompt only asked for: a chunk number on every paragraph, no uncited lead-in lines, and a clean refusal on the unanswerable q29.
- It costs completeness: JSON answers are terser, and the false-premise question q32 is declined instead of corrected. Asking for longer paragraphs recovered 3 of the 10 points.
- Neither format reports the conflicting figures in q27 and q28; an empty `conflicts` field shows the model does not notice them.
- Decision: `text` remains the default (stop rule: JSON needed about 80% fact score); `json` is available with `--answer-format json` where every statement must be traceable.
