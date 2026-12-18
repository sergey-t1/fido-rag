# fido-rag

A local, measured RAG assistant that answers questions over technical documentation **only from the source**, cites the page behind every paragraph and says so when the documents do not cover a question.

Everything runs on a laptop (Apple M1 Pro, 32 GB) through [Ollama]: no cloud APIs, no data leaves the machine. The test corpus is a 1987 FidoNet manual (~110 OCR pages), chosen because it is full of exact terms, numbers and conflicting figures, which make retrieval and grounding hard to fake.

The point of the project is less the pipeline than the engineering around it: **every change is decided by a measurement**, and every decision is recorded with its numbers in [`PROJECT_PROGRESS.md`](PROJECT_PROGRESS.md).

## Results

33-question golden set (expected facts, forbidden claims, multi-page answers, conflicting sources, a false premise, unanswerable questions), judged by a local LLM judge. Current default configuration: hybrid retrieval, 5 chunks, `qwen3.5:4b`.

| | Start of project | Now |
|---|---|---|
| Expected source page retrieved | 27 / 30 | **30 / 30** |
| Fact score (judge) | 64% | **83%** |
| Faithfulness to retrieved text | 91% | **93%** (JSON mode: 98%) |
| Answers citing their sources | 14 / 28 | **30 / 30** |
| Forbidden claims asserted | 1 | **0** |
| Abstention behaviour matched | 31 / 33 | **31 / 33** (JSON mode: 32 / 33) |

How each step was measured: [model comparison](docs/results/model-comparison.md) · [retrieval comparison](docs/results/retrieval-comparison.md) · [answer format comparison](docs/results/answer-format-comparison.md).

## How it works

```mermaid
flowchart LR
    PDF[PDF pages] --> C[Page-aware chunks<br/>500 tokens, 100 overlap]
    C --> E[nomic-embed-text<br/>search_document: prefix]
    E --> F[(FAISS index<br/>+ index_meta.json)]
    C --> B[(BM25 index)]
    Q[Question] --> H{Hybrid search<br/>reciprocal rank fusion}
    F --> H
    B --> H
    H --> G[qwen3.5:4b<br/>temperature 0, seed 42]
    G --> V[Citation check<br/>on raw output]
    V --> A[Answer with page citations<br/>or explicit abstention]
    A --> L[(logs/queries.jsonl)]
```

- **Retrieval.** Dense search (FAISS, `nomic-embed-text` with its task prefixes) and BM25 keyword search, fused by reciprocal rank fusion. `index_meta.json` records how the index was embedded, and a mismatched index is refused.
- **Generation.** Deterministic sampling, chunks numbered `[n]` in the prompt; the application turns references into page citations. An optional JSON mode (`--answer-format json`) uses constrained decoding so that every paragraph carries a valid source number.
- **Checks.** Citations are validated on the raw model output, so a fallback list of sources can never pass as a citation. Every question is traced to `logs/queries.jsonl` (retrieved chunks, scores, tokens, latency, citation status; no document text).
- **Evaluation.** A fast retrieval benchmark (hit rate, recall, MRR in seconds) and a judged generation evaluation (`gemma4:12b`, JSON-schema verdicts for facts, forbidden claims and faithfulness), each writing a JSON run record.
- **MCP server.** `mcp_server.py` exposes `search_documentation` and `answer_question` as tools for AI agents.

## Quick start

Requirements: Python 3.12+, [Ollama] running locally.

```bash
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
ollama pull gemma4:12b            # only for the judged evaluation

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp /path/to/your/manual.pdf data/  # the corpus is not in the repository
python build_index.py              # chunk, embed, write storage/
python rag.py                      # ask questions in the terminal
```

Evaluate (the golden set refers to the FidoNet manual):

```bash
python evaluate_retrieval.py                    # retrieval only, seconds
python evaluate_generation.py --output eval_results/run.json   # judged, ~20 min on an M1 Pro
python -m unittest discover -s tests            # 160 unit tests, no Ollama needed
```

### Use it from an AI agent (MCP)

Add the server to an MCP client, for example Claude Desktop's `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "fido-rag": {
      "command": "/absolute/path/to/fido-rag/.venv/bin/python",
      "args": ["/absolute/path/to/fido-rag/mcp_server.py"]
    }
  }
}
```

The agent then gets `search_documentation(query, top_k)` for source passages with page numbers and `answer_question(question)` for a grounded answer with cited pages or an explicit "not in the documents".

## Key decisions

| Decision | Why | Evidence |
|---|---|---|
| Pin temperature 0 and a seed | Two runs of the same question must be comparable | Identical runs apart from latency (decisions 9–10) |
| Check citations on raw model output | A rendered fallback source list made every answer "cited" | Baseline re-scored from 3/3 to 0/3 cited (decisions 10, 12) |
| `qwen3.5:4b` over `qwen2.5:3b` | Citations in every answer, higher faithfulness | 28/28 vs 14/28 cited (decision 19) |
| Hybrid search, 5 chunks | Dense and keyword search miss different questions | Page found 30/30 vs 27/30; facts 69% → 84% (decisions 20–21) |
| Text answers by default, JSON optional | JSON cites every paragraph but answers less completely on a 4B model | 29/29 cited, 98% faithful, but 76% vs 83% facts (decision 22) |
| No prompt text from the benchmark | A prompt that names benchmark answers only scores well on the benchmark | Contract test over all golden-set terms (decision 22) |

## Working on it with Claude Code

The repository is set up for an AI coding agent. `CLAUDE.md` states the project's rules (local models only, decisions by measurement, the benchmark is not to be tuned). Hooks in `.claude/settings.json` enforce the ones that matter most: the agent cannot edit the golden set or generated directories, cannot start the long LLM evaluation on its own, and sees the unit test results after every Python edit.

## Limitations

- A 4B model does not notice conflicting figures in its sources (golden cases q27, q28), even with a dedicated field for them.
- The golden questions were written from the pages, so they may share more words with the text than real users' questions; this can flatter keyword search.
- With 30 answerable questions, differences of a few points are within noise: one changed prompt line changed 10 of 33 answers.
- The judge is a model too. About 25 verdicts were checked by hand; 2 were questionable.

## Repository layout

| Path | Purpose |
|---|---|
| `ingest.py`, `chunker.py`, `build_index.py` | PDF pages → chunks → embeddings → index |
| `retrieval.py`, `keyword_search.py` | Vector, BM25 and hybrid search |
| `generation.py`, `generation_context.py`, `structured_answer.py` | Prompting, text and JSON answers |
| `citation_validation.py` | Citation checks and page rendering |
| `rag.py`, `mcp_server.py`, `query_log.py` | Terminal app, MCP server, query traces |
| `evaluate_retrieval.py`, `evaluate_generation.py`, `judge.py` | Evaluation and LLM judge |
| `generation_golden_set.json` | The 33 evaluation cases |
| `PROJECT_PROGRESS.md` | Decision log: problem → decision → measured result |
| `CLAUDE.md`, `.claude/` | Rules and hooks for Claude Code working in this repository |
| `docs/` | Audit and result tables |

[Ollama]: https://ollama.com
