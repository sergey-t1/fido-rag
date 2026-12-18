# fido-rag — notes for Claude Code

Local RAG over a 1987 FidoNet manual: hybrid search (FAISS + BM25), cited answers from a
local model, an LLM judge, and an MCP server. Read `README.md` for the overview and
`PROJECT_PROGRESS.md` for why things are the way they are.

## Rules

- **Local models only.** Generation, judging and embeddings run in Ollama on the user's
  machine (`qwen3.5:4b`, `gemma4:12b`, `nomic-embed-text`). Do not add cloud LLM APIs or
  dependencies that call them.
- **Decide by measurement.** A change that can affect answer quality needs a before/after
  number from `evaluate_retrieval.py` or `evaluate_generation.py`. Set the stop rule before
  the run, not after.
- **Log every decision** in `PROJECT_PROGRESS.md` (problem → decision → result) in the same
  commit as the change.
- **The benchmark is not training data.** Do not edit `generation_golden_set.json` to make
  answers pass, and do not put golden-set facts or terms into prompts
  (`tests/test_generation_prompt.py` enforces the second).
- **Serve what was measured.** The CLI and the MCP server use `generation.serving_generate()`,
  which carries the settings the benchmarks used (thinking off). Keep them in step.
- **The user runs the heavy jobs.** `evaluate_generation.py` drives the local LLM over 33
  cases for many minutes on a laptop. Prepare the command and ask the user to run it.

## Commands

```bash
python -m unittest discover -s tests       # unit tests, seconds, no Ollama needed
python evaluate_retrieval.py --modes hybrid --k 1 3 5 10   # retrieval benchmark, seconds
python build_index.py                      # rebuild storage/ after chunking or embedding changes
python rag.py                              # terminal Q&A
python mcp_server.py                       # MCP server over stdio
```

Unit tests replace Ollama with fakes; a passing suite says nothing about answer quality.

## Conventions

- Work happens in a branch with a pull request; CI runs the unit tests on Python 3.12.
- Tool logic lives in plain functions with tests; SDK code (MCP) only wires them up.
- Never commit `storage/`, `logs/`, `eval_results/`, `data/*.pdf` or `PROJECT_STORY.txt`.
- Run records keep chunk ids and pages, not book text.

## Hooks

`.claude/settings.json` wires two hooks (start Claude Code from the project's virtualenv so
`python3` has the dependencies):

- `guard.py` (before Edit/Write/Bash): blocks edits to the golden set and generated
  directories, and blocks starting `evaluate_generation.py`.
- `run_tests.py` (after a Python file is edited): runs the unit tests and shows failures.
