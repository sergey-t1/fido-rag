"""Answer generation through the Ollama chat API.

Sampling options are sent explicitly on every request so that results do not
depend on Ollama server defaults (temperature 0.8, no fixed seed, and a context
window that varies by server version). With temperature 0 and a fixed seed,
repeated runs on the same machine and model produce the same answer, so a change
in evaluation results can be attributed to a code or prompt change rather than
to sampling noise.
"""

from dataclasses import dataclass

from citation_validation import render_evidence_references
from generation_context import build_messages
from ollama_api import OLLAMA_CHAT_URL, REQUEST_TIMEOUT_SECONDS, strip_thinking


# Chosen by the judged comparison in PROJECT_PROGRESS.md (decision 19); qwen2.5:3b is the baseline.
GENERATION_MODEL = "qwen3.5:4b"
GENERATION_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    # A 5-chunk prompt is about 2.7k tokens; 8192 leaves room for the answer and a larger TOP_K.
    "num_ctx": 8192,
    # Answers are a few paragraphs; the cap stops a looping model from filling the window.
    "num_predict": 768,
}


@dataclass(frozen=True)
class Generation:
    """A rendered answer plus what is needed to reproduce and diagnose it."""

    answer: str
    raw_answer: str
    model: str
    options: dict
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    duration_ms: float | None = None
    done_reason: str | None = None

    @property
    def context_limit_reached(self):
        """True if the prompt filled the context window, i.e. it may have been truncated.

        Ollama does not count prompt tokens served from its cache, so this can
        miss truncation but never reports it falsely.
        """
        limit = self.options.get("num_ctx")
        return bool(limit and self.prompt_tokens and self.prompt_tokens >= limit)


def generate_answer(question, results, post=None, model=GENERATION_MODEL, think=None):
    """Generate an answer grounded in `results` and render its citations.

    `think` is sent as Ollama's think field when not None (see ollama_api.think_value).
    `post` defaults to requests.post and can be replaced in tests.
    """
    if post is None:
        import requests

        post = requests.post

    body = {
        "model": model,
        "messages": build_messages(question, results),
        "stream": False,
        "options": GENERATION_OPTIONS,
    }
    if think is not None:
        body["think"] = think
    response = post(OLLAMA_CHAT_URL, json=body, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    payload = response.json()

    raw_answer = strip_thinking(payload["message"]["content"])
    total_duration = payload.get("total_duration")
    return Generation(
        answer=render_evidence_references(raw_answer, results),
        raw_answer=raw_answer,
        model=payload.get("model", model),
        options=dict(GENERATION_OPTIONS),
        prompt_tokens=payload.get("prompt_eval_count"),
        completion_tokens=payload.get("eval_count"),
        duration_ms=total_duration / 1_000_000 if total_duration is not None else None,
        done_reason=payload.get("done_reason"),
    )
