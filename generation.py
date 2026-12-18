"""Answer generation through the Ollama chat API.

Sampling options are sent explicitly on every request so that results do not
depend on Ollama server defaults (temperature 0.8, no fixed seed, and a context
window that varies by server version). With temperature 0 and a fixed seed,
repeated runs on the same machine and model produce the same answer, so a change
in evaluation results can be attributed to a code or prompt change rather than
to sampling noise.
"""

from dataclasses import dataclass
from functools import partial

from citation_validation import render_evidence_references
from generation_context import build_messages
from ollama_api import OLLAMA_CHAT_URL, model_capabilities, post_with_retry, strip_thinking, think_value
from structured_answer import (
    STRUCTURED_SYSTEM_PROMPT,
    STRUCTURED_USER_INSTRUCTION,
    AnswerFormatError,
    answer_schema,
    parse_structured,
    to_reference_text,
)


# Chosen by the judged comparison in PROJECT_PROGRESS.md (decision 19); qwen2.5:3b is the baseline.
GENERATION_MODEL = "qwen3.5:4b"
GENERATION_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    # A 5-chunk prompt is about 2.7k tokens; 8192 leaves room for the answer and a larger TOP_K.
    "num_ctx": 8192,
    # Answers are a few paragraphs; the cap stops a looping model from filling the window.
    # JSON answers are about 15% longer than text, hence 1024 rather than 768.
    "num_predict": 1024,
}

# "text": references written inline by the model. "json": structured output (structured_answer.py).
ANSWER_FORMATS = ("text", "json")
DEFAULT_ANSWER_FORMAT = "text"


@dataclass(frozen=True)
class Generation:
    """A rendered answer plus what is needed to reproduce and diagnose it."""

    answer: str
    raw_answer: str  # the answer as text with [n] references, which citation checks read
    model: str
    options: dict
    answer_format: str = "text"
    raw_output: str | None = None  # exactly what the model returned (JSON in "json" format)
    format_error: str | None = None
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


DEFAULT_THINK = "off"  # the setting every benchmark run used (evaluate_generation.py --think off)


def serving_generate(model=GENERATION_MODEL, think=DEFAULT_THINK, post=None):
    """generate_answer bound to the model and thinking setting the benchmarks measured.

    Ollama turns thinking on by default for models that support it. A thinking model can then
    spend the whole num_predict budget reasoning and return no answer, so the CLI and the MCP
    server must not rely on that default. `think` is only sent to models that report the
    capability (see ollama_api.think_value); the capability lookup happens once, here.
    """
    value = think_value(think, model_capabilities(model, post=post))
    return partial(generate_answer, model=model, think=value)


def generate_answer(question, results, post=None, model=GENERATION_MODEL, think=None,
                    answer_format=DEFAULT_ANSWER_FORMAT):
    """Generate an answer grounded in `results` and render its citations.

    `think` is sent as Ollama's think field when not None (see ollama_api.think_value).
    `answer_format` is "text" or "json" (see ANSWER_FORMATS).
    `post` defaults to requests.post and can be replaced in tests.
    """
    if answer_format not in ANSWER_FORMATS:
        raise ValueError(f"answer_format must be one of {ANSWER_FORMATS}, not {answer_format!r}")
    if post is None:
        import requests

        post = requests.post

    structured = answer_format == "json"
    if structured:
        messages = build_messages(question, results, STRUCTURED_SYSTEM_PROMPT, STRUCTURED_USER_INSTRUCTION)
    else:
        messages = build_messages(question, results)
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": GENERATION_OPTIONS,
    }
    if structured:
        body["format"] = answer_schema(len(results))
    if think is not None:
        body["think"] = think
    response = post_with_retry(post, OLLAMA_CHAT_URL, json=body)
    response.raise_for_status()
    payload = response.json()

    raw_output = strip_thinking(payload["message"]["content"])
    raw_answer, format_error = raw_output, None
    if structured:
        try:
            raw_answer = to_reference_text(parse_structured(raw_output, len(results)))
        except AnswerFormatError as error:
            # Kept visible: the run records the error instead of passing it off as an answer.
            format_error = str(error)

    total_duration = payload.get("total_duration")
    return Generation(
        answer=render_evidence_references(raw_answer, results),
        raw_answer=raw_answer,
        model=payload.get("model", model),
        options=dict(GENERATION_OPTIONS),
        answer_format=answer_format,
        raw_output=raw_output,
        format_error=format_error,
        prompt_tokens=payload.get("prompt_eval_count"),
        completion_tokens=payload.get("eval_count"),
        duration_ms=total_duration / 1_000_000 if total_duration is not None else None,
        done_reason=payload.get("done_reason"),
    )
