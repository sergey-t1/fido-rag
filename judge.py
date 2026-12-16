"""Local LLM judge for generation evaluation.

Two independent checks per answer:

* Fact check: which expected facts from the golden set the answer states, and
  whether it asserts any statement listed in ``must_not_claim``. This measures
  correctness and completeness against a reference.
* Faithfulness: the answer is split into claims and each claim is checked against
  the retrieved excerpts only. This catches unsupported content even when it
  happens to be true elsewhere in the book.

The judge runs on Ollama with deterministic sampling and a JSON schema passed as
``format``, so its output is always parseable JSON of the expected shape.
A judge is itself a model and can be wrong; its verdicts are evidence for
comparing runs, not ground truth.
"""

import json

from generation_context import build_context
from ollama_api import OLLAMA_CHAT_URL, REQUEST_TIMEOUT_SECONDS, strip_thinking


# Larger than the generation models it grades and from a different model family.
JUDGE_MODEL = "gemma4:12b"
# num_predict bounds a judge reply; a reply cut at the limit is reported as a judge error.
JUDGE_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 2048}

FACT_SCORES = {"present": 1.0, "partial": 0.5, "absent": 0.0, "contradicted": 0.0}
CLAIM_SCORES = {"yes": 1.0, "partial": 0.5, "no": 0.0}

def _numbered_items(count, properties, required):
    """An array of exactly `count` objects whose ids are 1..count."""
    item = {
        "type": "object",
        "properties": {"id": {"type": "integer", "enum": list(range(1, count + 1))}, **properties},
        "required": ["id", *required],
    }
    if not count:
        item["properties"]["id"] = {"type": "integer"}
    return {"type": "array", "items": item, "minItems": count, "maxItems": count}


def fact_schema(fact_count, forbidden_count):
    """JSON schema for one fact-check reply, sized to the case.

    Fixing the array lengths and allowed ids in the schema lets Ollama's
    constrained decoding rule out invented or missing items. "reason" comes
    before the verdict so the model states its evidence first.
    """
    return {
        "type": "object",
        "properties": {
            "facts": _numbered_items(
                fact_count,
                {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": list(FACT_SCORES)}},
                ["reason", "verdict"],
            ),
            "forbidden": _numbered_items(forbidden_count, {"asserted": {"type": "boolean"}}, ["asserted"]),
        },
        "required": ["facts", "forbidden"],
    }


FAITHFULNESS_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "string", "enum": list(CLAIM_SCORES)},
                },
                "required": ["claim", "supported"],
            },
        },
    },
    "required": ["claims"],
}

FACT_SYSTEM_PROMPT = """You grade an answer against numbered reference facts.

For each reference fact, give a reason of one short sentence and then one verdict:
- present: the answer states the fact; wording may differ.
- partial: the answer states only part of the fact, or states it vaguely.
- absent: the answer does not state the fact.
- contradicted: the answer states something incompatible with the fact.

For each numbered forbidden statement, set asserted to true only if the answer
asserts it.

Judge only what the answer says. Do not use outside knowledge."""

FAITHFULNESS_SYSTEM_PROMPT = """You check whether an answer is supported by numbered source excerpts.

Split the answer into its individual factual claims. Ignore citation markers,
statements that the documents do not cover something, and refusals.

For each claim, decide:
- yes: the excerpts state it directly.
- partial: the excerpts support only part of it.
- no: the excerpts do not state it, even if it might be true elsewhere.

Use only the excerpts. Do not use outside knowledge."""


class JudgeError(Exception):
    """The judge returned output that cannot be used."""


def _numbered(items):
    return "\n".join(f"{number}. {item}" for number, item in enumerate(items, start=1)) or "(none)"


def _call(system_prompt, user_prompt, schema, model, post, think=None, usage=None):
    if post is None:
        import requests

        post = requests.post

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": schema,
        "options": JUDGE_OPTIONS,
    }
    if think is not None:
        body["think"] = think
    response = post(OLLAMA_CHAT_URL, json=body, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    payload = response.json()
    if usage is not None:
        usage["calls"] += 1
        usage["completion_tokens"] += payload.get("eval_count") or 0
    if payload.get("done_reason") == "length":
        raise JudgeError(f"judge reply was cut at num_predict={JUDGE_OPTIONS['num_predict']} tokens")
    content = strip_thinking(payload["message"]["content"])
    try:
        return json.loads(content)
    except json.JSONDecodeError as error:
        raise JudgeError(f"judge returned invalid JSON: {error}") from error


def _by_id(items, count, label):
    if count == 0:
        return []  # nothing was asked; ignore anything the model added
    found = {item.get("id"): item for item in items if isinstance(item, dict)}
    if sorted(found) != list(range(1, count + 1)):
        raise JudgeError(f"judge returned {label} ids {sorted(found)}, expected 1..{count}")
    return [found[number] for number in range(1, count + 1)]


def check_facts(question, answer, expected_facts, must_not_claim, model=JUDGE_MODEL, post=None, think=None, usage=None):
    """Grade the answer against expected facts and forbidden statements."""
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Reference facts:\n{_numbered(expected_facts)}\n\n"
        f"Forbidden statements:\n{_numbered(must_not_claim)}"
    )
    verdicts = _call(
        FACT_SYSTEM_PROMPT, user_prompt, fact_schema(len(expected_facts), len(must_not_claim)),
        model, post, think, usage,
    )

    facts = _by_id(verdicts.get("facts", []), len(expected_facts), "fact")
    forbidden = _by_id(verdicts.get("forbidden", []), len(must_not_claim), "forbidden")
    return {
        "facts": [
            {"fact": fact, "verdict": item["verdict"], "reason": item.get("reason", "")}
            for fact, item in zip(expected_facts, facts)
        ],
        "forbidden": [
            {"claim": claim, "asserted": bool(item["asserted"])}
            for claim, item in zip(must_not_claim, forbidden)
        ],
    }


def check_faithfulness(answer, results, model=JUDGE_MODEL, post=None, think=None, usage=None):
    """Split the answer into claims and check each against the retrieved excerpts."""
    user_prompt = (
        f"Source excerpts:\n\n{build_context(results) or '(no excerpts)'}\n\n"
        f"Answer:\n{answer}"
    )
    verdicts = _call(FAITHFULNESS_SYSTEM_PROMPT, user_prompt, FAITHFULNESS_SCHEMA, model, post, think, usage)
    claims = verdicts.get("claims", [])
    if not all(isinstance(item, dict) and item.get("supported") in CLAIM_SCORES for item in claims):
        raise JudgeError("judge returned a claim without a valid verdict")
    return [{"claim": item.get("claim", ""), "supported": item["supported"]} for item in claims]


def _mean(scores):
    return sum(scores) / len(scores) if scores else None


def judge_case(case, answer, results, abstained, model=JUDGE_MODEL, post=None, think=None):
    """Run both checks for one golden-set case; errors are recorded, not raised."""
    verdict = {
        "model": model,
        "facts": [],
        "fact_score": None,
        "forbidden": [],
        "forbidden_violations": 0,
        "claims": [],
        "faithfulness": None,
        "errors": [],
        "usage": {"calls": 0, "completion_tokens": 0},
    }
    expected_facts = case.get("expected_facts", [])
    must_not_claim = case.get("must_not_claim", [])

    if expected_facts or must_not_claim:
        try:
            facts = check_facts(
                case["question"], answer, expected_facts, must_not_claim, model, post, think, verdict["usage"]
            )
            verdict["facts"] = facts["facts"]
            verdict["forbidden"] = facts["forbidden"]
            verdict["fact_score"] = _mean([FACT_SCORES[item["verdict"]] for item in facts["facts"]])
            verdict["forbidden_violations"] = sum(item["asserted"] for item in facts["forbidden"])
        except Exception as error:  # noqa: BLE001 - one bad judge call must not stop the run
            verdict["errors"].append(f"fact check: {type(error).__name__}: {error}")

    if not abstained:
        try:
            claims = check_faithfulness(answer, results, model, post, think, verdict["usage"])
            verdict["claims"] = claims
            verdict["faithfulness"] = _mean([CLAIM_SCORES[item["supported"]] for item in claims])
        except Exception as error:  # noqa: BLE001
            verdict["errors"].append(f"faithfulness: {type(error).__name__}: {error}")

    return verdict
