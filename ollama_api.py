"""Small helpers for the Ollama HTTP API shared by generation and the judge."""

import re


OLLAMA_URL = "http://localhost:11434"
OLLAMA_CHAT_URL = f"{OLLAMA_URL}/api/chat"
REQUEST_TIMEOUT_SECONDS = 180
# One retry covers a model that is still loading or a machine that is briefly busy.
# Calls are deterministic (temperature 0, fixed seed), so a retry cannot change the answer.
REQUEST_RETRIES = 1

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def model_capabilities(model, post=None):
    """Return the capability names Ollama reports for a model, e.g. {"completion", "thinking"}."""
    if post is None:
        import requests

        post = requests.post
    response = post(f"{OLLAMA_URL}/api/show", json={"model": model}, timeout=30)
    response.raise_for_status()
    return set(response.json().get("capabilities") or [])


def think_value(setting, capabilities):
    """Translate a think setting into the value to send, or None to leave the field out.

    "auto" keeps the model's default. "on"/"off" are sent only to models that
    report the thinking capability; other models reject the field.
    """
    if setting == "auto" or "thinking" not in capabilities:
        return None
    if setting not in ("on", "off"):
        raise ValueError(f"think setting must be auto, on or off, not {setting!r}")
    return setting == "on"


def strip_thinking(text):
    """Remove <think>...</think> blocks that some models put in the answer text."""
    return _THINK_BLOCK.sub("", text or "").strip()


def post_with_retry(post, url, json, timeout=REQUEST_TIMEOUT_SECONDS, retries=REQUEST_RETRIES):
    """Call `post`, retrying on a timeout or a dropped connection; other errors are raised."""
    import requests

    for attempt in range(retries + 1):
        try:
            return post(url, json=json, timeout=timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            if attempt == retries:
                raise
