"""One place for talking to the LLM (Groq).

    client = make_client()
    resp = client.chat.completions.create(model=..., messages=..., max_tokens=150)
    data = parse_json(resp.choices[0].message.content)

The client is a thin wrapper around `groq.Groq`:
  * It is created without an API key too; calls then raise LLMUnavailable, so
    callers use the same fallback they use when the network is down.
  * gpt-oss models spend part of `max_tokens` on hidden reasoning. With a small
    limit nothing is left for the answer (an empty reply), so reasoning effort
    is set to low and headroom is added on top of what the caller asked for.
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

REASONING_HEADROOM = 512     # extra tokens for hidden reasoning


class LLMUnavailable(RuntimeError):
    """No API key is configured."""


def tune(kwargs: dict) -> dict:
    """Request arguments adjusted for models that reason before answering."""
    out = dict(kwargs)
    if "gpt-oss" in str(out.get("model", "")):
        out.setdefault("reasoning_effort", os.getenv("LLM_REASONING_EFFORT", "low"))
        if out.get("max_tokens"):
            out["max_tokens"] += REASONING_HEADROOM
    return out


class LLMClient:
    """Drop-in for `Groq` limited to `client.chat.completions.create(...)`."""

    def __init__(self, **options: Any):
        self._options = options
        self._groq = None
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any):
        if self._groq is None:
            key = os.getenv("GROQ_API_KEY")
            if not key:
                raise LLMUnavailable("GROQ_API_KEY is not set")
            from groq import Groq
            self._groq = Groq(api_key=key, **self._options)
        return self._groq.chat.completions.create(**tune(kwargs))


def make_client(**options: Any) -> LLMClient:
    return LLMClient(**options)


def strip_fences(text: str | None) -> str:
    """Remove a ```json ... ``` wrapper, if there is one."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0]
    return text.strip()


def parse_json(text: str | None) -> Any:
    """Parse a model's JSON reply. Raises ValueError if it isn't JSON."""
    raw = strip_fences(text)
    if not raw:
        raise ValueError("the model returned an empty reply")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Some models add a sentence around the JSON: take the first JSON value.
        starts = [i for i in (raw.find("{"), raw.find("[")) if i >= 0]
        if not starts:
            raise
        return json.JSONDecoder().raw_decode(raw[min(starts):])[0]
