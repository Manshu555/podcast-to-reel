"""Unified LLM client built on LiteLLM (approach.md section 5).

A single function call works against any provider; the model string selects the
backend (`ollama/...`, `bedrock/...`, `gemini/...`, `groq/...`, `cerebras/...`).
Default is local Ollama; pass `quality=True` to promote the highest-leverage steps
to the configured quality model. A fallback chain keeps things working offline.
"""

from __future__ import annotations

import json
from typing import Any

from ltr.config import get_settings


def _resolve_model(model: str | None, quality: bool) -> str:
    s = get_settings()
    if model:
        return model
    if quality and s.llm_quality_model:
        return s.llm_quality_model
    return s.llm_default_model


def complete(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    quality: bool = False,
    temperature: float = 0.3,
    **kwargs: Any,
) -> str:
    """Return the text completion for a chat `messages` list.

    Imports litellm lazily so the module can be imported without the dep present.
    """
    import litellm  # lazy import

    s = get_settings()
    resp = litellm.completion(
        model=_resolve_model(model, quality),
        messages=messages,
        temperature=temperature,
        fallbacks=s.fallback_list or None,
        **kwargs,
    )
    return resp["choices"][0]["message"]["content"]


def complete_json(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    quality: bool = False,
    temperature: float = 0.2,
    max_retries: int = 2,
    **kwargs: Any,
) -> Any:
    """Like `complete`, but request and parse a JSON object response.

    Retries on parse failure with a corrective nudge. Returns the parsed object.
    """
    attempt_messages = list(messages)
    last_err: Exception | None = None
    for _ in range(max_retries + 1):
        text = complete(
            attempt_messages,
            model=model,
            quality=quality,
            temperature=temperature,
            response_format={"type": "json_object"},
            **kwargs,
        )
        try:
            return json.loads(_strip_code_fence(text))
        except json.JSONDecodeError as e:  # pragma: no cover - retry path
            last_err = e
            attempt_messages = attempt_messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "That was not valid JSON. Reply with ONLY valid JSON."},
            ]
    raise ValueError(f"LLM did not return valid JSON after retries: {last_err}")


def _strip_code_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1]
        if t.endswith("```"):
            t = t[: -3]
    return t.strip()


class LLM:
    """Convenience handle bound to a model/quality choice."""

    def __init__(self, *, model: str | None = None, quality: bool = False) -> None:
        self.model = model
        self.quality = quality

    def text(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        return complete(messages, model=self.model, quality=self.quality, **kwargs)

    def json(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        return complete_json(messages, model=self.model, quality=self.quality, **kwargs)
