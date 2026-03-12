"""Core extraction logic: prompt LLM, parse JSON, validate against a Pydantic model,
and retry with repair instructions on failure."""

from __future__ import annotations

import json
import logging
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .providers import BaseLLMProvider

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class ExtractionError(RuntimeError):
    """Raised when the LLM output cannot be parsed or validated after retries."""


def _build_extract_prompt(text: str, model: type[T]) -> str:
    schema = model.model_json_schema()
    return (
        "You are a careful information-extraction system.\n"
        "Return ONLY valid JSON that conforms exactly to this JSON Schema:\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        "Do not include markdown code fences, explanations, or extra keys.\n"
        f'Input text:\n"""\n{text}\n"""'
    )


def _build_repair_prompt(
    text: str,
    model: type[T],
    bad_json: str,
    error: str,
) -> str:
    schema = model.model_json_schema()
    return (
        "Your previous output failed to parse or validate.\n"
        "Fix the JSON so it conforms exactly to this schema:\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        f"Previous invalid output:\n{bad_json}\n\n"
        f"Validation error:\n{error}\n\n"
        f'Source text:\n"""\n{text}\n"""\n'
        "Return ONLY valid JSON. No markdown, no explanation."
    )


def _extract_json_from_text(raw: str) -> str:
    """Best-effort extraction of a JSON object from LLM output."""
    raw = raw.strip()
    # Strip common markdown fences if the model ignored instructions
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
    raw = raw.strip()

    # Find the first balanced brace region
    start = raw.find("{")
    if start == -1:
        raise ExtractionError(f"No JSON object found in output: {raw[:200]!r}")

    depth = 0
    in_string = False
    escape = False
    end = -1
    for i in range(start, len(raw)):
        ch = raw[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break

    if end == -1:
        raise ExtractionError(f"Unbalanced JSON in output: {raw[:200]!r}")
    return raw[start : end + 1]


def extract_sync(
    text: str,
    model: type[T],
    provider: BaseLLMProvider,
    *,
    max_retries: int = 3,
) -> T:
    """Synchronously extract a validated Pydantic model instance from text.

    Args:
        text: Raw input text to extract from.
        model: Pydantic BaseModel subclass defining the target schema.
        provider: LLM provider implementing ``complete(prompt) -> str``.
        max_retries: Number of repair attempts after a parse/validation failure.

    Returns:
        A validated instance of ``model``.

    Raises:
        ExtractionError: If parsing or validation fails after all retries.
    """
    last_error: str | None = None
    prompt = _build_extract_prompt(text, model)

    for attempt in range(max_retries + 1):
        try:
            raw = provider.complete(prompt)
            json_str = _extract_json_from_text(raw)
            data = json.loads(json_str)
            return model.model_validate(data)
        except (json.JSONDecodeError, ValidationError, ExtractionError) as exc:
            last_error = str(exc)
            logger.warning(
                "Extract attempt %d/%d failed: %s", attempt + 1, max_retries + 1, last_error
            )
            if attempt >= max_retries:
                break
            prompt = _build_repair_prompt(text, model, raw if "raw" in dir() else "", last_error)

    raise ExtractionError(
        f"Failed to extract valid {model.__name__} after {max_retries + 1} attempts. "
        f"Last error: {last_error}"
    )


async def extract(
    text: str,
    model: type[T],
    provider: BaseLLMProvider,
    *,
    max_retries: int = 3,
) -> T:
    """Async wrapper around :func:`extract_sync`.

    Providers that implement an async ``acomplete`` method will be used;
    otherwise the sync ``complete`` is run in the default executor.
    """
    if hasattr(provider, "acomplete"):
        return await _extract_async(text, model, provider, max_retries=max_retries)  # type: ignore[attr-defined]
    import asyncio

    return await asyncio.to_thread(extract_sync, text, model, provider, max_retries=max_retries)


async def _extract_async(
    text: str,
    model: type[T],
    provider: BaseLLMProvider,
    *,
    max_retries: int,
) -> T:
    last_error: str | None = None
    prompt = _build_extract_prompt(text, model)

    for attempt in range(max_retries + 1):
        try:
            raw = await provider.acomplete(prompt)  # type: ignore[attr-defined]
            json_str = _extract_json_from_text(raw)
            data = json.loads(json_str)
            return model.model_validate(data)
        except (json.JSONDecodeError, ValidationError, ExtractionError) as exc:
            last_error = str(exc)
            if attempt >= max_retries:
                break
            prompt = _build_repair_prompt(text, model, "", last_error)

    raise ExtractionError(
        f"Failed to extract valid {model.__name__} after {max_retries + 1} attempts. "
        f"Last error: {last_error}"
    )
