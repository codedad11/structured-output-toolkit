"""LLM provider abstractions.

Includes a deterministic ``MockLLMProvider`` so the toolkit can be tested
and demonstrated without any API key or network access.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any


class BaseLLMProvider(ABC):
    """Interface for LLM completions."""

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Return raw text completion for ``prompt``."""


class MockLLMProvider(BaseLLMProvider):
    """Deterministic mock provider for offline testing and demos.

    It recognizes simple intent patterns in the prompt and emits
    schema-conformant JSON. Use this to validate the extraction pipeline
    before wiring a real LLM provider.
    """

    def __init__(self, responses: dict[str, str] | None = None):
        self.responses = responses or {}
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)

        # Custom override responses take priority
        for key, value in self.responses.items():
            if key in prompt:
                return value

        low = prompt.lower()
        # Heuristic: product extraction
        if any(k in low for k in ("sku", "price", "product", "widget", "costs", "tags")):
            return self._mock_product(prompt)

        # Heuristic: person extraction
        if "name" in low and "age" in low:
            return self._mock_person(prompt)

        # Heuristic: general key-value extraction
        return self._mock_generic(prompt)

    def _mock_person(self, prompt: str) -> str:
        # Patterns like "Alice is 30 years old" or "Alice, age 30" or "named Alice"
        name_match = re.search(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\b\s+(?:is|,?\s*(?:age|aged)\s*)", prompt)
        if not name_match:
            name_match = re.search(r"(?:called|named|is)\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)", prompt)
        age_match = re.search(r"(\d{1,3})\s*(?:years? old|yo|years)", prompt)
        name = name_match.group(1) if name_match else "Unknown"
        age = int(age_match.group(1)) if age_match else 0
        return json.dumps({"name": name, "age": age})

    def _mock_product(self, prompt: str) -> str:
        # SKU like AC-100, Widget-42, PROD_9
        sku_match = re.search(r"\b([A-Z]{1,4}[-_]?\d{2,4})\b", prompt)
        # Price like $19.99 (require $ so we don't pick up schema numbers)
        price_match = re.search(r"\$(\d+(?:\.\d{1,2})?)", prompt)
        tags_match = re.search(r"tagged\s+([\w,\s]+)", prompt, re.IGNORECASE)
        sku = sku_match.group(1) if sku_match else "UNKNOWN"
        price = float(price_match.group(1).replace(",", "")) if price_match else 0.0
        tags = [t.strip() for t in tags_match.group(1).split(",")] if tags_match else []
        return json.dumps({"sku": sku, "price": price, "tags": tags})

    def _mock_generic(self, prompt: str) -> str:
        # Crude heuristic: pull capitalized words as entities
        entities = re.findall(r"\b[A-Z][a-z]+\b", prompt)
        return json.dumps({"entities": entities[:5], "summary": "mock extraction"})


class LoggingProvider(BaseLLMProvider):
    """Wrapper that logs every prompt and delegates to another provider."""

    def __init__(self, wrapped: BaseLLMProvider):
        self.wrapped = wrapped
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.wrapped.complete(prompt)
