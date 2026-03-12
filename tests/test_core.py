"""Tests for structured_output_toolkit using the mock provider (offline)."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, Field

from structured_output_toolkit import ExtractionError, extract_sync
from structured_output_toolkit.providers import MockLLMProvider


class Person(BaseModel):
    name: str
    age: int = Field(ge=0, le=150)


class Product(BaseModel):
    sku: str
    price: float = Field(gt=0)
    tags: list[str] = []


def test_extract_person_success():
    provider = MockLLMProvider()
    text = "Alice is 30 years old and lives in Wonderland."
    result = extract_sync(text, Person, provider)
    assert result.name == "Alice"
    assert result.age == 30


def test_extract_product_success():
    provider = MockLLMProvider()
    text = "Widget AC-100 costs $19.99 and is tagged electronics,sale."
    result = extract_sync(text, Product, provider)
    assert result.sku == "AC-100"
    assert result.price == 19.99


def test_retry_on_validation_error():
    """Force a validation failure once, then a valid response."""

    class FlakyProvider(MockLLMProvider):
        def __init__(self):
            super().__init__()
            self.call_count = 0

        def complete(self, prompt: str) -> str:
            self.call_count += 1
            if self.call_count == 1:
                # Invalid: age as string, missing name
                return json.dumps({"age": "thirty"})
            return json.dumps({"name": "Bob", "age": 25})

    provider = FlakyProvider()
    result = extract_sync("Bob is 25.", Person, provider, max_retries=3)
    assert result.name == "Bob"
    assert result.age == 25
    assert provider.call_count == 2


def test_extraction_error_after_max_retries():
    class AlwaysBadProvider(MockLLMProvider):
        def complete(self, prompt: str) -> str:
            return "not json at all"

    provider = AlwaysBadProvider()
    with pytest.raises(ExtractionError):
        extract_sync("anything", Person, provider, max_retries=2)


def test_mock_provider_records_calls():
    provider = MockLLMProvider()
    extract_sync("Alice is 30.", Person, provider)
    assert len(provider.calls) == 1
    assert "Alice" in provider.calls[0]
