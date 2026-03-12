"""Structured Output / Function Calling Toolkit.

Extract typed, validated objects from unstructured text using LLMs,
with automatic JSON repair and retry on validation failure.
"""

from .core import extract, extract_sync, ExtractionError
from .providers import BaseLLMProvider, MockLLMProvider

__all__ = [
    "extract",
    "extract_sync",
    "ExtractionError",
    "BaseLLMProvider",
    "MockLLMProvider",
]

__version__ = "0.1.0"
