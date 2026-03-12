"""Command-line interface for the structured-output-toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Type

from pydantic import BaseModel

from .core import ExtractionError, extract_sync
from .providers import MockLLMProvider


class Person(BaseModel):
    name: str
    age: int


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soctl",
        description="Extract structured data from text using an LLM provider.",
    )
    parser.add_argument("text", help="Input text to extract from")
    parser.add_argument(
        "--schema",
        choices=["person"],
        default="person",
        help="Target schema (default: person)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use the built-in mock LLM provider (no API key required)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    schema_map: dict[str, Type[BaseModel]] = {"person": Person}
    model = schema_map[args.schema]

    provider: MockLLMProvider
    if args.mock:
        provider = MockLLMProvider()
    else:
        print("Error: only --mock is supported in this release.", file=sys.stderr)
        return 2

    try:
        result = extract_sync(args.text, model, provider)
        print(json.dumps(result.model_dump(), indent=2))
        return 0
    except ExtractionError as exc:
        print(f"Extraction failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
