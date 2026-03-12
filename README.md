# structured-output-toolkit

Structured output / function-calling toolkit for LLMs. Extract typed, Pydantic-validated objects from unstructured text, with automatic JSON repair and retry on validation failure.

> Pilot project — offline-first with a built-in mock LLM provider. No API key required to run the tests or CLI.

## Install

```bash
pip install -e .
```

## Quick start (mock provider)

```python
from pydantic import BaseModel, Field
from structured_output_toolkit import extract_sync
from structured_output_toolkit.providers import MockLLMProvider


class Person(BaseModel):
    name: str
    age: int = Field(ge=0, le=150)


provider = MockLLMProvider()
result = extract_sync("Alice is 30 years old.", Person, provider)
print(result)  # Person(name='Alice', age=30)
```

## CLI

```bash
pip install -e .
soctl "Alice is 30 years old." --schema person --mock
# {"name": "Alice", "age": 30}
```

## How it works

1. Builds a JSON-schema prompt from your Pydantic model.
2. Calls the LLM provider.
3. Extracts and parses the JSON object (markdown fences are stripped).
4. Validates against the Pydantic model.
5. On failure, sends a repair prompt with the error and retries, up to `max_retries`.

## Run tests

```bash
pip install pytest
pytest
```

## Roadmap

- Async provider support (`acomplete`)
- Real OpenAI / Anthropic / Ollama provider adapters
- Batch extraction and concurrency controls
- JSON Schema mode (native structured output) where supported
