import os

import httpx
import pytest

from llm_eval.client import OllamaClient


@pytest.fixture
def model() -> str:
    return os.getenv("OLLAMA_MODEL", "llama3.2:3b")


@pytest.fixture
async def ollama(model):
    async with OllamaClient(
        os.getenv("OLLAMA_URL", "http://localhost:11434")
    ) as client:
        try:
            available = await client.models()
        except httpx.ConnectError:
            pytest.fail("Ollama is not running. Start it with: ollama serve")
        if model not in available:
            pytest.fail(f"Model not found. Run: ollama pull {model}")
        yield client
