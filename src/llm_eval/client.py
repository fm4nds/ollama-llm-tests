"""Async client for the Ollama API."""

import json
from typing import Any, Self

import httpx
from pydantic import BaseModel

NANOSECONDS = 1_000_000_000


class OllamaError(Exception):
    """Ollama answered, but reported an error."""


class Completion(BaseModel):
    model: str
    text: str
    done_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_seconds: float = 0
    eval_seconds: float = 0

    @property
    def tokens_per_second(self) -> float:
        """Generation speed, from the time Ollama itself measured."""
        return self.completion_tokens / self.eval_seconds if self.eval_seconds else 0

    @classmethod
    def from_api(cls, data: dict[str, Any], text: str) -> Self:
        return cls(
            model=data["model"],
            text=text,
            done_reason=data.get("done_reason"),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            total_seconds=data.get("total_duration", 0) / NANOSECONDS,
            eval_seconds=data.get("eval_duration", 0) / NANOSECONDS,
        )


class OllamaClient:
    def __init__(
        self, base_url: str = "http://localhost:11434", timeout: float = 120
    ) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._http.aclose()

    async def models(self) -> list[str]:
        response = await self._http.get("/api/tags")
        response.raise_for_status()
        return [model["name"] for model in response.json()["models"]]

    async def generate(self, model: str, prompt: str, **options: Any) -> Completion:
        response = await self._http.post(
            "/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": options,
            },
        )
        response.raise_for_status()
        data = response.json()
        return Completion.from_api(data, data["response"])

    async def stream(self, model: str, prompt: str, **options: Any) -> Completion:
        """Generate with streaming and return the joined answer."""
        chunks: list[str] = []
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": options,
        }
        async with self._http.stream("POST", "/api/generate", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                # Mid-stream failures arrive with HTTP 200 and an "error" key.
                if "error" in data:
                    raise OllamaError(data["error"])
                chunks.append(data.get("response", ""))
                if data.get("done"):
                    return Completion.from_api(data, "".join(chunks))
        raise OllamaError("The stream ended before the model finished")
