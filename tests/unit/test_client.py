import json

import httpx
import pytest

from llm_eval.client import OllamaClient, OllamaError

URL = "http://ollama.test"
DONE = {
    "model": "llama3.2",
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 10,
    "eval_count": 20,
    "total_duration": 3_000_000_000,
    "eval_duration": 2_000_000_000,
}


@pytest.fixture
async def client():
    async with OllamaClient(URL) as ollama:
        yield ollama


def ndjson(*items: dict) -> str:
    return "\n".join(json.dumps(item) for item in items)


async def test_generate_sends_the_request_and_reads_metrics(client, respx_mock):
    route = respx_mock.post(f"{URL}/api/generate").respond(
        json={**DONE, "response": "Hi!"}
    )

    answer = await client.generate("llama3.2", "Hello", temperature=0)

    assert json.loads(route.calls.last.request.content) == {
        "model": "llama3.2",
        "prompt": "Hello",
        "stream": False,
        "options": {"temperature": 0},
    }
    assert answer.text == "Hi!"
    assert answer.tokens_per_second == 10


async def test_stream_joins_the_chunks(client, respx_mock):
    respx_mock.post(f"{URL}/api/generate").respond(
        text=ndjson({"response": "Hello, "}, {"response": "Amanda"}, DONE)
    )

    answer = await client.stream("llama3.2", "Hello")

    assert answer.text == "Hello, Amanda"
    assert answer.completion_tokens == 20


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (ndjson({"response": "Hel"}, {"error": "out of memory"}), "out of memory"),
        (ndjson({"response": "Hel"}), "before the model finished"),
    ],
)
async def test_stream_does_not_hide_partial_answers(client, respx_mock, body, message):
    respx_mock.post(f"{URL}/api/generate").respond(text=body)

    with pytest.raises(OllamaError, match=message):
        await client.stream("llama3.2", "Hello")


@pytest.mark.parametrize("method", ["generate", "stream"])
async def test_unknown_model_raises(client, respx_mock, method):
    respx_mock.post(f"{URL}/api/generate").respond(404, json={"error": "not found"})

    with pytest.raises(httpx.HTTPStatusError):
        await getattr(client, method)("missing", "Hello")


async def test_lists_models(client, respx_mock):
    respx_mock.get(f"{URL}/api/tags").respond(json={"models": [{"name": "llama3.2"}]})

    assert await client.models() == ["llama3.2"]
