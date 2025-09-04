import os
import pytest
import asyncio
from typing import Generator
from dotenv import load_dotenv

from src.utils.test_data import TestDataGenerator
from src.utils.validators import LLMResponseValidator

load_dotenv()


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def test_data_generator() -> TestDataGenerator:
    return TestDataGenerator(seed=42)


@pytest.fixture(scope="session")
def response_validator() -> LLMResponseValidator:
    return LLMResponseValidator()


@pytest.fixture
def ollama_url() -> str:
    return os.getenv('OLLAMA_URL', 'http://localhost:11434')


@pytest.fixture
def default_model() -> str:
    return os.getenv('DEFAULT_MODEL', 'gpt-oss:20b')


@pytest.fixture
def test_prompts(test_data_generator: TestDataGenerator) -> dict:
    return test_data_generator.generate_prompts()


@pytest.fixture
def mock_ollama_response(test_data_generator: TestDataGenerator) -> dict:
    return test_data_generator.generate_mock_response()


@pytest.fixture
def performance_thresholds(test_data_generator: TestDataGenerator) -> dict:
    return test_data_generator.generate_performance_thresholds()


@pytest.fixture
def quality_metrics(test_data_generator: TestDataGenerator) -> dict:
    return test_data_generator.generate_quality_metrics()


@pytest.fixture(autouse=True)
def setup_test_environment():
    os.environ.setdefault('PYTEST_CURRENT_TEST', 'true')
    yield


@pytest.fixture
def sample_conversation(test_data_generator: TestDataGenerator) -> list:
    return test_data_generator.generate_conversation()


@pytest.fixture
def model_options(test_data_generator: TestDataGenerator) -> dict:
    return test_data_generator.generate_model_options()


@pytest.fixture
def mock_ollama_client(ollama_url):
    from unittest.mock import patch, Mock
    from src.core.client import OllamaTestClient
    
    client = OllamaTestClient(ollama_url)
    
    mock_httpx_client = Mock()
    client._client = mock_httpx_client
    
    mock_post_response = Mock()
    mock_post_response.status_code = 200
    mock_post_response.raise_for_status = Mock()
    mock_httpx_client.post.return_value = mock_post_response
    
    mock_get_response = Mock()
    mock_get_response.status_code = 200
    mock_get_response.raise_for_status = Mock()
    mock_httpx_client.get.return_value = mock_get_response
    
    mock_httpx_client.get.return_value.status_code = 200
    
    async def async_post(*args, **kwargs):
        return mock_post_response
    
    async def async_get(*args, **kwargs):
        return mock_get_response
    
    mock_httpx_client.post = async_post
    mock_httpx_client.get = async_get
    
    return {
        'client': client,
        'mock_post': mock_httpx_client.post,
        'mock_get': mock_httpx_client.get,
        'mock_post_response': mock_post_response,
        'mock_get_response': mock_get_response
    }


@pytest.fixture
def mock_generate_response(default_model):
    return {
        "model": default_model,
        "response": "Test response from mock.",
        "done": True,
        "eval_count": 20,
        "prompt_eval_count": 10,
        "total_duration": 1000000000,
        "load_duration": 500000000,
        "prompt_eval_duration": 200000000,
        "eval_duration": 300000000
    }


@pytest.fixture
def mock_chat_response(default_model):
    return {
        "model": default_model,
        "message": {
            "role": "assistant",
            "content": "Test chat response from mock."
        },
        "done": True,
        "total_duration": 1000000000,
        "load_duration": 500000000,
        "prompt_eval_count": 10,
        "prompt_eval_duration": 200000000,
        "eval_count": 20,
        "eval_duration": 300000000
    }


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: tests that take more than 5 seconds")
    config.addinivalue_line("markers", "unit: unit tests")
    config.addinivalue_line("markers", "performance: performance tests")
    config.addinivalue_line("markers", "quality: quality tests")
    config.addinivalue_line("markers", "smoke: smoke tests")
    config.addinivalue_line("markers", "regression: regression tests")