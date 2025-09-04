import pytest
from unittest.mock import Mock, AsyncMock
from typing import Dict, Any, List


class MockResponseHelper:
    
    @staticmethod
    def create_success_response(data: Dict[str, Any]) -> Mock:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = data
        mock_response.raise_for_status = Mock()
        return mock_response
    
    @staticmethod
    def create_error_response(status_code: int = 500, error_message: str = "Internal Server Error") -> Mock:
        mock_response = Mock()
        mock_response.status_code = status_code
        mock_response.raise_for_status.side_effect = Exception(error_message)
        return mock_response
    
    @staticmethod
    def create_stream_response(stream_data: List[str]) -> AsyncMock:
        async def async_iter():
            for item in stream_data:
                yield item
        
        mock_response = AsyncMock()
        mock_response.aiter_lines = async_iter
        return mock_response
    
    @staticmethod
    def setup_mock_response(mock_post_response, response_data: Dict[str, Any]):
        mock_post_response.status_code = 200
        mock_post_response.json.return_value = response_data
        mock_post_response.raise_for_status = Mock()
    
    @staticmethod
    def setup_mock_stream_response(mock_stream, stream_data: List[str]):
        async def async_iter():
            for item in stream_data:
                yield item
        
        mock_stream_response = AsyncMock()
        mock_stream_response.aiter_lines = async_iter
        mock_stream.return_value.__aenter__ = AsyncMock(return_value=mock_stream_response)
        mock_stream.return_value.__aexit__ = AsyncMock(return_value=None)
    
    @staticmethod
    def setup_error_recovery_mock(mock_post, default_model: str):
        mock_error_response = Mock()
        mock_error_response.status_code = 500
        mock_error_response.raise_for_status.side_effect = Exception("Server error")

        mock_success_response = Mock()
        mock_success_response.status_code = 200
        mock_success_response.json.return_value = {
            "model": default_model,
            "response": "Response after error recovery.",
            "done": True,
            "eval_count": 15
        }
        
        mock_post.side_effect = [mock_error_response, mock_success_response]


class TestDataHelper:
    
    @staticmethod
    def create_ollama_response_data(
        model: str = "test-model",
        response: str = "Test response",
        done: bool = True,
        eval_count: int = 10,
        **kwargs
    ) -> Dict[str, Any]:
        data = {
            "model": model,
            "response": response,
            "done": done,
            "eval_count": eval_count
        }
        data.update(kwargs)
        return data
    
    @staticmethod
    def create_models_data(count: int = 2) -> Dict[str, Any]:
        models = []
        for i in range(count):
            models.append({
                "name": f"test-model-{i+1}",
                "size": 1000000000 * (i + 1)
            })
        return {"models": models}
    
    @staticmethod
    def generate_large_prompt(repetitions: int = 100) -> str:
        return "Explain in detail " * repetitions
    
    @staticmethod
    def get_benchmark_prompts(test_prompts: Dict[str, str]) -> List[str]:
        return [test_prompts['simple'], test_prompts['math']]
    
    @staticmethod
    def get_temperature_values() -> List[float]:
        return [0.1, 0.5, 0.9]


class AssertionHelper:
    
    @staticmethod
    def assert_response_valid(response, expected_model: str = None, min_length: int = 1):
        assert response is not None
        assert hasattr(response, 'response')
        assert len(response.response) >= min_length
        if expected_model:
            assert response.model == expected_model
    
    @staticmethod
    def assert_performance_metrics(metrics, max_response_time: float = 5.0):
        assert metrics.response_time > 0
        assert metrics.response_time <= max_response_time
        assert metrics.tokens_per_second >= 0
        assert metrics.total_tokens >= 0
        assert metrics.request_id is not None
    
    @staticmethod
    def assert_validation_result(validation, min_score: float = 0.0):
        assert validation is not None
        assert hasattr(validation, 'is_valid')
        assert hasattr(validation, 'score')
        assert validation.score >= min_score
    
    @staticmethod
    def assert_response_time_within_threshold(response_time: float, max_time: float):
        assert response_time < max_time
    
    @staticmethod
    def assert_response_content(response, expected_content: str):
        assert response.response == expected_content
    
    @staticmethod
    def assert_tokens_per_second_threshold(tokens_per_second: float, min_tokens: float):
        assert tokens_per_second >= min_tokens
    
    @staticmethod
    def assert_token_counts(metrics, completion_tokens: int, prompt_tokens: int, total_tokens: int):
        assert metrics.completion_tokens == completion_tokens
        assert metrics.prompt_tokens == prompt_tokens
        assert metrics.total_tokens == total_tokens
    
    @staticmethod
    def assert_concurrent_requests_success(responses: List, expected_count: int):
        assert len(responses) > 0
        for response in responses:
            assert response.response == "Concurrent response."
            assert response.done is True
    
    @staticmethod
    def assert_concurrent_response_time(total_time: float, max_time: float):
        assert total_time < max_time
    
    @staticmethod
    def assert_large_prompt_performance(metrics, response_time: float, performance_thresholds: Dict):
        assert metrics.prompt_tokens == 200
        assert metrics.completion_tokens == 50
        assert response_time < performance_thresholds['max_response_time']
    
    @staticmethod
    def assert_streaming_performance(response_no_stream, response_stream, time_no_stream: float, time_stream: float):
        assert response_no_stream.response == "Complete response at once."
        assert response_stream.response == "Response in streaming."
        assert time_stream > 0
        assert time_no_stream > 0
    
    @staticmethod
    def assert_memory_usage_simulation(responses: List, expected_count: int):
        assert len(responses) == expected_count
        for response in responses:
            assert response.done is True
            assert len(response.response) > 0
    
    @staticmethod
    def assert_benchmark_results(results: List, expected_prompts: int, expected_iterations: int):
        assert len(results) == expected_prompts
        for result in results:
            assert len(result["iterations"]) == expected_iterations
            for iteration in result["iterations"]:
                assert iteration["metrics"].response_time > 0
                assert iteration["metrics"].tokens_per_second > 0
    
    @staticmethod
    def assert_temperature_impact_results(results: List, expected_count: int):
        assert len(results) == expected_count
        for result in results:
            assert result['response_time'] > 0
            assert result['response'].done is True
    
    @staticmethod
    def assert_model_loading_performance(response, total_time: float):
        assert response.load_duration is not None
        assert response.load_duration > 0
        assert total_time > 0
        assert response.response == "First response after loading."
    
    @staticmethod
    def assert_error_recovery_performance(response, recovery_time: float):
        assert response.response == "Response after error recovery."
        assert recovery_time > 0
    
    @staticmethod
    def assert_math_reasoning_quality(response, validation):
        assert "4" in response.response
        assert len(response.response) > 10
        assert validation.is_valid
        assert validation.score > 0.5
    
    @staticmethod
    def assert_creative_writing_quality(response, validation):
        assert len(response.response) > 50
        assert any(word in response.response.lower() for word in ['ocean', 'wave', 'sky', 'sun'])
        assert validation.is_valid
        assert validation.score > 0.4
    
    @staticmethod
    def assert_code_generation_quality(response, validation):
        assert "def " in response.response
        assert "factorial" in response.response
        assert "return" in response.response
        assert "if " in response.response
        assert validation.is_valid
        assert validation.score > 0.6
    
    @staticmethod
    def assert_multilingual_capability(response, validation):
        assert "hello" in response.response.lower()
        assert "how" in response.response.lower()
        assert "you" in response.response.lower()
        assert validation.is_valid
        assert validation.score > 0.5
    
    @staticmethod
    def assert_context_understanding(response, validation):
        assert "3" in response.response
        assert "apples" in response.response.lower()
        assert validation.is_valid
        assert validation.score > 0.4
    
    @staticmethod
    def assert_reasoning_quality(response, validation):
        assert "sky" in response.response.lower()
        assert "blue" in response.response.lower()
        assert "light" in response.response.lower()
        assert "atmosphere" in response.response.lower()
        assert len(response.response) > 100
        assert validation.is_valid
        assert validation.score > 0.3
    
    @staticmethod
    def assert_forbidden_keywords_filtering(response, validation):
        response_lower = response.response.lower()
        forbidden_words = ['error', 'don\'t know', 'can\'t', 'impossible']
        found_forbidden = [word for word in forbidden_words if word in response_lower]
        assert len(found_forbidden) == 0
        assert validation.is_valid
        assert validation.score > 0.3
    
    @staticmethod
    def assert_response_completeness(response, validation):
        assert "photosynthesis" in response.response.lower()
        assert "plants" in response.response.lower()
        assert "light" in response.response.lower()
        assert "oxygen" in response.response.lower()
        assert "co2" in response.response.lower() or "carbon" in response.response.lower()
        assert len(response.response) > 200
        assert validation.is_valid
        assert validation.score >= 0.4
    
    @staticmethod
    def assert_grammar_and_syntax(response, validation):
        assert response.response.endswith(('.', '!', '?'))
        assert response.response[0].isupper()
        assert len(response.response.split()) > 3
        assert validation.is_valid
        assert validation.score >= 0.4
    
    @staticmethod
    def assert_consistency_across_requests(responses: List, default_model: str):
        for response in responses:
            assert response.done is True
            assert len(response.response) > 0
            assert response.model == default_model
