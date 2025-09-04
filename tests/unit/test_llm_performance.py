import pytest
import asyncio
import time
import allure
from unittest.mock import AsyncMock, patch
from src.core.client import OllamaTestClient, OllamaResponse
from tests.utils.test_helpers import MockResponseHelper, TestDataHelper, AssertionHelper


@pytest.mark.unit
@pytest.mark.performance
class TestLLMPerformance:
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Response Time")
    @allure.severity("critical")
    async def test_response_time_threshold(self, mock_ollama_client, default_model, test_prompts, performance_thresholds, mock_generate_response):
        mocks = mock_ollama_client
        mock_response_data = {
            "response": "Fast test response.",
            "eval_count": 10,
            "done": True
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        start_time = time.time()
        response = await mocks['client'].generate(default_model, test_prompts['simple'])
        response_time = time.time() - start_time
        
        AssertionHelper.assert_response_time_within_threshold(response_time, performance_thresholds['max_response_time'])
        AssertionHelper.assert_response_content(response, "Fast test response.")
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Token Processing")
    @allure.severity("high")
    async def test_tokens_per_second_calculation(self, mock_ollama_client, default_model, test_prompts, performance_thresholds, mock_generate_response):
        mocks = mock_ollama_client
        mock_response_data = {
            "response": "Test response with tokens.",
            "eval_count": 20,
            "prompt_eval_count": 10,
            "done": True
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        start_time = time.time()
        response = await mocks['client'].generate(default_model, test_prompts['simple'])
        response_time = time.time() - start_time
        metrics = mocks['client'].calculate_performance_metrics(response, response_time)
        
        AssertionHelper.assert_tokens_per_second_threshold(metrics.tokens_per_second, performance_thresholds['min_tokens_per_second'])
        AssertionHelper.assert_token_counts(metrics, completion_tokens=20, prompt_tokens=10, total_tokens=30)
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Concurrent Requests")
    @allure.severity("high")
    async def test_concurrent_requests_performance(self, mock_ollama_client, default_model, test_prompts):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "Concurrent response.",
            "done": True,
            "eval_count": 15
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        async def make_request():
            return await mocks['client'].generate(default_model, test_prompts['simple'])
        
        tasks = [make_request() for _ in range(5)]
        start_time = time.time()
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        total_time = time.time() - start_time
        
        successful_responses = [r for r in responses if not isinstance(r, Exception)]
        AssertionHelper.assert_concurrent_requests_success(successful_responses, expected_count=5)
        AssertionHelper.assert_concurrent_response_time(total_time, max_time=5.0)
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Large Prompt Handling")
    @allure.severity("medium")
    async def test_large_prompt_performance(self, mock_ollama_client, default_model, performance_thresholds):
        mocks = mock_ollama_client
        large_prompt = TestDataHelper.generate_large_prompt(100)
        mock_response_data = {
            "model": default_model,
            "response": "Response for large prompt.",
            "done": True,
            "eval_count": 50,
            "prompt_eval_count": 200
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        start_time = time.time()
        response = await mocks['client'].generate(default_model, large_prompt)
        response_time = time.time() - start_time
        metrics = mocks['client'].calculate_performance_metrics(response, response_time)
        
        AssertionHelper.assert_large_prompt_performance(metrics, response_time, performance_thresholds)
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Streaming Performance")
    @allure.severity("medium")
    async def test_streaming_performance(self, mock_ollama_client, default_model, test_prompts):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "Complete response at once.",
            "done": True,
            "eval_count": 30
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        start_time = time.time()
        response_no_stream = await mocks['client'].generate(default_model, test_prompts['context'])
        time_no_stream = time.time() - start_time
        
        with patch.object(mocks['client']._client, 'stream') as mock_stream:
            stream_data = [
                '{"response": "Response "}',
                '{"response": "in "}',
                '{"response": "streaming."}',
                '{"done": true, "eval_count": 30}'
            ]
            MockResponseHelper.setup_mock_stream_response(mock_stream, stream_data)
            
            start_time = time.time()
            response_stream = await mocks['client'].generate(
                default_model,
                test_prompts['context'],
                stream=True
            )
            time_stream = time.time() - start_time
            
            AssertionHelper.assert_streaming_performance(
                response_no_stream, response_stream, 
                time_no_stream, time_stream
            )
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Memory Usage")
    @allure.severity("medium")
    async def test_memory_usage_simulation(self, mock_ollama_client, default_model, test_prompts, performance_thresholds):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "Response that simulates memory usage.",
            "done": True,
            "eval_count": 25
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        responses = []
        for i in range(10):
            response = await mocks['client'].generate(default_model, f"{test_prompts['simple']} {i}")
            responses.append(response)
        
        AssertionHelper.assert_memory_usage_simulation(responses, expected_count=10)
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Benchmark Testing")
    @allure.severity("high")
    async def test_benchmark_multiple_prompts(self, mock_ollama_client, default_model, test_prompts):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "Benchmark response.",
            "done": True,
            "eval_count": 15,
            "prompt_eval_count": 10
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        benchmark_prompts = TestDataHelper.get_benchmark_prompts(test_prompts)
        
        results = []
        for prompt in benchmark_prompts:
            prompt_results = []
            for _ in range(2):
                start_time = time.time()
                response = await mocks['client'].generate(default_model, prompt)
                response_time = time.time() - start_time
                
                metrics = mocks['client'].calculate_performance_metrics(response, response_time)
                prompt_results.append({
                    "response": response,
                    "metrics": metrics
                })
            results.append({
                "prompt": prompt,
                "iterations": prompt_results
            })
        
        AssertionHelper.assert_benchmark_results(results, expected_prompts=2, expected_iterations=2)
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Temperature Impact")
    @allure.severity("medium")
    async def test_temperature_impact_on_performance(self, mock_ollama_client, default_model, test_prompts):
        mocks = mock_ollama_client
        temperatures = TestDataHelper.get_temperature_values()
        results = []
        mock_response_data = {
            "model": default_model,
            "response": "Response with specific temperature.",
            "done": True,
            "eval_count": 18
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        for temp in temperatures:
            start_time = time.time()
            response = await mocks['client'].generate(
                default_model, 
                test_prompts['creative'],
                options={"temperature": temp}
            )
            response_time = time.time() - start_time
            
            results.append({
                "temperature": temp,
                "response_time": response_time,
                "response": response
            })
        
        AssertionHelper.assert_temperature_impact_results(results, expected_count=3)
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Model Loading")
    @allure.severity("medium")
    async def test_model_loading_performance(self, mock_ollama_client, default_model):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "First response after loading.",
            "done": True,
            "load_duration": 2000000000,
            "eval_count": 12
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        start_time = time.time()
        response = await mocks['client'].generate(default_model, "Loading test")
        total_time = time.time() - start_time
        
        AssertionHelper.assert_model_loading_performance(response, total_time)
    
    @pytest.mark.asyncio
    @allure.feature("Performance Testing")
    @allure.story("Error Recovery")
    @allure.severity("high")
    async def test_error_recovery_performance(self, ollama_url, default_model, test_prompts):
        async with OllamaTestClient(ollama_url) as client:
            with patch.object(client._client, 'post') as mock_post:
                MockResponseHelper.setup_error_recovery_mock(mock_post, default_model)
                
                with pytest.raises(Exception, match="Server error"):
                    await client.generate(default_model, test_prompts['simple'])
                
                start_time = time.time()
                response = await client.generate(default_model, test_prompts['simple'])
                recovery_time = time.time() - start_time
                
                AssertionHelper.assert_error_recovery_performance(response, recovery_time)
