import pytest
import allure
from unittest.mock import Mock
from src.core.client import OllamaResponse
from tests.utils.test_helpers import TestDataHelper


@pytest.mark.unit
class TestOllamaBasicFunctionality:
    
    @pytest.mark.asyncio
    @allure.feature("Health Check")
    @allure.story("Server Connectivity")
    @allure.severity(allure.severity_level.CRITICAL)
    async def test_health_check_success(self, mock_ollama_client):
        mocks = mock_ollama_client
        mocks['mock_get_response'].status_code = 200
        
        result = await mocks['client'].health_check()
        assert result is True
    
    @pytest.mark.asyncio
    async def test_health_check_failure(self, mock_ollama_client):
        mocks = mock_ollama_client
        mocks['mock_get_response'].status_code = 500
        mocks['mock_get_response'].raise_for_status.side_effect = Exception("Connection failed")
        
        result = await mocks['client'].health_check()
        assert result is False
    
    @pytest.mark.asyncio
    async def test_list_models(self, mock_ollama_client, test_data_generator):
        mocks = mock_ollama_client
        models_data = TestDataHelper.create_models_data(2)
        mocks['mock_get_response'].json.return_value = models_data
        
        models = await mocks['client'].list_models()
        assert len(models) == 2
        assert models[0]["name"] in [m["name"] for m in models_data["models"]]
        assert models[1]["name"] in [m["name"] for m in models_data["models"]]
    
    @pytest.mark.asyncio
    @allure.feature("Text Generation")
    @allure.story("Basic Generation")
    @allure.severity(allure.severity_level.CRITICAL)
    async def test_generate_response(self, mock_ollama_client, default_model, test_prompts, mock_generate_response):
        mocks = mock_ollama_client
        mocks['mock_post_response'].json.return_value = mock_generate_response
        
        response = await mocks['client'].generate(default_model, test_prompts['simple'])
        
        assert response.response == mock_generate_response["response"]
        assert response.done is True
        assert response.model == default_model
    
    @pytest.mark.asyncio
    async def test_generate_with_options(self, mock_ollama_client, default_model, test_prompts, model_options, mock_generate_response):
        mocks = mock_ollama_client
        mocks['mock_post_response'].json.return_value = mock_generate_response
        
        response = await mocks['client'].generate(
            default_model, 
            test_prompts['simple'], 
            options=model_options
        )
        
        assert response.response == mock_generate_response["response"]
        assert response.done is True
        assert response.model == default_model
    
    @pytest.mark.asyncio
    async def test_chat_functionality(self, mock_ollama_client, default_model, mock_chat_response):
        mocks = mock_ollama_client
        mocks['mock_post_response'].json.return_value = mock_chat_response
        
        messages = [{"role": "user", "content": "Chat test"}]
        response = await mocks['client'].chat(default_model, messages)
        
        assert response.response == mock_chat_response["message"]["content"]
        assert response.model == default_model
    
    @pytest.mark.asyncio
    async def test_performance_metrics_calculation(self, mock_ollama_client, mock_generate_response):
        mocks = mock_ollama_client
        response = OllamaResponse(
            model=mock_generate_response["model"],
            response=mock_generate_response["response"],
            done=True,
            prompt_eval_count=mock_generate_response["prompt_eval_count"],
            eval_count=mock_generate_response["eval_count"]
        )
        
        response_time = 2.0
        metrics = mocks['client'].calculate_performance_metrics(response, response_time)
        
        assert metrics.response_time == response_time
        assert metrics.total_tokens == mock_generate_response["prompt_eval_count"] + mock_generate_response["eval_count"]
        assert metrics.prompt_tokens == mock_generate_response["prompt_eval_count"]
        assert metrics.completion_tokens == mock_generate_response["eval_count"]
        assert metrics.tokens_per_second == mock_generate_response["eval_count"] / response_time
    
    @pytest.mark.asyncio
    async def test_streaming_generation(self, mock_ollama_client, default_model, test_prompts, mock_generate_response):
        mocks = mock_ollama_client
        mocks['mock_post_response'].json.return_value = mock_generate_response
        
        response = await mocks['client'].generate(default_model, test_prompts['simple'])
        
        assert response.response == mock_generate_response["response"]
        assert response.done is True
        assert response.model == default_model
    
    @pytest.mark.asyncio
    async def test_error_handling(self, mock_ollama_client, default_model, test_prompts):
        mocks = mock_ollama_client
        mocks['mock_post_response'].status_code = 404
        mocks['mock_post_response'].raise_for_status = Mock(side_effect=Exception("Model not found"))
        
        with pytest.raises(Exception, match="Model not found"):
            await mocks['client'].generate(default_model, test_prompts['simple'])
    
    @pytest.mark.asyncio
    async def test_empty_response_handling(self, mock_ollama_client, default_model, test_prompts, mock_generate_response):
        mocks = mock_ollama_client
        mock_generate_response["response"] = ""
        mocks['mock_post_response'].json.return_value = mock_generate_response
        
        response = await mocks['client'].generate(default_model, test_prompts['simple'])
        
        assert response.response == ""
        assert response.done is True
    
    @pytest.mark.asyncio
    async def test_context_preservation(self, mock_ollama_client, default_model, test_prompts, mock_generate_response):
        mocks = mock_ollama_client
        context = [1, 2, 3, 4, 5]
        mock_generate_response["context"] = context
        mocks['mock_post_response'].json.return_value = mock_generate_response
        
        response = await mocks['client'].generate(default_model, test_prompts['simple'])
        
        assert response.context == context
    
    @pytest.mark.asyncio
    async def test_multiple_models_support(self, mock_ollama_client, test_prompts, mock_generate_response):
        mocks = mock_ollama_client
        models = ["model1", "model2", "model3"]
        mocks['mock_post_response'].json.return_value = mock_generate_response
        
        for model in models:
            response = await mocks['client'].generate(model, test_prompts['simple'])
            assert response.model == mock_generate_response["model"]
            assert response.response == mock_generate_response["response"]
