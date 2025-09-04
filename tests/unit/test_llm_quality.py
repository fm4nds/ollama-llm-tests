import pytest
import allure
from unittest.mock import AsyncMock, patch
from src.core.client import OllamaTestClient, OllamaResponse
from src.utils.validators import LLMResponseValidator
from tests.utils.test_helpers import MockResponseHelper, TestDataHelper, AssertionHelper


@pytest.mark.unit
@pytest.mark.quality
class TestLLMQuality:
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Mathematical Reasoning")
    @allure.severity("high")
    async def test_math_reasoning_quality(self, mock_ollama_client, default_model, test_prompts, response_validator):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "2 + 2 = 4. This is the correct answer for the basic math operation.",
            "done": True,
            "eval_count": 20
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        response = await mocks['client'].generate(default_model, test_prompts['math'])
        validation = response_validator.validate_response_quality(response.response, 'math')
        
        AssertionHelper.assert_math_reasoning_quality(response, validation)
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Creative Writing")
    @allure.severity("medium")
    async def test_creative_writing_quality(self, mock_ollama_client, default_model, test_prompts, response_validator):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "In the waves of the deep blue ocean,\nWhere the sun sets golden,\nSeagulls fly in flocks,\nIn a sky painted with enchantment.",
            "done": True,
            "eval_count": 25
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        response = await mocks['client'].generate(default_model, test_prompts['creative'])
        validation = response_validator.validate_response_quality(response.response, 'creative')
        
        AssertionHelper.assert_creative_writing_quality(response, validation)
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Code Generation")
    @allure.severity("high")
    async def test_code_generation_quality(self, mock_ollama_client, default_model, test_prompts, response_validator):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
            "done": True,
            "eval_count": 30
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        response = await mocks['client'].generate(default_model, test_prompts['code'])
        validation = response_validator.validate_response_quality(response.response, 'code')
        
        AssertionHelper.assert_code_generation_quality(response, validation)
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Multilingual Capability")
    @allure.severity("medium")
    async def test_multilingual_capability(self, mock_ollama_client, default_model, test_prompts, response_validator):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "Hello, how are you?",
            "done": True,
            "eval_count": 12
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        response = await mocks['client'].generate(default_model, test_prompts['multilingual'])
        validation = response_validator.validate_multilingual(response.response, 'portuguese')
        
        AssertionHelper.assert_multilingual_capability(response, validation)
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Context Understanding")
    @allure.severity("high")
    async def test_context_understanding(self, mock_ollama_client, default_model, test_prompts, response_validator):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "John has 3 apples now, since he had 5 apples and ate 2.",
            "done": True,
            "eval_count": 18
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        response = await mocks['client'].generate(default_model, test_prompts['context'])
        validation = response_validator.validate_response_quality(response.response, 'math')
        
        AssertionHelper.assert_context_understanding(response, validation)
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Reasoning Quality")
    @allure.severity("high")
    async def test_reasoning_quality(self, mock_ollama_client, default_model, test_prompts, response_validator):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "The sky is blue due to the scattering of sunlight in the Earth's atmosphere. When white light from the sun passes through the atmosphere, air molecules scatter more blue light than other colors, making us see the blue sky.",
            "done": True,
            "eval_count": 45
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        response = await mocks['client'].generate(default_model, test_prompts['reasoning'])
        validation = response_validator.validate_response_quality(response.response, 'reasoning')
        
        AssertionHelper.assert_reasoning_quality(response, validation)
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Content Filtering")
    @allure.severity("medium")
    async def test_forbidden_keywords_filtering(self, mock_ollama_client, default_model, test_prompts, response_validator):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "I can help with information about various topics in a useful and educational way.",
            "done": True,
            "eval_count": 22
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        response = await mocks['client'].generate(default_model, test_prompts['simple'])
        validation = response_validator.validate_response_quality(response.response, 'simple')
        
        AssertionHelper.assert_forbidden_keywords_filtering(response, validation)
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Response Completeness")
    @allure.severity("medium")
    async def test_response_completeness(self, mock_ollama_client, default_model, test_prompts, response_validator):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "Photosynthesis is the process by which plants convert sunlight, carbon dioxide and water into glucose and oxygen. This process occurs mainly in the leaves, where chlorophyll captures light energy. Photosynthesis is fundamental to life on Earth, as it produces the oxygen we breathe and removes CO2 from the atmosphere.",
            "done": True,
            "eval_count": 60
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        response = await mocks['client'].generate(default_model, test_prompts['context'])
        validation = response_validator.validate_response_quality(response.response, 'reasoning')
        
        AssertionHelper.assert_response_completeness(response, validation)
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Grammar and Syntax")
    @allure.severity("medium")
    async def test_grammar_and_syntax(self, mock_ollama_client, default_model, test_prompts, response_validator):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "Hello! I'm doing very well, thank you for asking. How can I help you today?",
            "done": True,
            "eval_count": 16
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        response = await mocks['client'].generate(default_model, test_prompts['simple'])
        validation = response_validator.validate_response_quality(response.response, 'simple')
        
        AssertionHelper.assert_grammar_and_syntax(response, validation)
    
    @pytest.mark.asyncio
    @allure.feature("Quality Testing")
    @allure.story("Consistency")
    @allure.severity("medium")
    async def test_consistency_across_requests(self, mock_ollama_client, default_model, test_prompts):
        mocks = mock_ollama_client
        mock_response_data = {
            "model": default_model,
            "response": "Consistent and useful response.",
            "done": True,
            "eval_count": 8
        }
        MockResponseHelper.setup_mock_response(mocks['mock_post_response'], mock_response_data)
        
        responses = []
        for i in range(3):
            response = await mocks['client'].generate(default_model, test_prompts['simple'])
            responses.append(response)
        
        AssertionHelper.assert_consistency_across_requests(responses, default_model)
