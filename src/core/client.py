import asyncio
import json
import time
import uuid
from typing import Dict, List, Optional, Any, AsyncGenerator
import httpx
from dataclasses import dataclass, asdict
from enum import Enum


class ModelStatus(Enum):
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"


@dataclass
class OllamaResponse:
    model: str
    response: str
    done: bool
    context: Optional[List[int]] = None
    total_duration: Optional[int] = None
    load_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_duration: Optional[int] = None
    eval_count: Optional[int] = None
    eval_duration: Optional[int] = None
    created_at: Optional[str] = None
    request_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PerformanceMetrics:
    response_time: float
    tokens_per_second: float
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    request_id: str
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OllamaTestClient:
    
    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 30.0):
        self.base_url = base_url
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
        self._session_id = str(uuid.uuid4())
    
    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            base_url=self.base_url, 
            timeout=self.timeout,
            headers={"User-Agent": f"OllamaTestClient/{self._session_id}"}
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._client:
            await self._client.aclose()
    
    async def health_check(self) -> bool:
        try:
            response = await self._client.get("/api/tags")
            return response.status_code == 200
        except Exception:
            return False
    
    async def list_models(self) -> List[Dict[str, Any]]:
        response = await self._client.get("/api/tags")
        response.raise_for_status()
        data = response.json()
        return data.get("models", [])
    
    async def generate(
        self, 
        model: str, 
        prompt: str, 
        stream: bool = False,
        options: Optional[Dict[str, Any]] = None
    ) -> OllamaResponse:
        request_id = str(uuid.uuid4())
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": stream
        }
        
        if options:
            payload["options"] = options
        
        start_time = time.time()
        
        if stream:
            return await self._generate_stream(payload, start_time, request_id)
        else:
            return await self._generate_single(payload, start_time, request_id)
    
    async def _generate_single(self, payload: Dict[str, Any], start_time: float, request_id: str) -> OllamaResponse:
        response = await self._client.post("/api/generate", json=payload)
        response.raise_for_status()
        
        data = response.json()
        
        return OllamaResponse(
            model=data.get("model", ""),
            response=data.get("response", ""),
            done=data.get("done", True),
            context=data.get("context"),
            total_duration=data.get("total_duration"),
            load_duration=data.get("load_duration"),
            prompt_eval_count=data.get("prompt_eval_count"),
            prompt_eval_duration=data.get("prompt_eval_duration"),
            eval_count=data.get("eval_count"),
            eval_duration=data.get("eval_duration"),
            created_at=data.get("created_at"),
            request_id=request_id
        )
    
    async def _generate_stream(self, payload: Dict[str, Any], start_time: float, request_id: str) -> OllamaResponse:
        full_response = ""
        final_data = {}
        
        async with self._client.stream("POST", "/api/generate", json=payload) as response:
            async for line in response.aiter_lines():
                if line.strip():
                    data = json.loads(line)
                    if "response" in data:
                        full_response += data["response"]
                    final_data = data
        
        return OllamaResponse(
            model=final_data.get("model", ""),
            response=full_response,
            done=final_data.get("done", True),
            context=final_data.get("context"),
            total_duration=final_data.get("total_duration"),
            load_duration=final_data.get("load_duration"),
            prompt_eval_count=final_data.get("prompt_eval_count"),
            prompt_eval_duration=final_data.get("prompt_eval_duration"),
            eval_count=final_data.get("eval_count"),
            eval_duration=final_data.get("eval_duration"),
            created_at=final_data.get("created_at"),
            request_id=request_id
        )
    
    async def chat(
        self, 
        model: str, 
        messages: List[Dict[str, str]], 
        stream: bool = False,
        options: Optional[Dict[str, Any]] = None
    ) -> OllamaResponse:
        request_id = str(uuid.uuid4())
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream
        }
        
        if options:
            payload["options"] = options
        
        start_time = time.time()
        response = await self._client.post("/api/chat", json=payload)
        response.raise_for_status()
        
        data = response.json()
        
        assistant_message = ""
        if "message" in data and "content" in data["message"]:
            assistant_message = data["message"]["content"]
        
        return OllamaResponse(
            model=data.get("model", ""),
            response=assistant_message,
            done=data.get("done", True),
            context=data.get("context"),
            total_duration=data.get("total_duration"),
            load_duration=data.get("load_duration"),
            prompt_eval_count=data.get("prompt_eval_count"),
            prompt_eval_duration=data.get("prompt_eval_duration"),
            eval_count=data.get("eval_count"),
            eval_duration=data.get("eval_duration"),
            created_at=data.get("created_at"),
            request_id=request_id
        )
    
    def calculate_performance_metrics(self, response: OllamaResponse, response_time: float) -> PerformanceMetrics:
        total_tokens = (response.prompt_eval_count or 0) + (response.eval_count or 0)
        prompt_tokens = response.prompt_eval_count or 0
        completion_tokens = response.eval_count or 0
        
        tokens_per_second = completion_tokens / response_time if response_time > 0 else 0
        
        return PerformanceMetrics(
            response_time=response_time,
            tokens_per_second=tokens_per_second,
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            request_id=response.request_id or str(uuid.uuid4()),
            timestamp=time.time()
        )
