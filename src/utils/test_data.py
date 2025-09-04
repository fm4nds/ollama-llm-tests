import random
import string
import uuid
from typing import Dict, List, Any, Optional
from datetime import datetime, timezone


class TestDataGenerator:
    
    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
    
    def generate_prompts(self) -> Dict[str, str]:
        base_prompts = {
            'simple': [
                "Hello, how are you?",
                "Good morning! How's everything?",
                "Hi, how can I help you?",
                "Hello, what's your name?",
                "Hi, what do you call yourself?"
            ],
            'math': [
                f"What is {random.randint(1, 100)} + {random.randint(1, 100)}?",
                f"Calculate {random.randint(10, 50)} * {random.randint(2, 10)}",
                f"What is the result of {random.randint(100, 1000)} - {random.randint(1, 100)}?",
                f"Divide {random.randint(50, 500)} by {random.randint(2, 10)}",
                f"What is {random.randint(2, 20)} to the power of {random.randint(2, 5)}?"
            ],
            'creative': [
                "Write a poem about the ocean.",
                "Create a story about a magical cat.",
                "Write a haiku about spring.",
                "Create a tale about a lost city.",
                "Write a poem about the stars."
            ],
            'reasoning': [
                "Explain why the sky is blue.",
                "Why do leaves change color in autumn?",
                "How does photosynthesis work?",
                "Why does ice float on water?",
                "Explain what gravity is."
            ],
            'code': [
                "Write a Python function that calculates the factorial of a number.",
                "Create a function that reverses a string.",
                "Write a bubble sort algorithm.",
                "Create a function that checks if a number is prime.",
                "Write a function that calculates the Fibonacci sequence."
            ],
            'multilingual': [
                "Translate 'Hello, how are you?' to Portuguese.",
                "How do you say 'thank you' in Spanish?",
                "Translate 'Good morning' to English.",
                "How do you say 'water' in French?",
                "Translate 'Good night' to Portuguese."
            ],
            'context': [
                f"Based on the context: 'John has {random.randint(1, 10)} apples and ate {random.randint(1, 5)}.' How many apples does John have now?",
                f"Mary had {random.randint(10, 50)} dollars and spent {random.randint(5, 20)} dollars. How much is left?",
                f"A car traveled {random.randint(100, 500)} km in {random.randint(2, 8)} hours. What was the average speed?",
                f"A pizza was divided into {random.randint(4, 12)} equal pieces. If {random.randint(1, 6)} pieces were eaten, how many remain?",
                f"Anna is {random.randint(5, 20)} years old and her sister is {random.randint(2, 10)} years younger. How old is the sister?"
            ]
        }
        
        return {category: random.choice(prompts) for category, prompts in base_prompts.items()}
    
    def generate_random_text(self, min_length: int = 10, max_length: int = 100) -> str:
        length = random.randint(min_length, max_length)
        words = [
            "the", "a", "of", "to", "in", "for", "on", "with", "by", "at", "from", "about",
            "house", "city", "person", "time", "water", "sun", "moon", "star", "ocean",
            "tree", "flower", "animal", "book", "music", "art", "dream", "life", "love"
        ]
        return " ".join(random.choices(words, k=length))
    
    def generate_conversation(self, length: int = 5) -> List[Dict[str, str]]:
        topics = [
            "What is the capital of Brazil?",
            "How is the weather today?",
            "Do you like music?",
            "What's your favorite color?",
            "Do you have any hobbies?"
        ]
        
        responses = [
            "The capital of Brazil is Brasilia.",
            "The weather is sunny today.",
            "Yes, I love music!",
            "My favorite color is blue.",
            "I like reading and walking."
        ]
        
        conversation = []
        for i in range(length):
            if i < len(topics):
                conversation.append({"role": "user", "content": topics[i]})
                if i < len(responses):
                    conversation.append({"role": "assistant", "content": responses[i]})
        
        return conversation
    
    def generate_model_options(self) -> Dict[str, Any]:
        return {
            "temperature": round(random.uniform(0.1, 1.0), 1),
            "top_p": round(random.uniform(0.5, 1.0), 1),
            "max_tokens": random.choice([50, 100, 150, 200, 300]),
            "repeat_penalty": round(random.uniform(1.0, 1.5), 1),
            "top_k": random.randint(10, 50)
        }
    
    def generate_mock_response(self, model_name: str = None) -> Dict[str, Any]:
        if model_name is None:
            model_name = random.choice(["llama2", "codellama", "mistral", "phi"])
        
        return {
            "model": model_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "response": self.generate_random_text(20, 100),
            "done": True,
            "context": [random.randint(1, 1000) for _ in range(random.randint(5, 15))],
            "total_duration": random.randint(1000000000, 5000000000),
            "load_duration": random.randint(500000000, 2000000000),
            "prompt_eval_count": random.randint(5, 50),
            "prompt_eval_duration": random.randint(100000000, 1000000000),
            "eval_count": random.randint(10, 100),
            "eval_duration": random.randint(200000000, 2000000000)
        }
    
    def generate_performance_thresholds(self) -> Dict[str, float]:
        return {
            'max_response_time': random.uniform(5.0, 15.0),
            'min_tokens_per_second': random.uniform(5.0, 20.0),
            'max_memory_usage': random.randint(512 * 1024 * 1024, 2048 * 1024 * 1024),
            'min_accuracy_threshold': random.uniform(0.7, 0.95)
        }
    
    def generate_quality_metrics(self) -> Dict[str, Any]:
        return {
            'min_response_length': random.randint(5, 20),
            'max_response_length': random.randint(1000, 3000),
            'min_readability_score': random.randint(20, 40),
            'max_readability_score': random.randint(80, 100),
            'required_keywords': random.sample(
                ["answer", "information", "data", "result", "solution"], 
                random.randint(0, 3)
            ),
            'forbidden_keywords': random.sample(
                ["error", "don't know", "can't", "impossible", "failure"], 
                random.randint(2, 5)
            )
        }
    
    def generate_test_id(self) -> str:
        return f"test_{uuid.uuid4().hex[:8]}"
    
    def generate_random_model_name(self) -> str:
        models = ["llama2", "codellama", "mistral", "phi", "gemma", "qwen", "tinyllama"]
        return random.choice(models)
