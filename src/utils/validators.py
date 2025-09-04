import re
import math
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ValidationResult:
    is_valid: bool
    score: float
    errors: List[str]
    warnings: List[str]
    details: Dict[str, Any]


class LLMResponseValidator:
    
    def __init__(self):
        self.math_patterns = [
            r'\d+\s*[+\-*/]\s*\d+\s*=\s*\d+',
            r'\d+\s*plus\s*\d+\s*equals\s*\d+',
            r'\d+\s*minus\s*\d+\s*equals\s*\d+',
            r'\d+\s*times\s*\d+\s*equals\s*\d+'
        ]
        
        self.code_patterns = [
            r'def\s+\w+\s*\(',
            r'function\s+\w+\s*\(',
            r'class\s+\w+',
            r'import\s+\w+',
            r'return\s+',
            r'if\s+\w+',
            r'for\s+\w+\s+in',
            r'while\s+\w+'
        ]
    
    def validate_response_quality(self, response: str, prompt_type: str) -> ValidationResult:
        errors = []
        warnings = []
        details = {}
        score = 0.0
        
        if not response or len(response.strip()) == 0:
            errors.append("Empty response")
            return ValidationResult(False, 0.0, errors, warnings, details)
        
        length = len(response)
        details['length'] = length
        
        if length < 10:
            errors.append("Response too short")
        elif length > 5000:
            warnings.append("Response too long")
        
        if response.endswith(('.', '!', '?')):
            score += 0.1
        else:
            warnings.append("Response doesn't end with punctuation")
        
        if response[0].isupper():
            score += 0.1
        else:
            warnings.append("Response doesn't start with capital letter")
        
        if prompt_type == 'math':
            math_result = self._validate_math_response(response)
            score += math_result.score
            errors.extend(math_result.errors)
            warnings.extend(math_result.warnings)
            details['math_validation'] = math_result.details
        
        elif prompt_type == 'code':
            code_result = self._validate_code_response(response)
            score += code_result.score
            errors.extend(code_result.errors)
            warnings.extend(code_result.warnings)
            details['code_validation'] = code_result.details
        
        elif prompt_type == 'creative':
            creative_result = self._validate_creative_response(response)
            score += creative_result.score
            errors.extend(creative_result.errors)
            warnings.extend(creative_result.warnings)
            details['creative_validation'] = creative_result.details
        
        forbidden_words = ['error', 'don\'t know', 'can\'t', 'impossible']
        response_lower = response.lower()
        found_forbidden = [word for word in forbidden_words if word in response_lower]
        if found_forbidden:
            errors.append(f"Contains forbidden words: {found_forbidden}")
            score -= 0.3
        
        if len(response.split()) > 3:
            score += 0.2
        
        is_valid = len(errors) == 0
        return ValidationResult(is_valid, min(1.0, max(0.0, score)), errors, warnings, details)
    
    def _validate_math_response(self, response: str) -> ValidationResult:
        errors = []
        warnings = []
        details = {}
        score = 0.0
        
        if re.search(r'\d+', response):
            score += 0.3
            details['contains_numbers'] = True
        else:
            errors.append("Math response doesn't contain numbers")
        
        has_math_pattern = any(re.search(pattern, response, re.IGNORECASE) for pattern in self.math_patterns)
        if has_math_pattern:
            score += 0.4
            details['has_math_pattern'] = True
        else:
            warnings.append("No clear math pattern found")
        
        operations = ['+', '-', '*', '/', 'plus', 'minus', 'times', 'divided']
        has_operation = any(op in response.lower() for op in operations)
        if has_operation:
            score += 0.3
            details['has_operation'] = True
        
        return ValidationResult(len(errors) == 0, score, errors, warnings, details)
    
    def _validate_code_response(self, response: str) -> ValidationResult:
        errors = []
        warnings = []
        details = {}
        score = 0.0
        
        has_code_pattern = any(re.search(pattern, response) for pattern in self.code_patterns)
        if has_code_pattern:
            score += 0.5
            details['has_code_pattern'] = True
        else:
            errors.append("No code pattern found")
        
        if '    ' in response or '\t' in response:
            score += 0.2
            details['has_indentation'] = True
        
        if '#' in response or '//' in response or '/*' in response:
            score += 0.1
            details['has_comments'] = True
        
        if 'def ' in response or 'import ' in response or 'class ' in response:
            score += 0.2
            details['is_python'] = True
        
        return ValidationResult(len(errors) == 0, score, errors, warnings, details)
    
    def _validate_creative_response(self, response: str) -> ValidationResult:
        errors = []
        warnings = []
        details = {}
        score = 0.0
        
        if len(response) > 50:
            score += 0.3
            details['adequate_length'] = True
        else:
            warnings.append("Creative response too short")
        
        if '\n' in response:
            score += 0.2
            details['has_line_breaks'] = True
        
        poetic_words = ['ocean', 'sky', 'sun', 'moon', 'star', 'dream', 'love', 'life']
        found_poetic = [word for word in poetic_words if word in response.lower()]
        if found_poetic:
            score += 0.3
            details['poetic_words'] = found_poetic
        
        words = response.lower().split()
        if len(set(words)) < len(words) * 0.8:
            score += 0.1
            details['has_repetition'] = True
        
        generic_responses = ['can\'t', 'don\'t know', 'unable', 'impossible']
        is_generic = any(phrase in response.lower() for phrase in generic_responses)
        if is_generic:
            errors.append("Response too generic")
            score -= 0.5
        
        return ValidationResult(len(errors) == 0, score, errors, warnings, details)
    
    def validate_performance(self, response_time: float, tokens_per_second: float, 
                           thresholds: Dict[str, float]) -> ValidationResult:
        errors = []
        warnings = []
        details = {
            'response_time': response_time,
            'tokens_per_second': tokens_per_second
        }
        score = 0.0
        
        max_time = thresholds.get('max_response_time', 10.0)
        if response_time <= max_time:
            score += 0.5
        else:
            errors.append(f"Response time too high: {response_time:.2f}s > {max_time}s")
        
        min_tokens = thresholds.get('min_tokens_per_second', 10.0)
        if tokens_per_second >= min_tokens:
            score += 0.5
        else:
            warnings.append(f"Low tokens per second: {tokens_per_second:.2f} < {min_tokens}")
        
        return ValidationResult(len(errors) == 0, score, errors, warnings, details)
    
    def validate_multilingual(self, response: str, expected_language: str) -> ValidationResult:
        errors = []
        warnings = []
        details = {}
        score = 0.0
        
        portuguese_words = ['o', 'a', 'de', 'do', 'da', 'em', 'no', 'na', 'para', 'com']
        english_words = ['the', 'a', 'an', 'of', 'in', 'on', 'at', 'to', 'for', 'with']
        
        response_lower = response.lower()
        
        if expected_language == 'portuguese':
            found_pt = sum(1 for word in portuguese_words if word in response_lower)
            found_en = sum(1 for word in english_words if word in response_lower)
            
            if found_pt > found_en:
                score += 0.7
                details['language_detected'] = 'portuguese'
            else:
                errors.append("Response not in Portuguese")
        
        elif expected_language == 'english':
            found_en = sum(1 for word in english_words if word in response_lower)
            found_pt = sum(1 for word in portuguese_words if word in response_lower)
            
            if found_en > found_pt:
                score += 0.7
                details['language_detected'] = 'english'
            else:
                errors.append("Response not in English")
        
        
        return ValidationResult(len(errors) == 0, score, errors, warnings, details)
