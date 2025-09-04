"""
Core modules for LLM testing.

This package contains the core functionality for testing Language Learning Models,
including the main client for interacting with LLM APIs and response handling.
"""

from .client import OllamaTestClient, OllamaResponse, PerformanceMetrics

__all__ = ['OllamaTestClient', 'OllamaResponse', 'PerformanceMetrics']
