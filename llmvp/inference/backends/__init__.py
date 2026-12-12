"""
LLMVP's backend: the batched llama.cpp backend (llama_cpp_backend) and the
process-wide instance with its teardown latch (factory).
"""

from .llama_cpp_backend import LlamaCppBackend
from .factory import create_backend, get_backend

__all__ = [
    "LlamaCppBackend",
    "create_backend",
    "get_backend",
]
