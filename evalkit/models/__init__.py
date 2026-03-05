from .base import LLM, LLMResponse
from .anthropic import AnthropicClient
from .openai import OpenAIClient


def build(provider: str, name: str, **kwargs) -> LLM:
    if provider == "anthropic":
        return AnthropicClient(model=name, **kwargs)
    if provider == "openai":
        return OpenAIClient(model=name, **kwargs)
    raise ValueError(f"unknown provider: {provider}")


__all__ = ["LLM", "LLMResponse", "AnthropicClient", "OpenAIClient", "build"]
