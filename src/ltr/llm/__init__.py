"""LLM provider layer — one swappable interface over Ollama / Bedrock / Gemini / Groq / Cerebras."""

from ltr.llm.provider import LLM, complete, complete_json

__all__ = ["LLM", "complete", "complete_json"]
