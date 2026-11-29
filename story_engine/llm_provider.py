"""Configurable LLM provider abstraction (Groq & Google Gemini) with Pydantic validation."""
import json
import os
from abc import ABC, abstractmethod
from typing import Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate_json(self, prompt: str, schema: Type[T]) -> T:
        """Generate structured JSON and validate it against a Pydantic model."""


class GroqLLMProvider(LLMProvider):
    name = "groq"

    def __init__(self, model: str = "openai/gpt-oss-120b"):
        self.model = model

    def generate_json(self, prompt: str, schema: Type[T]) -> T:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        from groq import Groq

        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.7,
        )
        raw = resp.choices[0].message.content
        return schema.model_validate(json.loads(raw))


class GeminiLLMProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str = "gemini-2.5-flash"):
        self.model = model

    def generate_json(self, prompt: str, schema: Type[T]) -> T:
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY / GEMINI_API_KEY is not set")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("google-genai package is not installed") from exc

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.7,
            ),
        )
        return schema.model_validate(json.loads(resp.text))


def get_llm_provider(provider_name: str | None = None) -> LLMProvider:
    name = (provider_name or os.environ.get("LLM_PROVIDER", "groq")).strip().lower()
    if name == "gemini":
        return GeminiLLMProvider()
    if name == "groq":
        return GroqLLMProvider()
    raise ValueError(f"Unsupported LLM_PROVIDER: {name}")
