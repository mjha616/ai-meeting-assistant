"""Isolated LLM provider adapter (Groq free tier or local Ollama only).

Provider selection is controlled explicitly via LLM_PROVIDER in .env.
There is NO automatic fallback to any paid provider or other external service.
API keys are read strictly on the backend and never exposed in errors, logs, or responses.
"""

import re
import time

import requests
from groq import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from backend.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)

# Limited retry policy: at most 1 retry (2s) on Groq rate limits to avoid burning quota.
MAX_RATE_LIMIT_RETRIES = 1
RATE_LIMIT_RETRY_SECONDS = 2
LLM_TIMEOUT_SECONDS = 60.0


class LLMConfigurationError(Exception):
    """Raised when the selected LLM provider is missing a valid API key or config."""


class LLMRateLimitError(Exception):
    """Raised when the provider rate limit is exceeded."""


class LLMTimeoutError(Exception):
    """Raised when the LLM request times out."""


class LLMProviderError(Exception):
    """Raised when the LLM provider request fails due to connection or upstream errors."""


def _is_placeholder_key(value: str) -> bool:
    return not value or value.startswith("your_")


def get_active_llm_info() -> tuple[str, str, bool]:
    """Return (provider_name, model_name, is_configured) without exposing credentials."""
    if LLM_PROVIDER == "groq":
        return "groq", GROQ_MODEL, not _is_placeholder_key(GROQ_API_KEY)
    if LLM_PROVIDER == "ollama":
        return "ollama", OLLAMA_MODEL, bool(OLLAMA_BASE_URL and OLLAMA_MODEL)
    return LLM_PROVIDER, "unknown", False


def _strip_thinking_tags(text: str) -> str:
    """Remove optional <think>...</think> blocks emitted by reasoning models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _call_groq(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    if _is_placeholder_key(GROQ_API_KEY):
        raise LLMConfigurationError(
            "GROQ_API_KEY is not set in backend .env. Add your free key or switch LLM_PROVIDER=ollama."
        )

    client = Groq(api_key=GROQ_API_KEY, timeout=LLM_TIMEOUT_SECONDS)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            completion = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = completion.choices[0].message.content or ""
            return _strip_thinking_tags(content)
        except AuthenticationError as exc:
            raise LLMConfigurationError(
                "Groq rejected the configured API key. Verify GROQ_API_KEY in backend .env."
            ) from exc
        except RateLimitError as exc:
            if attempt < MAX_RATE_LIMIT_RETRIES:
                time.sleep(RATE_LIMIT_RETRY_SECONDS)
                continue
            raise LLMRateLimitError(
                "Groq free-tier rate limit reached. Wait a moment before trying again."
            ) from exc
        except APITimeoutError as exc:
            raise LLMTimeoutError(
                "The Groq request timed out. Try a shorter audio recording or retry shortly."
            ) from exc
        except APIConnectionError as exc:
            raise LLMProviderError(
                "Could not connect to Groq API. Check your internet connection."
            ) from exc
        except APIError as exc:
            raise LLMProviderError(
                f"Groq API error (status {getattr(exc, 'status_code', 'unknown')}). Please try again."
            ) from exc

    raise LLMRateLimitError("Groq free-tier rate limit reached. Please try again shortly.")


def _call_ollama(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Local alternative using Ollama (zero API quota, runs entirely on your machine)."""
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            },
            timeout=120,
        )
    except requests.Timeout as exc:
        raise LLMTimeoutError(
            "Local Ollama request timed out. Smaller models (e.g., qwen2.5:3b) respond faster on CPU."
        ) from exc
    except requests.RequestException as exc:
        raise LLMProviderError(
            f"Could not reach local Ollama server at {OLLAMA_BASE_URL}. Make sure Ollama is running."
        ) from exc

    if not response.ok:
        raise LLMProviderError(f"Ollama returned error status {response.status_code}.")

    content = response.json().get("message", {}).get("content", "")
    return _strip_thinking_tags(content)


def generate_text(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> str:
    """Send a system + user prompt to the explicitly configured provider and return text."""
    if LLM_PROVIDER == "groq":
        return _call_groq(system_prompt, user_prompt, temperature, max_tokens)
    if LLM_PROVIDER == "ollama":
        return _call_ollama(system_prompt, user_prompt, temperature, max_tokens)

    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. Choose 'groq' or 'ollama'."
    )
