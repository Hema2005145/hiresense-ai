"""
LLM provider abstraction.

Every service that needs to call an LLM (RAG answering, interview
question generation, answer evaluation, resume rewriting) depends on
the `LLMProvider` interface below, never on a concrete SDK. This is
what makes "swap Gemini for OpenAI or Claude" a one-line config change
(`LLM_PROVIDER=openai` in .env) instead of a code change scattered
across every service that happens to call an LLM.

Design pattern: this is the Strategy pattern (interchangeable
algorithm/implementation behind a common interface) combined with a
simple Factory function that picks the concrete strategy based on
configuration.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.core.exceptions import ExternalServiceError
import concurrent.futures

# Timeout (seconds) for Gemini SDK calls to avoid indefinite hangs
GEMINI_CALL_TIMEOUT = 30

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Normalized response shape returned by every provider.

    Keeping this provider-agnostic means calling code never has to
    know whether `text` came from Gemini's `.text`, OpenAI's
    `choices[0].message.content`, or Claude's `content[0].text` — each
    provider implementation does that translation once, here.
    """

    text: str
    model: str
    provider: str


class LLMProvider(ABC):
    """Abstract interface every concrete LLM provider must implement."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        """
        Generates a single completion for `prompt`.

        Raises:
            ExternalServiceError: if the underlying API call fails.
        """
        raise NotImplementedError


class GeminiProvider(LLMProvider):
    """Google Gemini implementation of LLMProvider.

    This implementation supports either the legacy `google.generativeai`
    package (import path `google.generativeai`) or the newer
    `google-genai` package (import path `google.genai`). It prefers the
    legacy package when present but falls back to the newer SDK and
    adapts its call surface so the rest of the app can remain
    provider-agnostic.
    """

    def __init__(self, api_key: str, model_name: str) -> None:
        if not api_key:
            raise ExternalServiceError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in .env."
            )

        # Use only the modern google-genai SDK and construct a client
        # that authenticates with the API key. Avoid legacy SDKs and
        # ADC/Vertex/OAuth-based flows which cause the ACCESS_TOKEN_TYPE_UNSUPPORTED
        # error in environments intended to use the Gemini Developer API.
        self._model_name = model_name
        try:
            import google.genai as genai  # type: ignore
            # Clean API key (strip whitespace and surrounding quotes if any)
            _api_key = api_key.strip() if isinstance(api_key, str) else api_key
            if isinstance(_api_key, str) and ((_api_key.startswith('"') and _api_key.endswith('"')) or (_api_key.startswith("'") and _api_key.endswith("'"))):
                _api_key = _api_key[1:-1]

            # Create a Client explicitly with api_key so the SDK uses the
            # Gemini Developer API (API-key auth) rather than ADC/OAuth.
            self._genai = genai
            try:
                self._genai_client = genai.Client(api_key=_api_key)
            except TypeError:
                # Older/newer minor SDK differences: fallback to module-level
                # client builder that accepts api_key as kwarg.
                self._genai_client = genai.Client(api_key=_api_key)  # retry (will raise if unsupported)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to import google.genai or create client")
            raise ExternalServiceError(
                "Gemini SDK (google-genai) is not installed or failed to initialize. "
                "Install google-genai and set GEMINI_API_KEY in .env."
            ) from exc

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        try:
            logger.info("[RAG DEBUG] GeminiProvider.generate called (model=%s)", self._model_name)
            input_text = (system_prompt + "\n\n" if system_prompt else "") + prompt

            def _call_genai_models():
                logger.info("[RAG DEBUG] Gemini (genai) API call starting (client.models)")
                # Configure thinking_budget=0 for Gemini 2.5 thinking models so that
                # reasoning tokens do not exhaust the max_output_tokens budget and truncate output.
                config_kwargs = {
                    "temperature": temperature,
                    "max_output_tokens": max_output_tokens,
                }
                try:
                    if hasattr(self._genai.types, "ThinkingConfig"):
                        config_kwargs["thinking_config"] = self._genai.types.ThinkingConfig(thinking_budget=0)
                except Exception:
                    pass

                return self._genai_client.models.generate_content(
                    model=self._model_name,
                    contents=input_text,
                    config=self._genai.types.GenerateContentConfig(**config_kwargs),
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _executor:
                future = _executor.submit(_call_genai_models)
                try:
                    response = future.result(timeout=GEMINI_CALL_TIMEOUT)
                    logger.info("[RAG DEBUG] Gemini (genai) API call returned")
                except concurrent.futures.TimeoutError as te:
                    logger.exception("Gemini (genai) API call timed out")
                    raise ExternalServiceError(
                        f"Gemini API call timed out after {GEMINI_CALL_TIMEOUT}s"
                    ) from te

            # Extract text from several possible response shapes
            text = ""
            if response is None:
                text = ""
            else:
                if hasattr(response, 'candidates'):
                    candidates = getattr(response, 'candidates')
                    if isinstance(candidates, (list, tuple)) and candidates:
                        first = candidates[0]
                        text = getattr(first, 'content', None)
                        if hasattr(text, 'text'):
                            text = getattr(text, 'text')
                        elif hasattr(first, 'content') and hasattr(first.content, 'parts'):
                            try:
                                parts = [p.text for p in first.content.parts if hasattr(p, 'text')]
                                text = '\n'.join(parts)
                            except Exception:
                                text = str(first)
                if not text and hasattr(response, 'text'):
                    text = getattr(response, 'text')
                if not text and hasattr(response, 'output_text'):
                    text = getattr(response, 'output_text')
                if not text and hasattr(response, 'output'):
                    text = getattr(response, 'output')

            return LLMResponse(
                text=text or "",
                model=self._model_name,
                provider="gemini",
            )
        except Exception as exc:  # noqa: BLE001 - normalize all SDK errors
            logger.exception("Gemini generation failed")
            raise ExternalServiceError(
                f"Gemini API call failed: {exc}"
            ) from exc


class OpenAIProvider(LLMProvider):
    """OpenAI implementation of LLMProvider.

    Included now, fully working, even though OpenAI is not the
    default — this is what proves the abstraction actually works
    rather than being a theoretical interface with one implementation.
    """

    def __init__(self, api_key: str, model_name: str) -> None:
        if not api_key:
            raise ExternalServiceError(
                "OpenAI API key is not configured. Set OPENAI_API_KEY in .env."
            )
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model_name = model_name

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            completion = self._client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_output_tokens,
            )
            return LLMResponse(
                text=completion.choices[0].message.content or "",
                model=self._model_name,
                provider="openai",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("OpenAI generation failed")
            raise ExternalServiceError(
                f"OpenAI API call failed: {exc}"
            ) from exc


class ClaudeProvider(LLMProvider):
    """Anthropic Claude implementation of LLMProvider."""

    def __init__(self, api_key: str, model_name: str) -> None:
        if not api_key:
            raise ExternalServiceError(
                "Anthropic API key is not configured. Set ANTHROPIC_API_KEY in .env."
            )
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model_name = model_name

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        try:
            message = self._client.messages.create(
                model=self._model_name,
                system=system_prompt or "",
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_output_tokens,
            )
            text = "".join(
                block.text for block in message.content if block.type == "text"
            )
            return LLMResponse(
                text=text,
                model=self._model_name,
                provider="claude",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Claude generation failed")
            raise ExternalServiceError(
                f"Claude API call failed: {exc}"
            ) from exc


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """
    Factory that returns the configured LLMProvider implementation.

    This is the single place in the codebase that branches on
    `settings.llm_provider`. Every service depends on the
    `LLMProvider` interface (usually via FastAPI's `Depends`), never
    on this factory's branches directly.
    """
    settings = settings or get_settings()

    if settings.llm_provider == "gemini":
        return GeminiProvider(settings.gemini_api_key, settings.gemini_model_name)
    if settings.llm_provider == "openai":
        return OpenAIProvider(settings.openai_api_key, settings.openai_model_name)
    if settings.llm_provider == "claude":
        return ClaudeProvider(
            settings.anthropic_api_key, settings.anthropic_model_name
        )

    raise ValueError(f"Unknown LLM provider configured: {settings.llm_provider}")
