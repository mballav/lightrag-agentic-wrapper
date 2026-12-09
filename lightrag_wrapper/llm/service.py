"""Unified LiteLLM client for chat, embeddings, and other LLM APIs.

LiteLLM already supports ``num_retries`` on completion/responses and has
``*_with_retries`` helpers that use tenacity. Coverage is uneven for
embedding, image, audio, rerank, and moderation. This service therefore
applies one tenacity policy to every operation so retries, backoff, and
error wrapping behave the same regardless of request type.
"""

from __future__ import annotations

import asyncio
import gc
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
import tenacity

from lightrag_wrapper.config import LightRAGConfig, get_config
from lightrag_wrapper.exceptions import LLMServiceError
from lightrag_wrapper.log import get_logger
from lightrag_wrapper.llm.usage import note_token_usage
from lightrag_wrapper.query_timing import note_reported_llm_seconds
from lightrag_wrapper.tracing import apply_call_tracing, apply_litellm_tracing

logger = get_logger(__name__)

RetryStrategy = Literal["exponential_backoff_retry", "constant_retry"]

# Kwargs LightRAG injects that must not be forwarded to LiteLLM.
_LIGHTRAG_COMPLETION_DROP = frozenset(
    {
        "hashing_kv",
        "token_tracker",
        "openai_client_configs",
        "use_azure",
        "azure_deployment",
        "image_inputs",
        "host",
        "keyword_extraction",
        "entity_extraction",
        "enable_cot",
        "_priority",
    }
)
_LIGHTRAG_EMBED_DROP = frozenset(
    {
        "token_tracker",
        "client_configs",
        "use_azure",
        "azure_deployment",
        "host",
        "embed_model",
        "context",
        "query_prefix",
        "document_prefix",
        "max_token_size",
        "embedding_dim",
        "_priority",
    }
)

# Public operation names → async LiteLLM entry points.
# Callers may also pass a raw litellm attribute name via ``invoke``.
_OPERATION_ALIASES: dict[str, str] = {
    "completion": "acompletion",
    "chat": "acompletion",
    "chat_completion": "acompletion",
    "acompletion": "acompletion",
    "text_completion": "atext_completion",
    "atext_completion": "atext_completion",
    "embedding": "aembedding",
    "embeddings": "aembedding",
    "aembedding": "aembedding",
    "image_generation": "aimage_generation",
    "aimage_generation": "aimage_generation",
    "image_edit": "aimage_edit",
    "aimage_edit": "aimage_edit",
    "image_variation": "aimage_variation",
    "aimage_variation": "aimage_variation",
    "transcription": "atranscription",
    "atranscription": "atranscription",
    "speech": "aspeech",
    "aspeech": "aspeech",
    "rerank": "arerank",
    "arerank": "arerank",
    "moderation": "amoderation",
    "amoderation": "amoderation",
    "responses": "aresponses",
    "aresponses": "aresponses",
}

# Exceptions that are worth retrying (LiteLLM + transport).
_RETRYABLE_TYPE_NAMES = frozenset(
    {
        "APIConnectionError",
        "APIError",
        "InternalServerError",
        "RateLimitError",
        "ServiceUnavailableError",
        "Timeout",
        "TimeoutError",
    }
)


async def close_llm_clients() -> None:
    """Close LiteLLM's cached HTTP clients while this event loop is still running.

    The clients keep TLS connections open for the whole process. On Windows,
    destroying those connections after ``asyncio.run`` has closed the loop
    logs ``Fatal error on SSL transport``.
    """
    litellm = sys.modules.get("litellm")
    if litellm is None:
        return
    closer = getattr(litellm, "close_litellm_async_clients", None)
    if callable(closer):
        await closer()
    # The clients form reference cycles, so a collection is what actually
    # drops the sockets. Do that before the loop closes, then let the
    # scheduled TLS shutdown writes finish.
    gc.collect()
    await asyncio.sleep(0)


def _import_litellm() -> Any:
    """Import LiteLLM and apply the process-wide tracing callback.

    Returns:
        The LiteLLM module.

    Raises:
        LLMServiceError: If LiteLLM is not installed.
    """
    try:
        import litellm
        apply_litellm_tracing(litellm)
    except ImportError as exc:
        raise LLMServiceError(
            "litellm is required for LLMService. Install it from requirements.txt."
        ) from exc
    return litellm


_GEMINI_API_HOST = "generativelanguage.googleapis.com"


def gemini_chat_api_base(api_base: str | None) -> str:
    """Return a Gemini host LiteLLM can append ``/models/{model}:{method}`` to.

    LiteLLM treats ``api_base`` as the version root and builds
    ``{api_base}/models/{model}:generateContent``. The Google service root
    has no version, so that request 404s. ``/v1beta`` is the root the
    LightRAG server uses for the same models.

    Args:
        api_base: Configured Gemini host. Blank values use the public
            ``v1beta`` root. A non-Google host is returned unchanged. A Google
            host with an empty path gets ``/v1beta`` appended.

    Returns:
        The API base LiteLLM should call.
    """
    root = f"https://{_GEMINI_API_HOST}/v1beta"
    if api_base is None or not api_base.strip():
        return root
    cleaned = api_base.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.netloc != _GEMINI_API_HOST:
        return cleaned
    if parsed.path.rstrip("/") in ("",):
        return f"{parsed.scheme}://{parsed.netloc}/v1beta"
    return cleaned


def resolve_litellm_model(binding: str, model: str) -> str:
    """Map a wrapper binding and model name to a LiteLLM model id.

    Args:
        binding: Provider name such as ``openai``, ``azure_openai``, ``ollama``,
            or ``gemini``.
        model: Bare model name, or a name that already contains ``/``.

    Returns:
        The LiteLLM model id. A name that already contains ``/`` is returned
        unchanged. Unknown providers are returned without a prefix.

    Raises:
        LLMServiceError: If ``model`` is empty.
    """
    cleaned = model.strip()
    if not cleaned:
        raise LLMServiceError("model must be a non-empty string")
    if "/" in cleaned:
        return cleaned

    provider = binding.strip().lower()
    if provider in {"openai", "openai_compatible", "openai-compatible"}:
        return f"openai/{cleaned}"
    if provider in {"azure_openai", "azure"}:
        return f"azure/{cleaned}"
    if provider == "ollama":
        return f"ollama/{cleaned}"
    if provider == "gemini":
        return f"gemini/{cleaned}"
    return cleaned


def _is_retryable(exc: BaseException) -> bool:
    """Report whether an exception should be retried.

    Args:
        exc: Exception raised by LiteLLM or the transport.

    Returns:
        ``True`` for known transient exception types, HTTP 429, and HTTP 500
        and above.
    """
    name = type(exc).__name__
    if name in _RETRYABLE_TYPE_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or status >= 500):
        return True
    return False


def _status_code(exc: BaseException) -> int | None:
    """Read an integer HTTP status from an exception.

    Args:
        exc: Exception that may carry ``status_code``.

    Returns:
        The status code, or ``None`` when it is missing or not an integer.
    """
    status = getattr(exc, "status_code", None)
    return status if isinstance(status, int) else None


def _embedding_vectors(response: Any) -> list[list[float]]:
    """Normalize a LiteLLM embedding response into a list of vectors.

    Args:
        response: A NumPy array, a list of numbers or vectors, or an object or
            mapping with a ``data`` sequence of embedding items.

    Returns:
        One vector per input. An empty or unrecognized payload becomes an
        empty list.
    """
    if isinstance(response, np.ndarray):
        return response.tolist()
    if isinstance(response, list):
        if not response:
            return []
        if isinstance(response[0], (int, float)):
            return [list(response)]  # type: ignore[arg-type]
        return [list(item) for item in response]

    data = getattr(response, "data", None)
    if data is None and isinstance(response, dict):
        data = response.get("data")
    if not data:
        return []

    vectors: list[list[float]] = []
    for item in data:
        embedding = getattr(item, "embedding", None)
        if embedding is None and isinstance(item, dict):
            embedding = item.get("embedding")
        if embedding is None:
            continue
        vectors.append(list(embedding))
    return vectors


class LLMService:
    """Sends LLM requests to the configured provider through LiteLLM.

    There are no public instance attributes. Model ids are exposed by the
    ``model_cheap``, ``model_mid_tier``, ``model_high_end``, and
    ``embedding_model`` properties. Credentials, timeouts, and the retry
    policy are fixed at construction.

    A Gemini profile routes high-end calls to the Gemini binding and limits
    them with a semaphore created on first use. Cheap and mid-tier calls keep
    the primary binding. Every operation shares one tenacity retry policy.
    LiteLLM's own retry count is forced to zero so retries are not doubled.
    """

    def __init__(
        self,
        config: LightRAGConfig | None = None,
        *,
        model_cheap: str | None = None,
        model_mid_tier: str | None = None,
        model_high_end: str | None = None,
        embedding_model: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        api_version: str | None = None,
        timeout: float | None = None,
        num_retries: int | None = None,
        retry_strategy: RetryStrategy | None = None,
        retry_min_wait: float | None = None,
        retry_max_wait: float | None = None,
        drop_params: bool | None = None,
        binding: str | None = None,
        embedding_binding: str | None = None,
        embedding_api_key: str | None = None,
        embedding_api_base: str | None = None,
    ) -> None:
        """Copy provider settings from explicit arguments or from ``config``.

        An explicit argument wins over the matching config field. When both
        are omitted, OpenAI-shaped defaults are used. A Gemini profile takes
        high-end model, key, host, timeout, and concurrency from the Gemini
        fields on ``config``.

        Args:
            config: Wrapper settings. ``None`` uses the built-in defaults and
                the explicit arguments.
            model_cheap: Cheap chat model name before the provider prefix.
            model_mid_tier: Mid-tier chat model name before the provider prefix.
            model_high_end: High-end chat model name before the provider prefix.
            embedding_model: Embedding model name before the provider prefix.
            api_key: API key for chat calls.
            api_base: API base URL for chat calls.
            api_version: Azure OpenAI API version.
            timeout: Timeout in seconds for calls that are not high-end Gemini.
            num_retries: Attempts for each call, including the first.
            retry_strategy: ``exponential_backoff_retry`` or ``constant_retry``.
            retry_min_wait: Minimum backoff wait in seconds.
            retry_max_wait: Maximum backoff wait in seconds.
            drop_params: Whether LiteLLM drops unsupported OpenAI parameters.
            binding: Provider name for cheap and mid-tier chat calls.
            embedding_binding: Provider name for embeddings.
            embedding_api_key: API key for embeddings. Falls back to the chat key.
            embedding_api_base: API base URL for embeddings. Falls back to the
                chat base URL.
        """
        self._config = config
        self._binding = binding or (config.llm_binding if config else "openai")
        self._embedding_binding = embedding_binding or (
            config.embedding_binding if config else self._binding
        )
        self._model_cheap = model_cheap or (config.llm_model_cheap if config else "gpt-6-luna")
        self._model_mid_tier = model_mid_tier or (config.llm_model_mid_tier if config else "gpt-6.1-terra")
        self._gemini_high_end = config is not None and config.llm_profile == "gemini"
        if self._gemini_high_end:
            self._high_end_binding = config.gemini_llm_binding
            self._model_high_end = model_high_end or config.gemini_llm_model_high_end
            self._high_end_api_key = config.gemini_llm_binding_api_key
            self._high_end_api_base = config.gemini_llm_binding_host
            self._high_end_timeout = float(config.gemini_llm_timeout)
            self._high_end_max_async = config.gemini_max_async_llm
        else:
            self._high_end_binding = self._binding
            self._model_high_end = model_high_end or (
                config.llm_model_high_end if config is not None else "gpt-6.2-sol"
            )
            self._high_end_api_key = None
            self._high_end_api_base = None
            self._high_end_timeout = float(config.llm_timeout if config is not None else 240)
            self._high_end_max_async = config.max_async_llm if config is not None else 4
        self._high_end_slots: asyncio.Semaphore | None = None
        self._embedding_model = embedding_model or (
            config.embedding_model if config else "text-embedding-3-small"
        )
        self._api_key = api_key
        if self._api_key is None and config is not None:
            self._api_key = config.llm_binding_api_key
        self._api_base = api_base
        if self._api_base is None and config is not None:
            self._api_base = config.llm_binding_host
        self._api_version = api_version
        if self._api_version is None and config is not None:
            self._api_version = config.azure_openai_api_version
        self._timeout = (
            float(timeout)
            if timeout is not None
            else float(config.llm_timeout if config is not None else 240)
        )
        self._num_retries = (
            num_retries
            if num_retries is not None
            else (config.llm_num_retries if config is not None else 3)
        )
        self._retry_strategy: RetryStrategy = (
            retry_strategy
            if retry_strategy is not None
            else (
                config.llm_retry_strategy
                if config is not None
                else "exponential_backoff_retry"
            )
        )
        self._retry_min_wait = (
            retry_min_wait
            if retry_min_wait is not None
            else (config.llm_retry_min_wait if config is not None else 1.0)
        )
        self._retry_max_wait = (
            retry_max_wait
            if retry_max_wait is not None
            else (config.llm_retry_max_wait if config is not None else 10.0)
        )
        self._drop_params = (
            drop_params
            if drop_params is not None
            else (config.llm_drop_params if config is not None else True)
        )
        self._embedding_api_key = embedding_api_key
        if self._embedding_api_key is None and config is not None:
            self._embedding_api_key = config.resolved_embedding_api_key
        if self._embedding_api_key is None:
            self._embedding_api_key = self._api_key
        self._embedding_api_base = embedding_api_base
        if self._embedding_api_base is None and config is not None:
            self._embedding_api_base = config.embedding_binding_host
        if self._embedding_api_base is None:
            self._embedding_api_base = self._api_base

        self._litellm: Any | None = None

    def _litellm_mod(self) -> Any:
        """Import LiteLLM once and apply the shared drop-params setting.

        Returns:
            The LiteLLM module.

        Raises:
            LLMServiceError: If LiteLLM is not installed.
        """
        if self._litellm is None:
            litellm = _import_litellm()
            if self._drop_params:
                litellm.drop_params = True
            self._litellm = litellm
        return self._litellm

    @classmethod
    async def from_env(cls) -> LLMService:
        """Build a service from the process-wide configuration.

        Returns:
            A service whose settings come from ``get_config``.
        """
        return cls(await get_config())

    @property
    def model_cheap(self) -> str:
        """Return the cheap chat model id with its LiteLLM provider prefix.

        Returns:
            A model id such as ``openai/gpt-6-luna``.
        """
        return resolve_litellm_model(self._binding, self._model_cheap)

    @property
    def model_mid_tier(self) -> str:
        """Return the mid-tier chat model id with its LiteLLM provider prefix.

        Returns:
            A model id such as ``openai/gpt-6.1-terra``.
        """
        return resolve_litellm_model(self._binding, self._model_mid_tier)

    @property
    def model_high_end(self) -> str:
        """Return the high-end chat model id with its LiteLLM provider prefix.

        Returns:
            The Gemini high-end id when this service was built for a Gemini
            profile, otherwise the primary high-end id.
        """
        return resolve_litellm_model(self._high_end_binding, self._model_high_end)

    @property
    def embedding_model(self) -> str:
        """Return the embedding model id with its LiteLLM provider prefix.

        Returns:
            A model id such as ``openai/text-embedding-3-small``.
        """
        return resolve_litellm_model(self._embedding_binding, self._embedding_model)

    # ------------------------------------------------------------------
    # High-level helpers
    # ------------------------------------------------------------------

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]] | None = None,
        *,
        prompt: str | None = None,
        system: str | None = None,
        model: str | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Run a chat completion through ``litellm.acompletion``.

        Builds a message list from ``prompt`` and ``system`` when ``messages``
        is omitted. The call then goes through ``invoke``, including retries.

        Args:
            messages: Chat messages. Used as-is when provided.
            prompt: User text used when ``messages`` is omitted.
            system: Optional system text placed before ``prompt``.
            model: Model id or bare model name. ``None`` uses the cheap model.
            stream: Whether LiteLLM should stream the completion.
            **kwargs: Provider parameters forwarded to LiteLLM.

        Returns:
            The LiteLLM completion response, or a stream when ``stream`` is set.

        Raises:
            LLMServiceError: If neither messages nor a prompt is given, the
                operation is unknown, or the call fails after retries.
        """
        resolved = list(messages) if messages is not None else []
        if not resolved:
            if prompt is None:
                raise LLMServiceError(
                    "complete() requires messages=... or prompt=...",
                    operation="completion",
                )
            if system:
                resolved.append({"role": "system", "content": system})
            resolved.append({"role": "user", "content": prompt})
        return await self.invoke(
            "completion",
            messages=resolved,
            model=model,
            stream=stream,
            **kwargs,
        )

    async def complete_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run a legacy text completion through ``litellm.atext_completion``.

        Args:
            prompt: Completion prompt.
            model: Model id or bare model name. ``None`` uses the cheap model.
            **kwargs: Provider parameters forwarded to LiteLLM.

        Returns:
            The LiteLLM text-completion response.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke(
            "text_completion",
            prompt=prompt,
            model=model,
            **kwargs,
        )

    async def embed(
        self,
        input: str | Sequence[str],
        *,
        model: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Create embeddings through ``litellm.aembedding``.

        The embedding model and embedding credentials are used even when
        ``model`` is passed. ``model`` is accepted so callers share the chat
        helper signature, and it is not forwarded.

        Args:
            input: One text or a sequence of texts.
            model: Unused. Kept so call sites can pass a model keyword.
            **kwargs: Provider parameters. ``api_key`` and ``api_base`` override
                the embedding credentials.

        Returns:
            The LiteLLM embedding response.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke(
            "embedding",
            input=input,
            model=self.embedding_model,
            api_key=kwargs.pop("api_key", self._embedding_api_key),
            api_base=kwargs.pop("api_base", self._embedding_api_base),
            **kwargs,
        )

    async def generate_image(self, prompt: str, *, model: str | None = None, **kwargs: Any) -> Any:
        """Generate an image through ``litellm.aimage_generation``.

        Args:
            prompt: Image description.
            model: Model id or bare model name. ``None`` uses the cheap model.
            **kwargs: Provider parameters forwarded to LiteLLM.

        Returns:
            The LiteLLM image-generation response.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke("image_generation", prompt=prompt, model=model, **kwargs)

    async def edit_image(self, *, model: str | None = None, **kwargs: Any) -> Any:
        """Edit an image through ``litellm.aimage_edit``.

        Args:
            model: Model id or bare model name. ``None`` uses the cheap model.
            **kwargs: Provider parameters, including the source image, forwarded
                to LiteLLM.

        Returns:
            The LiteLLM image-edit response.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke("image_edit", model=model, **kwargs)

    async def vary_image(self, *, model: str | None = None, **kwargs: Any) -> Any:
        """Create an image variation through ``litellm.aimage_variation``.

        Args:
            model: Model id or bare model name. ``None`` uses the cheap model.
            **kwargs: Provider parameters, including the source image, forwarded
                to LiteLLM.

        Returns:
            The LiteLLM image-variation response.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke("image_variation", model=model, **kwargs)

    async def transcribe(self, file: Any, *, model: str | None = None, **kwargs: Any) -> Any:
        """Transcribe audio through ``litellm.atranscription``.

        Args:
            file: Audio file object accepted by LiteLLM.
            model: Model id or bare model name. ``None`` uses the cheap model.
            **kwargs: Provider parameters forwarded to LiteLLM.

        Returns:
            The LiteLLM transcription response.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke("transcription", file=file, model=model, **kwargs)

    async def speech(
        self,
        input: str,
        voice: str,
        *,
        model: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Synthesize speech through ``litellm.aspeech``.

        Args:
            input: Text to speak.
            voice: Provider voice name.
            model: Model id or bare model name. ``None`` uses the cheap model.
            **kwargs: Provider parameters forwarded to LiteLLM.

        Returns:
            The LiteLLM speech response.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke(
            "speech",
            input=input,
            voice=voice,
            model=model,
            **kwargs,
        )

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        model: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Rerank documents through ``litellm.arerank``.

        Args:
            query: Query the documents are ranked against.
            documents: Document texts.
            model: Model id or bare model name. ``None`` uses the cheap model.
            **kwargs: Provider parameters forwarded to LiteLLM.

        Returns:
            The LiteLLM rerank response.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke(
            "rerank",
            query=query,
            documents=list(documents),
            model=model,
            **kwargs,
        )

    async def moderate(self, input: str | Sequence[str], *, model: str | None = None, **kwargs: Any) -> Any:
        """Classify text through ``litellm.amoderation``.

        Args:
            input: One text or a sequence of texts.
            model: Model id or bare model name. ``None`` uses the cheap model.
            **kwargs: Provider parameters forwarded to LiteLLM.

        Returns:
            The LiteLLM moderation response.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke("moderation", input=input, model=model, **kwargs)

    async def responses(self, *, model: str | None = None, **kwargs: Any) -> Any:
        """Call the OpenAI Responses API through ``litellm.aresponses``.

        Args:
            model: Model id or bare model name. ``None`` uses the cheap model.
            **kwargs: Provider parameters forwarded to LiteLLM.

        Returns:
            The LiteLLM responses-API result.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        return await self.invoke("responses", model=model, **kwargs)

    # ------------------------------------------------------------------
    # LightRAG SDK adapters (plain str / ndarray return types)
    # ------------------------------------------------------------------

    async def complete_prompt(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
        history_messages: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str | AsyncIterator[str]:
        """Run a LightRAG-compatible chat call and return plain text.

        Drops LightRAG-only keyword arguments, asks for JSON when the call is
        a keyword or entity extraction, and records response time and token
        usage for a non-streaming result.

        Args:
            prompt: User prompt.
            model: Model id or bare model name. ``None`` uses the cheap model.
            system_prompt: Optional system message.
            history_messages: Earlier messages placed before the user prompt.
            **kwargs: LightRAG and LiteLLM parameters. ``stream`` selects a
                text iterator. ``enable_cot`` includes reasoning text when the
                visible content is empty.

        Returns:
            The completion text, or an async iterator of text chunks when
            ``stream`` is set.

        Raises:
            LLMServiceError: If the completion fails after retries.
        """
        enable_cot = bool(kwargs.get("enable_cot", False))
        call_kwargs = self._normalize_lightrag_completion_kwargs(kwargs)
        stream = bool(call_kwargs.get("stream"))

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(dict(item) for item in history_messages)
        messages.append({"role": "user", "content": prompt})

        response = await self.complete(messages=messages, model=model, **call_kwargs)
        if stream:
            return self._iter_completion_text(response, enable_cot=enable_cot)
        note_reported_llm_seconds(response)
        note_token_usage(response)
        return self._extract_completion_text(response, enable_cot=enable_cot)

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        embedding_dim: int | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Embed texts and return a float32 array for the LightRAG SDK.

        LightRAG-only keyword arguments are dropped. ``embedding_dim`` is
        forwarded as ``dimensions`` when the caller asks for a specific size.

        Args:
            texts: Texts to embed.
            embedding_dim: Requested vector length. ``None`` lets the provider
                choose. Also used as the width of an empty result.
            **kwargs: Extra embedding parameters. Known LightRAG-only keys are
                removed before the call.

        Returns:
            A float32 array of shape ``(len(texts), dimensions)``. An empty
            provider response becomes a zero-width or ``embedding_dim``-wide
            array with no rows.

        Raises:
            LLMServiceError: If the embedding call fails after retries.
        """
        call_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in _LIGHTRAG_EMBED_DROP
        }
        if embedding_dim is not None:
            call_kwargs.setdefault("dimensions", embedding_dim)

        response = await self.embed(list(texts), **call_kwargs)
        vectors = _embedding_vectors(response)
        if not vectors:
            return np.zeros((0, embedding_dim or 0), dtype=np.float32)
        return np.array(vectors, dtype=np.float32)

    def as_lightrag_llm_func(self) -> Callable[..., Awaitable[Any]]:
        """Return an ``llm_model_func`` suitable for the LightRAG SDK.

        Returns:
            An async function with LightRAG's ``(prompt, system_prompt,
            history_messages, **kwargs)`` signature. It always calls the cheap
            model through ``complete_prompt``.
        """

        async def llm_model_func(
            prompt: str,
            system_prompt: str | None = None,
            history_messages: list | None = None,
            **kwargs: Any,
        ) -> Any:
            """Call the cheap model with LightRAG's completion signature.

            Args:
                prompt: User prompt.
                system_prompt: Optional system message.
                history_messages: Earlier messages.
                **kwargs: LightRAG and LiteLLM parameters.

            Returns:
                Completion text, or a text stream when ``stream`` is set.

            Raises:
                LLMServiceError: If the completion fails after retries.
            """
            return await self.complete_prompt(
                prompt,
                model=self.model_cheap,
                system_prompt=system_prompt,
                history_messages=history_messages,
                **kwargs,
            )

        return llm_model_func

    def as_lightrag_embedding_func(
        self,
        *,
        embedding_dim: int,
        max_token_size: int | None = None,
        model_name: str | None = None,
        send_dimensions: bool = False,
    ) -> Any:
        """Return an ``EmbeddingFunc`` suitable for the LightRAG SDK.

        Args:
            embedding_dim: Vector length stored on the LightRAG embedding func.
            max_token_size: Maximum tokens LightRAG will send per text.
            model_name: Unused. The configured embedding model name is stored
                on the returned func.
            send_dimensions: When ``True``, a caller-supplied ``embedding_dim``
                keyword is forwarded to the provider as ``dimensions``.

        Returns:
            A LightRAG ``EmbeddingFunc`` whose callable embeds through this
            service.

        Raises:
            LLMServiceError: If ``lightrag-hku`` is not installed.
        """
        try:
            from lightrag.utils import EmbeddingFunc
        except ImportError as exc:
            raise LLMServiceError(
                "lightrag-hku is required to build a LightRAG embedding func."
            ) from exc

        async def _embed(texts: list[str], **kwargs: Any) -> np.ndarray:
            """Embed texts for the LightRAG embedding function.

            Args:
                texts: Texts to embed.
                **kwargs: Extra embedding parameters. ``embedding_dim`` is
                    forwarded only when ``send_dimensions`` is set.

            Returns:
                A float32 array of embedding vectors.

            Raises:
                LLMServiceError: If the embedding call fails after retries.
            """
            dim = kwargs.pop("embedding_dim", None)
            return await self.embed_texts(
                texts,
                embedding_dim=dim if send_dimensions else None,
                **kwargs,
            )

        return EmbeddingFunc(
            embedding_dim=embedding_dim,
            max_token_size=max_token_size,
            func=_embed,
            model_name=self._embedding_model,
            send_dimensions=send_dimensions,
        )

    async def invoke(self, operation: str, /, **kwargs: Any) -> Any:
        """Dispatch any supported LLM request by operation name.

        ``operation`` may be a friendly alias (``completion``, ``embedding``,
        and the other names in ``_OPERATION_ALIASES``) or a raw LiteLLM async
        attribute (``acompletion``, ``aembedding``, and so on). Extra kwargs
        are prepared, then forwarded so callers can send provider-specific
        parameters LiteLLM accepts.

        Args:
            operation: Friendly alias or LiteLLM callable name.
            **kwargs: Arguments for that LiteLLM callable. Model, credentials,
                timeout, and retry settings are filled in when omitted.

        Returns:
            The LiteLLM result for the operation.

        Raises:
            LLMServiceError: If the operation name is unknown, LiteLLM is not
                installed, or the call fails after retries.
        """
        litellm = self._litellm_mod()
        attr_name = _OPERATION_ALIASES.get(operation.strip().lower(), operation.strip())
        fn = getattr(litellm, attr_name, None)
        if fn is None or not callable(fn):
            # Some APIs live on submodules (e.g. aresponses).
            fn = self._resolve_litellm_callable(litellm, attr_name)
        if fn is None:
            supported = ", ".join(sorted(set(_OPERATION_ALIASES)))
            raise LLMServiceError(
                f"Unknown LLM operation {operation!r}. "
                f"Use one of: {supported}, or any litellm async callable name.",
                operation=operation,
            )

        call_kwargs = self._prepare_kwargs(attr_name, kwargs)
        return await self._execute(attr_name, fn, call_kwargs)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _normalize_lightrag_completion_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Remove LightRAG-only completion arguments and set JSON mode.

        Keyword extraction and entity extraction request a JSON object when
        the caller did not already set ``response_format``. ``enable_cot`` is
        removed because this service handles it after the response returns.

        Args:
            kwargs: Raw keyword arguments from a LightRAG LLM call.

        Returns:
            Arguments safe to forward to LiteLLM.
        """
        prepared = dict(kwargs)
        keyword_extraction = bool(prepared.pop("keyword_extraction", False))
        entity_extraction = bool(prepared.pop("entity_extraction", False))
        prepared.pop("enable_cot", None)

        for key in list(prepared):
            if key in _LIGHTRAG_COMPLETION_DROP:
                prepared.pop(key, None)

        if (
            (keyword_extraction or entity_extraction)
            and prepared.get("response_format") is None
        ):
            prepared["response_format"] = {"type": "json_object"}

        return prepared

    def _extract_completion_text(self, response: Any, *, enable_cot: bool) -> str:
        """Read the assistant text from a completion response.

        Args:
            response: A string or a LiteLLM completion. A response with no
                choices is stringified.
            enable_cot: When ``True`` and the visible content is empty, reasoning
                text is wrapped in ``<think>`` tags.

        Returns:
            The assistant text. A ``length`` finish reason is returned as
            LightRAG's ``TruncatedResponse`` when that type can be imported.
        """
        if isinstance(response, str):
            return response

        choices = getattr(response, "choices", None) or []
        if not choices:
            return str(response)

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None) if message is not None else None
        reasoning = ""
        if message is not None:
            reasoning = getattr(message, "reasoning_content", None) or ""

        text = content or ""
        if enable_cot and reasoning and reasoning.strip() and not text.strip():
            text = f"<think>{reasoning}</think>"

        finish_reason = getattr(choices[0], "finish_reason", None)
        if finish_reason == "length" and text:
            try:
                from lightrag.utils import TruncatedResponse

                return TruncatedResponse(text)
            except Exception:
                return text
        return text

    async def _iter_completion_text(
        self,
        response: Any,
        *,
        enable_cot: bool,
    ) -> AsyncIterator[str]:
        """Yield text chunks from a streaming completion.

        Args:
            response: Async iterable of LiteLLM completion chunks.
            enable_cot: When ``True``, reasoning deltas are wrapped in one
                ``<think>`` span before the following content.

        Yields:
            Text chunks in arrival order. Chunks without choices are skipped.
        """
        cot_opened = False
        async for chunk in response:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue
            reasoning = getattr(delta, "reasoning_content", None) or ""
            content = getattr(delta, "content", None) or ""
            if enable_cot and reasoning:
                if not cot_opened:
                    cot_opened = True
                    yield f"<think>{reasoning}"
                else:
                    yield reasoning
            if content:
                if cot_opened:
                    cot_opened = False
                    yield f"</think>{content}"
                else:
                    yield content
        if cot_opened:
            yield "</think>"

    def _resolve_litellm_callable(self, litellm: Any, attr_name: str) -> Any | None:
        """Find a LiteLLM callable that is not a top-level attribute.

        Responses and image helpers are imported from their submodules when
        the requested name matches. Import failures are ignored so an older
        LiteLLM build can still expose the attribute on the package.

        Args:
            litellm: Imported LiteLLM module.
            attr_name: Callable name, such as ``aresponses`` or ``aimage_edit``.

        Returns:
            A callable, or ``None`` when neither a submodule nor the package
            attribute provides one.
        """
        candidates: list[Any] = []
        if attr_name in {"aresponses", "responses"}:
            try:
                from litellm.responses.main import aresponses

                candidates.append(aresponses)
            except Exception:
                pass
        if attr_name in {"aimage_edit", "image_edit"}:
            try:
                from litellm.images.main import aimage_edit

                candidates.append(aimage_edit)
            except Exception:
                pass
        if attr_name in {"aimage_variation", "image_variation"}:
            try:
                from litellm.images.main import aimage_variation

                candidates.append(aimage_variation)
            except Exception:
                pass
        if attr_name in {"aimage_generation", "image_generation"}:
            try:
                from litellm.images.main import aimage_generation

                candidates.append(aimage_generation)
            except Exception:
                pass
        for candidate in candidates:
            if callable(candidate):
                return candidate
        return getattr(litellm, attr_name, None)

    def _prepare_kwargs(self, operation: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Fill model, credentials, timeout, and tracing for one LiteLLM call.

        A missing model becomes the embedding model for ``aembedding`` and the
        cheap chat model otherwise. A bare model name receives its provider
        prefix. LiteLLM's own retry counters are set to zero because this
        service owns the retry loop. A high-end model is rewritten to the
        configured high-end id and, for Gemini, receives the Gemini key, host,
        and timeout. Cheap and mid-tier Gemini calls set ``thinking_level`` to
        ``low``. Gemini chat calls then pass through ``gemini_chat_api_base``.

        Args:
            operation: Resolved LiteLLM attribute name, such as ``acompletion``.
            kwargs: Caller arguments.

        Returns:
            The arguments that will be passed to LiteLLM.
        """
        prepared = dict(kwargs)

        if "model" not in prepared or prepared["model"] is None:
            if operation == "aembedding":
                prepared["model"] = self.embedding_model
            else:
                prepared["model"] = self.model_cheap
        elif isinstance(prepared["model"], str) and "/" not in prepared["model"]:
            binding = (
                self._embedding_binding if operation == "aembedding" else self._binding
            )
            prepared["model"] = resolve_litellm_model(binding, prepared["model"])

        prepared.setdefault("timeout", self._timeout)
        prepared.setdefault("drop_params", self._drop_params)

        # Avoid double-retry: we own the tenacity loop below.
        prepared["num_retries"] = 0
        prepared["max_retries"] = 0

        if "api_key" not in prepared:
            if operation == "aembedding":
                prepared["api_key"] = self._embedding_api_key
            else:
                prepared["api_key"] = self._api_key
        if prepared.get("api_key") is None:
            prepared.pop("api_key", None)

        if "api_base" not in prepared and "base_url" not in prepared:
            base = (
                self._embedding_api_base
                if operation == "aembedding"
                else self._api_base
            )
            if base:
                prepared["api_base"] = base

        if self._is_high_end_model(prepared.get("model")):
            prepared["model"] = self.model_high_end
            if self._high_end_api_key:
                prepared["api_key"] = self._high_end_api_key
            if self._high_end_api_base:
                prepared["api_base"] = self._high_end_api_base
            prepared["timeout"] = self._high_end_timeout
            if self._gemini_high_end:
                prepared.pop("api_version", None)
        elif (
            self._uses_cheap_or_mid_tier(prepared.get("model"))
            and isinstance(prepared.get("model"), str)
            and str(prepared.get("model")).startswith("gemini/")
        ):
            # LiteLLM maps reasoning_effort="low" to Gemini thinkingLevel "low".
            # thinking_level is set as well so the call carries the requested parameter.
            prepared["thinking_level"] = "low"

        model_name = prepared.get("model")
        if (
            operation != "aembedding"
            and isinstance(model_name, str)
            and model_name.startswith("gemini/")
        ):
            prepared["api_base"] = gemini_chat_api_base(prepared.get("api_base"))

        if self._api_version and "api_version" not in prepared:
            prepared["api_version"] = self._api_version

        apply_call_tracing(prepared)
        return prepared

    def _is_high_end_model(self, model: object) -> bool:
        """Report whether a model id is this service's high-end model.

        Args:
            model: Model id or bare name. Non-strings are not high-end.

        Returns:
            ``True`` when ``model`` matches the configured high-end name or its
            prefixed LiteLLM id.
        """
        if not isinstance(model, str):
            return False
        cleaned = model.strip()
        return cleaned == self._model_high_end or cleaned == self.model_high_end

    def _uses_cheap_or_mid_tier(self, model: object) -> bool:
        """Report whether a model id is the cheap or mid-tier model.

        Args:
            model: Model id or bare name. Non-strings do not match.

        Returns:
            ``True`` when ``model`` matches either configured name or its
            prefixed LiteLLM id.
        """
        if not isinstance(model, str):
            return False
        cleaned = model.strip()
        return cleaned in {
            self._model_cheap,
            self._model_mid_tier,
            self.model_cheap,
            self.model_mid_tier,
        }

    def _high_end_limiter(self) -> asyncio.Semaphore:
        """Return the semaphore that limits concurrent high-end calls.

        Returns:
            A semaphore created on first use. Its size is the configured
            high-end concurrency, and at least one.
        """
        if self._high_end_slots is None:
            self._high_end_slots = asyncio.Semaphore(max(1, self._high_end_max_async))
        return self._high_end_slots

    async def _execute(
        self,
        operation: str,
        fn: Callable[..., Any],
        kwargs: dict[str, Any],
    ) -> Any:
        """Run one prepared call, limiting concurrency for high-end models.

        Args:
            operation: LiteLLM operation name, used in error messages.
            fn: LiteLLM callable.
            kwargs: Arguments already prepared by ``_prepare_kwargs``.

        Returns:
            The LiteLLM result.

        Raises:
            LLMServiceError: If the call fails after retries.
        """
        if self._is_high_end_model(kwargs.get("model")):
            async with self._high_end_limiter():
                return await self._execute_attempt(operation, fn, kwargs)
        return await self._execute_attempt(operation, fn, kwargs)

    async def _execute_attempt(
        self,
        operation: str,
        fn: Callable[..., Any],
        kwargs: dict[str, Any],
    ) -> Any:
        """Call LiteLLM with this service's retry policy.

        Exponential backoff waits between ``retry_min_wait`` and
        ``retry_max_wait``. Constant retry waits zero seconds. Only exceptions
        accepted by ``_is_retryable`` are retried. ``LLMServiceError`` is not
        wrapped again.

        Args:
            operation: LiteLLM operation name, used in error messages.
            fn: LiteLLM callable. Both async and sync callables are awaited
                when they return an awaitable.
            kwargs: Arguments for ``fn``.

        Returns:
            The LiteLLM result.

        Raises:
            LLMServiceError: If every attempt fails, or the retry loop ends
                without a result.
        """
        attempts = max(1, self._num_retries)

        if self._retry_strategy == "exponential_backoff_retry":
            wait = tenacity.wait_exponential(
                multiplier=max(self._retry_min_wait, 0.1),
                min=self._retry_min_wait,
                max=max(self._retry_max_wait, self._retry_min_wait),
            )
        else:
            wait = tenacity.wait_fixed(0)

        retryer = tenacity.AsyncRetrying(
            stop=tenacity.stop_after_attempt(attempts),
            wait=wait,
            retry=tenacity.retry_if_exception(_is_retryable),
            reraise=True,
            before_sleep=self._log_retry,
        )

        try:
            async for attempt in retryer:
                with attempt:
                    result = fn(**kwargs)
                    if isinstance(result, Awaitable):
                        return await result
                    return result
        except LLMServiceError:
            raise
        except Exception as exc:
            raise LLMServiceError(
                f"LLM {operation} failed after {attempts} attempt(s): {exc}",
                status_code=_status_code(exc),
                operation=operation,
                retryable=_is_retryable(exc),
            ) from exc

        raise LLMServiceError(
            f"LLM {operation} failed with no result",
            operation=operation,
        )

    def _log_retry(self, retry_state: tenacity.RetryCallState) -> None:
        """Log one retry before tenacity sleeps.

        Args:
            retry_state: Tenacity state for the attempt that just failed.
        """
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        logger.warning(
            "Retrying LLM call",
            attempt=retry_state.attempt_number,
            max_attempts=max(1, self._num_retries),
            error_type=type(exc).__name__ if exc else "unknown",
            error=str(exc) if exc else None,
        )


_llm_service: LLMService | None = None


async def get_llm_service(config: LightRAGConfig | None = None) -> LLMService:
    """Return a process-wide LLM service, creating it on first use.

    Args:
        config: Settings for the first instance. Later calls ignore this
            argument and return the cached service. ``None`` loads the
            process configuration.

    Returns:
        The cached ``LLMService``.
    """
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService(config or await get_config())
    return _llm_service
