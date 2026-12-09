"""LightRAG configuration loaded from environment variables / `.env` files."""

from __future__ import annotations

import os
from io import StringIO
from pathlib import Path
from typing import Literal

import aiofiles
import aiofiles.ospath
from dotenv import dotenv_values
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from lightrag_wrapper.models import QueryMode

LightRAGMode = Literal["embedded", "server"]
AppEnv = Literal["dev", "prod"]
LLMProfile = Literal["openai", "gemini"]
SUPPORTED_EMBEDDED_BINDINGS = frozenset({"openai", "azure_openai", "ollama", "anthropic"})
SUPPORTED_APP_ENVS = frozenset({"dev", "prod"})
SUPPORTED_LLM_PROFILES = frozenset({"openai", "gemini"})
# Settings a profile overlay owns. Cleared before a selected profile is loaded so
# values already in the process cannot outrank that overlay.
LLM_PROFILE_ENV_KEYS = (
    "LIGHTRAG_MODE",
    "LLM_BINDING",
    "LLM_BINDING_HOST",
    "LLM_BINDING_API_KEY",
    "LLM_MODEL",
    "LLM_MODEL_CHEAP",
    "LLM_MODEL_MID_TIER",
    "LLM_MODEL_HIGH_END",
    "LLM_TIMEOUT",
    "MAX_ASYNC_LLM",
    "OPENAI_LLM_REASONING_EFFORT",
    "GEMINI_LLM_BINDING",
    "GEMINI_LLM_BINDING_HOST",
    "GEMINI_LLM_BINDING_API_KEY",
    "GEMINI_LLM_MODEL_HIGH_END",
    "GEMINI_LLM_TIMEOUT",
    "GEMINI_MAX_ASYNC_LLM",
    "GEMINI_LLM_THINKING_CONFIG",
)


def resolve_llm_profile(profile: str | None = None) -> LLMProfile:
    """Resolve the active LLM profile name.

    Args:
        profile: Explicit profile. When omitted, ``LLM_PROFILE`` is read from
            the process environment, then ``openai`` is used.

    Returns:
        ``openai`` or ``gemini``.

    Raises:
        ValueError: If the value is not one of the supported profiles.
    """
    value = (profile if profile is not None else os.getenv("LLM_PROFILE") or "openai").strip().lower()
    if value not in SUPPORTED_LLM_PROFILES:
        raise ValueError(
            f"LLM_PROFILE={value!r} is not supported. "
            f"Use one of {sorted(SUPPORTED_LLM_PROFILES)}."
        )
    return value  # type: ignore[return-value]


def resolve_app_env(app_env: str | None = None) -> AppEnv:
    """Resolve the application environment name.

    Args:
        app_env: Explicit environment. When omitted, ``APP_ENV`` is read from
            the process environment, then ``dev`` is used.

    Returns:
        ``dev`` or ``prod``. An unknown value is treated as ``dev``.
    """
    value = (app_env or os.getenv("APP_ENV") or "dev").strip().lower()
    if value not in SUPPORTED_APP_ENVS:
        return "dev"
    return value  # type: ignore[return-value]


async def resolve_env_files(
    app_env: str | None = None,
    *,
    stack_file: str | Path | None = None,
    wrapper_file: str | Path | None = None,
    lightrag_file: str | Path | None = None,
) -> tuple[str, ...]:
    """Locate env files for the active ``APP_ENV``.

    Files are returned in override order: client credentials (Postgres, Neo4j,
    Milvus), then LightRAG, then the wrapper, then the selected LLM profile
    overlays. Later files override earlier ones. Missing files are skipped so
    process environment and Compose injection still work. MinIO is not loaded.

    Args:
        app_env: Environment name used to choose the default file paths.
        stack_file: Directory or file of shared data-service credentials.
        wrapper_file: Wrapper env file. Also the source of ``LLM_PROFILE``
            when the process environment does not set it.
        lightrag_file: LightRAG server and storage env file.

    Returns:
        Existing env-file paths, including profile overlays that exist on disk.
    """
    env_name = resolve_app_env(app_env)
    stack = Path(
        stack_file
        or os.getenv("STACK_ENV_FILE")
        or Path("env") / "stack" / env_name
    )
    lightrag = Path(
        lightrag_file
        or os.getenv("LIGHTRAG_ENV_FILE")
        or Path("env") / "lightrag-config" / f".env.{env_name}"
    )
    wrapper = Path(
        wrapper_file
        or os.getenv("WRAPPER_ENV_FILE")
        or Path("env") / "wrapper" / f".env.{env_name}"
    )
    files: list[str] = []
    for path in (*_stack_paths(stack), lightrag, wrapper):
        if await aiofiles.ospath.isfile(path):
            files.append(str(path))
    profile = await _selected_llm_profile(wrapper)
    for path in (lightrag, wrapper):
        overlay = _profile_overlay(path, profile)
        if await aiofiles.ospath.isfile(overlay):
            files.append(str(overlay))
    return tuple(files)


def _profile_overlay(base: Path, profile: str) -> Path:
    """Build the profile-specific env path beside a base env file.

    Args:
        base: Base env path, such as ``.env.dev``.
        profile: Profile suffix, such as ``gemini``.

    Returns:
        The overlay path. ``.env.dev`` plus ``gemini`` is ``.env.dev.gemini``.
    """
    return Path(f"{base}.{profile}")


def _is_llm_profile_file(path: str) -> bool:
    """Report whether a path is an OpenAI or Gemini profile overlay.

    Args:
        path: Env-file path.

    Returns:
        ``True`` when the file name ends in ``.openai`` or ``.gemini``.
    """
    return Path(path).name.endswith(".openai") or Path(path).name.endswith(".gemini")


async def _selected_llm_profile(wrapper_file: Path) -> LLMProfile:
    """Choose the LLM profile that later overlay files should follow.

    Process ``LLM_PROFILE`` wins. Otherwise the value is read from the wrapper
    base file.

    Args:
        wrapper_file: Wrapper env file that may contain ``LLM_PROFILE``.

    Returns:
        The resolved ``openai`` or ``gemini`` profile.

    Raises:
        ValueError: If the selected profile name is not supported.
    """
    selected = os.getenv("LLM_PROFILE")
    if not selected and await aiofiles.ospath.isfile(wrapper_file):
        selected = (await _load_dotenv_file(wrapper_file)).get("LLM_PROFILE")
    return resolve_llm_profile(selected)


# Clients talk to Postgres, Neo4j, and Milvus. MinIO is only the Milvus object store.
_CLIENT_STACK_FILES = ("postgres.env", "neo4j.env", "milvus.env")


def _stack_paths(stack: Path) -> tuple[Path, ...]:
    """Return the credential files the LightRAG client needs.

    Args:
        stack: A directory of stack env files, or one env file.

    Returns:
        Postgres, Neo4j, and Milvus paths when ``stack`` is a directory.
        ``minio.env`` is excluded. A file path is returned unchanged.
    """
    if stack.is_dir():
        return tuple(stack / name for name in _CLIENT_STACK_FILES)
    return (stack,)


async def _load_dotenv_file(path: str | Path) -> dict[str, str]:
    """Read one dotenv file into a string map.

    Args:
        path: Env file to parse. The file is assumed to exist.

    Returns:
        Keys mapped to their values. Blank keys and unset values are dropped.
    """
    async with aiofiles.open(path, encoding="utf-8") as handle:
        text = await handle.read()
    parsed = dotenv_values(stream=StringIO(text))
    return {
        key: value
        for key, value in parsed.items()
        if key and value is not None
    }


async def _apply_dotenv_files(files: tuple[str, ...], *, override: bool = False) -> None:
    """Copy dotenv values into the process environment.

    Args:
        files: Env files to read, in override order. Missing files are skipped.
        override: When ``True``, values replace keys already in the process.
            When ``False``, existing process values are left in place.
    """
    values: dict[str, str] = {}
    for file in files:
        if not await aiofiles.ospath.isfile(file):
            continue
        values.update(await _load_dotenv_file(file))
    for key, value in values.items():
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)


class LightRAGConfig(BaseSettings):
    """Holds wrapper and LightRAG settings loaded from the environment.

    ``env/stack/{dev|prod}/*.env`` holds credentials shared with the data
    services. ``env/lightrag-config/.env.{dev|prod}`` holds embedding, storage
    endpoints, and server process settings. ``env/wrapper/.env.{dev|prod}``
    holds wrapper process settings and ``LLM_PROFILE``. The matching
    ``.openai`` or ``.gemini`` overlay replaces the LLM settings. ``APP_ENV``
    selects dev or prod.

    Attributes:
        app_env: ``dev`` or ``prod``.
        llm_profile: ``openai`` or ``gemini``.
        lightrag_mode: ``embedded`` for the in-process SDK, or ``server`` for HTTP.
        lightrag_server_url: Base URL of a standalone LightRAG server.
        lightrag_api_key: Value sent as ``X-API-Key`` in server mode.
        lightrag_server_timeout: HTTP timeout in seconds for server calls.
        lightrag_ingest_wait: Whether server ingest waits for indexing to finish.
        lightrag_ingest_timeout: Seconds to wait for server ingest to finish.
        lightrag_query_mode: Query mode used when the caller does not choose one.
        app_host: Bind address of the wrapper HTTP app.
        app_port: Bind port of the wrapper HTTP app.
        log_level: Logging level name, such as ``INFO``.
        wrapper_upload_dir: Directory where multipart uploads are staged.
        save_dag_visual: Whether each query DAG is written as a PNG.
        dag_visual_dir: Directory for saved query DAG images.
        working_dir: LightRAG working directory in embedded mode.
        workspace: Optional LightRAG workspace name.
        input_dir: LightRAG document input directory, not the upload staging dir.
        llm_binding: Provider name for cheap and mid-tier chat models.
        llm_binding_host: API base URL for ``llm_binding``.
        llm_binding_api_key: API key for ``llm_binding``.
        llm_model_cheap: Model used for routing, rewriting, and cheap completions.
        llm_model_mid_tier: Mid-tier chat model name.
        llm_model_high_end: High-end chat model name for the active profile.
        llm_timeout: Timeout in seconds for non-Gemini LLM calls.
        max_async_llm: Concurrent non-Gemini LLM calls.
        gemini_llm_binding: Provider name used for Gemini high-end calls.
        gemini_llm_binding_host: API base URL for Gemini high-end calls.
        gemini_llm_binding_api_key: API key for Gemini high-end calls.
        gemini_llm_model_high_end: Gemini model that replaces ``llm_model_high_end``.
        gemini_llm_timeout: Timeout in seconds for Gemini high-end calls.
        gemini_max_async_llm: Concurrent Gemini high-end calls.
        azure_openai_api_version: Azure OpenAI API version, when that binding is used.
        llm_num_retries: Attempts for each LiteLLM call, including the first.
        llm_retry_strategy: ``exponential_backoff_retry`` or ``constant_retry``.
        llm_retry_min_wait: Minimum backoff wait in seconds.
        llm_retry_max_wait: Maximum backoff wait in seconds.
        llm_drop_params: Whether unsupported OpenAI parameters are dropped.
        embedding_binding: Provider name for embeddings.
        embedding_binding_host: API base URL for embeddings.
        embedding_binding_api_key: API key for embeddings.
        embedding_model: Embedding model name.
        embedding_dim: Embedding vector length.
        embedding_token_limit: Maximum tokens per embedding input.
        embedding_batch_num: Texts sent in one embedding batch.
        embedding_func_max_async: Concurrent embedding calls.
        lightrag_kv_storage: LightRAG key-value storage class name.
        lightrag_vector_storage: LightRAG vector storage class name.
        lightrag_graph_storage: LightRAG graph storage class name.
        lightrag_doc_status_storage: LightRAG document-status storage class name.
        postgres_host: Postgres host used by LightRAG storage.
        postgres_port: Postgres port.
        postgres_user: Postgres user.
        postgres_password: Postgres password.
        postgres_database: Postgres database name.
        postgres_max_connections: Postgres connection-pool size.
        neo4j_uri: Neo4j bolt URI.
        neo4j_username: Neo4j user.
        neo4j_password: Neo4j password.
        neo4j_database: Neo4j database name.
        milvus_uri: Milvus endpoint.
        milvus_db_name: Milvus database name.
        milvus_device: Milvus device, such as ``cpu``.
        milvus_user: Milvus user. LightRAG reads this as ``MILVUS_USER``.
        milvus_password: Milvus password. LightRAG reads this as ``MILVUS_PASSWORD``.
        max_parallel_insert: Parallel document inserts inside LightRAG.
        chunk_token_size: Target chunk size in tokens.
        chunk_overlap_token_size: Overlap between adjacent chunks, in tokens.
        summary_language: Language passed to LightRAG as an addon parameter.
        enable_llm_cache: Whether LightRAG may cache LLM responses.
        langfuse_tracing_enabled: Whether LiteLLM and LangGraph send Langfuse traces.
        enable_rerank: Passed to LightRAG ``QueryParam.enable_rerank``.
        top_k: Entity and relation candidates kept for a query.
        chunk_top_k: Chunks kept for a query.
        max_entity_tokens: Token budget for retrieved entities.
        max_relation_tokens: Token budget for retrieved relations.
        max_total_tokens: Total token budget for one LightRAG query context.

    Instances are built by Pydantic from the process environment. Use
    ``from_env`` to load the split env files first. Unknown environment keys
    are ignored, and names are matched without case sensitivity.
    """

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    app_env: AppEnv = "dev"
    llm_profile: LLMProfile = "openai"

    # --- Adapter routing ---
    lightrag_mode: LightRAGMode = Field(
        default="embedded",
        description="Which backend to use: embedded SDK or HTTP server.",
    )
    lightrag_server_url: str = Field(
        default="http://127.0.0.1:9621",
        description="Base URL of a standalone LightRAG server (server mode).",
    )
    lightrag_api_key: str | None = Field(
        default=None,
        description="Sent as X-API-Key when calling the LightRAG server.",
    )
    lightrag_server_timeout: float = Field(
        default=120.0,
        ge=1,
        description="HTTP timeout in seconds for LightRAG server calls.",
    )
    lightrag_ingest_wait: bool = Field(
        default=True,
        description="Wait for server-side indexing to finish after ingest.",
    )
    lightrag_ingest_timeout: float = Field(
        default=600.0,
        ge=1,
        description="How long to wait for server ingest to reach a terminal state.",
    )
    lightrag_query_mode: QueryMode = Field(
        default=QueryMode.MIX,
        description="Default query mode when the caller does not specify one.",
    )

    # --- Wrapper HTTP app ---
    app_host: str = "0.0.0.0"
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    wrapper_upload_dir: str = Field(
        default="./data/wrapper/uploads",
        description="Where the wrapper API stages multipart uploads before ingest.",
    )
    save_dag_visual: bool = Field(
        default=False,
        description="Write a PNG of each query DAG when SAVE_DAG_VISUAL is true.",
    )
    dag_visual_dir: str = Field(
        default="./data/query_dags",
        description="Directory for saved query DAG images.",
    )

    # --- LightRAG working directories / isolation ---
    working_dir: str = "./data/embedded/rag_storage"
    workspace: str | None = None
    input_dir: str = Field(
        default="./data/embedded/inputs",
        description="LightRAG INPUT_DIR (document input), not wrapper upload staging.",
    )

    # --- LLM (LightRAG-native names) ---
    llm_binding: str = "openai"
    llm_binding_host: str | None = "https://api.openai.com/v1"
    llm_binding_api_key: str | None = None
    llm_model_cheap: str = "gpt-6-luna"
    llm_model_mid_tier: str = "gpt-6.1-terra"
    llm_model_high_end: str = "gpt-6.2-sol"
    llm_timeout: int = Field(default=240, ge=0)
    max_async_llm: int = Field(default=4, ge=1)

    # High-end calls use this Gemini model instead of LLM_MODEL_HIGH_END.
    gemini_llm_binding: str = "gemini"
    gemini_llm_binding_host: str | None = "https://generativelanguage.googleapis.com"
    gemini_llm_binding_api_key: str | None = None
    gemini_llm_model_high_end: str = "gemini-4-neon"
    gemini_llm_timeout: int = Field(default=480, ge=0)
    gemini_max_async_llm: int = Field(default=4, ge=1)
    azure_openai_api_version: str | None = None

    # --- LiteLLM service (retries / reliability) ---
    # LiteLLM exposes num_retries on completion/responses; other APIs are uneven.
    # LLMService applies a uniform tenacity policy (see llm/service.py).
    llm_num_retries: int = Field(
        default=5,
        ge=0,
        description="Attempts for each LiteLLM call (including the first).",
    )
    llm_retry_strategy: Literal[
        "exponential_backoff_retry", "constant_retry"
    ] = Field(
        default="exponential_backoff_retry",
        description="Backoff between retries for LLMService calls.",
    )
    llm_retry_min_wait: float = Field(
        default=1.0,
        ge=0,
        description="Minimum wait seconds for exponential backoff.",
    )
    llm_retry_max_wait: float = Field(
        default=10.0,
        ge=0,
        description="Maximum wait seconds for exponential backoff.",
    )
    llm_drop_params: bool = Field(
        default=True,
        description="Drop unsupported OpenAI params instead of raising.",
    )

    # --- Embedding (LightRAG-native names) ---
    embedding_binding: str = "openai"
    embedding_binding_host: str | None = "https://api.openai.com/v1"
    embedding_binding_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=1536, ge=1)
    embedding_token_limit: int = Field(default=8192, ge=1)
    embedding_batch_num: int = Field(default=32, ge=1)
    embedding_func_max_async: int = Field(default=8, ge=1)

    # --- Storage backends ---
    lightrag_kv_storage: str = "PGKVStorage"
    lightrag_vector_storage: str = "MilvusVectorDBStorage"
    lightrag_graph_storage: str = "Neo4JStorage"
    lightrag_doc_status_storage: str = "PGDocStatusStorage"

    postgres_host: str = "postgres"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_user: str = "rag"
    postgres_password: str | None = "rag"
    postgres_database: str = "rag"
    postgres_max_connections: int = Field(default=25, ge=1)

    neo4j_uri: str = "neo4j://neo4j:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str | None = "neo4j@lightrag"
    neo4j_database: str = "neo4j"

    milvus_uri: str = "http://milvus:19530"
    milvus_db_name: str = "lightrag"
    milvus_device: str = "cpu"
    milvus_user: str | None = Field(
        default=None,
        description="Milvus root user. LightRAG reads this as MILVUS_USER.",
    )
    milvus_password: str | None = Field(
        default=None,
        description="Milvus root password. LightRAG reads this as MILVUS_PASSWORD.",
    )

    # --- Indexing ---
    max_parallel_insert: int = Field(default=3, ge=1)
    chunk_token_size: int = Field(default=1200, ge=1)
    chunk_overlap_token_size: int = Field(default=100, ge=0)
    summary_language: str = "English"
    enable_llm_cache: bool = True

    langfuse_tracing_enabled: bool = Field(
        default=False,
        description=(
            "When LANGFUSE_TRACING_ENABLED is true, LiteLLM and LangGraph "
            "send traces to Langfuse. The Compose app service and the "
            "evaluation CLI both read this from the wrapper env file."
        ),
    )

    # --- Query defaults (also read by LightRAG QueryParam from env) ---
    enable_rerank: bool = Field(
        default=True,
        description="Passed to LightRAG QueryParam.enable_rerank. False skips the reranker.",
    )
    top_k: int = Field(default=40, ge=1)
    chunk_top_k: int = Field(default=20, ge=1)
    max_entity_tokens: int = Field(default=6000, ge=1)
    max_relation_tokens: int = Field(default=8000, ge=1)
    max_total_tokens: int = Field(default=30000, ge=1)

    @field_validator("app_env", "lightrag_mode", "llm_profile", mode="before")
    @classmethod
    def _normalize_mode(cls, value: object) -> object:
        """Lowercase and strip mode, environment, and profile strings.

        Args:
            value: Raw field value.

        Returns:
            The stripped lowercase string, or ``value`` unchanged when it is
            not a string.
        """
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("llm_binding", "embedding_binding", "gemini_llm_binding", mode="before")
    @classmethod
    def _normalize_binding(cls, value: object) -> object:
        """Normalize a provider binding name before validation.

        Args:
            value: Raw binding value.

        Returns:
            A lowercase binding. ``openai_compatible`` and ``openai-compatible``
            become ``openai``. Non-strings are returned unchanged.
        """
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"openai_compatible", "openai-compatible"}:
                return "openai"
            return normalized
        return value

    def require_embedded_bindings(self) -> None:
        """Reject settings the in-process SDK cannot run.

        Embedded mode only wires ``openai``, ``azure_openai``, ``ollama``, and
        ``anthropic``. Gemini stays on the LightRAG server.

        Raises:
            ValueError: If the profile is Gemini or a binding is unsupported.
        """
        if self.llm_profile == "gemini":
            raise ValueError(
                "LLM_PROFILE=gemini is not supported in embedded mode. "
                "Set LIGHTRAG_MODE=server and let the LightRAG server handle Gemini."
            )
        for kind, binding in (
            ("LLM_BINDING", self.llm_binding),
            ("EMBEDDING_BINDING", self.embedding_binding),
        ):
            if binding not in SUPPORTED_EMBEDDED_BINDINGS:
                raise ValueError(
                    f"{kind}={binding!r} is not supported in embedded mode. "
                    f"Use one of {sorted(SUPPORTED_EMBEDDED_BINDINGS)}, "
                    "or set LIGHTRAG_MODE=server and let LightRAG Server handle the provider."
                )

    @field_validator("lightrag_server_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        """Remove trailing slashes from the LightRAG server URL.

        Args:
            value: Raw server URL.

        Returns:
            The URL without trailing slashes.
        """
        return value.rstrip("/")

    @property
    def is_server_mode(self) -> bool:
        """Return whether this config talks to a standalone LightRAG server.

        Returns:
            ``True`` when ``lightrag_mode`` is ``server``.
        """
        return self.lightrag_mode == "server"

    @property
    def is_embedded_mode(self) -> bool:
        """Return whether this config uses the in-process LightRAG SDK.

        Returns:
            ``True`` when ``lightrag_mode`` is ``embedded``.
        """
        return self.lightrag_mode == "embedded"

    @property
    def resolved_embedding_api_key(self) -> str | None:
        """Return the API key embeddings should use.

        Returns:
            The embedding key when set, otherwise the LLM binding key.
        """
        return self.embedding_binding_api_key or self.llm_binding_api_key

    @classmethod
    async def from_env(
        cls,
        env_file: str | Path | tuple[str | Path, ...] | None = None,
        *,
        app_env: str | None = None,
    ) -> LightRAGConfig:
        """Build a config from the process environment and the split env files.

        Base files are applied without overriding existing process values.
        Profile overlay files are applied afterward and do override.

        Args:
            env_file: One path, a sequence of paths, or ``None`` to discover
                files with ``resolve_env_files``.
            app_env: Environment used when ``env_file`` is omitted.

        Returns:
            A validated configuration.
        """
        if env_file is None:
            files = await resolve_env_files(app_env)
        elif isinstance(env_file, (str, Path)):
            files = (str(env_file),)
        else:
            files = tuple(str(path) for path in env_file)
        base = tuple(path for path in files if not _is_llm_profile_file(path))
        overlays = tuple(path for path in files if _is_llm_profile_file(path))
        await _apply_dotenv_files(base)
        await _apply_dotenv_files(overlays, override=True)
        return cls()


_config: LightRAGConfig | None = None


async def get_config() -> LightRAGConfig:
    """Return the process-wide configuration, loading it on first use.

    Returns:
        The cached ``LightRAGConfig``. Later calls reuse the same instance
        until ``reset_config`` or ``apply_llm_profile`` clears it.
    """
    global _config
    if _config is None:
        _config = await LightRAGConfig.from_env()
    return _config


def reset_config() -> None:
    """Drop the cached config so the next load reads the current environment.

    This clears only the cached object. Environment variables already copied
    into the process stay until something else removes them.
    """
    global _config
    _config = None


def apply_llm_profile(profile: str) -> LLMProfile:
    """Select an LLM profile and drop LLM settings already in the process.

    The next ``get_config`` or ``from_env`` reads this profile's overlay.
    ``reset_config`` only clears the cached object, so the previous profile's
    variables are removed here.

    Args:
        profile: ``openai`` or ``gemini``.

    Returns:
        The profile that was selected.

    Raises:
        ValueError: If ``profile`` is not supported.
    """
    selected = resolve_llm_profile(profile)
    for key in LLM_PROFILE_ENV_KEYS:
        os.environ.pop(key, None)
    os.environ["LLM_PROFILE"] = selected
    reset_config()
    return selected
