"""Minimal HTTP API that exposes the LightRAG adapter."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiofiles
import aiofiles.os
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from lightrag_wrapper.adapter import LightRAGAdapter, create_adapter
from lightrag_wrapper.adapter._sources import unique_destination
from lightrag_wrapper.adapter._status import MAX_TRACK_IDS
from lightrag_wrapper.config import LightRAGConfig, get_config
from lightrag_wrapper.exceptions import LightRAGAdapterError
from lightrag_wrapper.log import configure_logging, get_logger
from lightrag_wrapper.llm import LLMService
from lightrag_wrapper.models import (
    IngestResult,
    QueryPlanNode,
    QueryResult,
    TrackStatusBatchResult,
)
from lightrag_wrapper.query_decomposer import QueryDecomposer
from lightrag_wrapper.query_decomposer.plan_cache import open_plan_cache
from lightrag_wrapper.query_executor import PlanExecutor
from lightrag_wrapper.query_rewriter import QueryRewriter, RewrittenQuery
from lightrag_wrapper.query_timing import QueryTiming, write_query_times
from lightrag_wrapper.router import QueryModeRouter

logger = get_logger(__name__)


class IngestTextRequest(BaseModel):
    """Body of ``POST /ingest``.

    Attributes:
        text: One document. Ignored when ``texts`` is set.
        texts: Documents to index together.
        source: Source label for ``text``.
        sources: Source labels aligned with ``texts``.
        wait: Whether to wait for indexing. ``None`` uses the adapter default.

    Provide ``text`` or ``texts``. An empty body is rejected by the route.
    """

    text: str | None = None
    texts: list[str] | None = None
    source: str | None = None
    sources: list[str] | None = None
    wait: bool | None = None


class QueryRequest(BaseModel):
    """Body of ``POST /query``.

    Attributes:
        query: User question. Must contain at least one character.
        conversation_history: Earlier turns, each with ``role`` and ``content``.
            ``None`` skips query rewriting.
    """

    query: str = Field(min_length=1)
    conversation_history: list[dict[str, str]] | None = None


class TrackStatusRequest(BaseModel):
    """Body of ``POST /ingest/status``.

    Attributes:
        track_ids: LightRAG track ids returned by ingest endpoints. At least
            one and at most ``MAX_TRACK_IDS`` values are accepted.
    """

    track_ids: list[str] = Field(
        min_length=1,
        max_length=MAX_TRACK_IDS,
        description="LightRAG track IDs returned by ingest endpoints.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the adapter and query pipeline, then close them on shutdown.

    Builds the plan cache, adapter, LLM clients, rewriter, router, decomposer,
    and executor, stores them on ``app.state``, and initializes the adapter
    before the application accepts traffic. The adapter and plan cache are
    closed after the application stops, even when startup fails later.

    Args:
        app: FastAPI application whose ``state`` receives the live services.

    Yields:
        Control to FastAPI for the lifetime of the process.
    """
    config = await get_config()
    configure_logging(config.log_level)
    plan_cache = await open_plan_cache(config)
    try:
        adapter = create_adapter(config)
        llm = LLMService(config)
        fast_llm = LLMService(config)
        rewriter = QueryRewriter(llm)
        router = QueryModeRouter(llm)
        decomposer = QueryDecomposer(
            llm,
            adapter,
            save_dag_visual=config.save_dag_visual,
            dag_visual_dir=config.dag_visual_dir,
            plan_cache=plan_cache,
        )
        executor = PlanExecutor(llm, adapter, router)
        logger.info(
            "Starting LightRAG adapter",
            mode=config.lightrag_mode,
            app_env=config.app_env,
        )
        await adapter.initialize()
        app.state.adapter = adapter
        app.state.config = config
        app.state.llm = llm
        app.state.query_rewriter = rewriter
        app.state.query_router = router
        app.state.query_decomposer = decomposer
        app.state.query_executor = executor
        try:
            yield
        finally:
            await adapter.aclose()
    finally:
        await plan_cache.aclose()


app = FastAPI(
    title="LightRAG Agentic Wrapper",
    description="Adapter API over embedded or standalone LightRAG.",
    lifespan=lifespan,
)


def get_adapter() -> LightRAGAdapter:
    """Return the adapter created during application startup.

    Returns:
        The live ``LightRAGAdapter`` stored on application state.
    """
    return app.state.adapter


def get_settings() -> LightRAGConfig:
    """Return the configuration created during application startup.

    Returns:
        The live ``LightRAGConfig`` stored on application state.
    """
    return app.state.config


def get_query_rewriter() -> QueryRewriter:
    """Return the rewriter created during application startup.

    Returns:
        The live ``QueryRewriter`` stored on application state.
    """
    return app.state.query_rewriter


def get_query_router() -> QueryModeRouter:
    """Return the mode router created during application startup.

    Returns:
        The live ``QueryModeRouter`` stored on application state.
    """
    return app.state.query_router


def get_query_decomposer() -> QueryDecomposer:
    """Return the decomposer created during application startup.

    Returns:
        The live ``QueryDecomposer`` stored on application state.
    """
    return app.state.query_decomposer


def get_query_executor() -> PlanExecutor:
    """Return the plan executor created during application startup.

    Returns:
        The live ``PlanExecutor`` stored on application state.
    """
    return app.state.query_executor


@app.get("/health")
async def health(
    adapter: LightRAGAdapter = Depends(get_adapter),
    config: LightRAGConfig = Depends(get_settings),
) -> dict[str, Any]:
    """Report that the process is up and which backend it is using.

    Args:
        adapter: Live LightRAG adapter.
        config: Live wrapper configuration.

    Returns:
        Status, mode, storage class names, and the adapter class name.
    """
    return {
        "status": "ok",
        "mode": config.lightrag_mode,
        "app_env": config.app_env,
        "query_mode": config.lightrag_query_mode.value,
        "server_url": config.lightrag_server_url if config.is_server_mode else None,
        "working_dir": config.working_dir if config.is_embedded_mode else None,
        "storage": {
            "kv": config.lightrag_kv_storage,
            "vector": config.lightrag_vector_storage,
            "graph": config.lightrag_graph_storage,
            "doc_status": config.lightrag_doc_status_storage,
        },
        "initialized": True,
        "backend": adapter.__class__.__name__,
    }


@app.post("/ingest", response_model=IngestResult)
async def ingest(
    body: IngestTextRequest,
    adapter: LightRAGAdapter = Depends(get_adapter),
) -> IngestResult:
    """Index one or more text documents.

    Args:
        body: Document text and optional source labels.
        adapter: Live LightRAG adapter.

    Returns:
        The ingest result from the adapter.

    Raises:
        HTTPException: 422 when no text is provided or the adapter rejects the
            input, and 502 (or the adapter status) when the backend call fails.
    """
    texts = body.texts or ([body.text] if body.text else None)
    if not texts:
        raise HTTPException(status_code=422, detail="Provide `text` or `texts`.")
    sources = body.sources
    if sources is None and body.source is not None:
        sources = [body.source]
    try:
        return await adapter.ingest_texts(texts, sources=sources, wait=body.wait)
    except LightRAGAdapterError as exc:
        raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/ingest/file", response_model=IngestResult)
async def ingest_file(
    files: list[UploadFile] | None = File(default=None),
    file: list[UploadFile] | None = File(default=None),
    wait: bool | None = Query(default=None),
    adapter: LightRAGAdapter = Depends(get_adapter),
    config: LightRAGConfig = Depends(get_settings),
) -> IngestResult:
    """Stage uploaded files and index them.

    Accepts repeated ``files`` parts and a legacy ``file`` part. Each upload
    is written under the wrapper upload directory with a non-colliding name,
    then passed to the adapter. Uploads are closed after the call.

    Args:
        files: Files posted as the ``files`` form field.
        file: Files posted as the ``file`` form field.
        wait: Whether to wait for indexing. ``None`` uses the adapter default.
        adapter: Live LightRAG adapter.
        config: Live configuration, used for the upload directory.

    Returns:
        The ingest result from the adapter.

    Raises:
        HTTPException: 422 when no file is posted or a path is rejected, and
            502 (or the adapter status) when the backend call fails.
    """
    uploads = list(files or []) + list(file or [])
    if not uploads:
        raise HTTPException(
            status_code=422,
            detail="Provide one or more files via the `files` form field.",
        )

    target_dir = Path(config.wrapper_upload_dir)
    await aiofiles.os.makedirs(target_dir, exist_ok=True)

    destinations: list[Path] = []
    names: list[str] = []
    try:
        for upload in uploads:
            filename = Path(upload.filename or "upload.bin").name or "upload.bin"
            destination = await unique_destination(target_dir, filename)
            async with aiofiles.open(destination, "wb") as handle:
                await handle.write(await upload.read())
            destinations.append(destination)
            names.append(destination.name)
        return await adapter.ingest_files(destinations, sources=names, wait=wait)
    except LightRAGAdapterError as exc:
        raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        for upload in uploads:
            await upload.close()


@app.post("/ingest/status", response_model=TrackStatusBatchResult)
async def ingest_status(
    body: TrackStatusRequest,
    adapter: LightRAGAdapter = Depends(get_adapter),
) -> TrackStatusBatchResult:
    """Return ingest status for each requested track id.

    Args:
        body: Track ids returned by an earlier ingest call.
        adapter: Live LightRAG adapter.

    Returns:
        One status row per track. An unknown track is reported as not found.

    Raises:
        HTTPException: 422 when the ids are rejected, and 502 (or the adapter
            status) when the backend call fails.
    """
    try:
        return await adapter.ingest_status(body.track_ids)
    except LightRAGAdapterError as exc:
        raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _ndjson(payload: dict) -> str:
    """Encode one streaming event as a single NDJSON line.

    Args:
        payload: JSON-serializable event.

    Returns:
        The event as one line ending in a newline.
    """
    return json.dumps(payload, ensure_ascii=False) + "\n"


async def _fallback_line(result: QueryResult) -> AsyncIterator[str]:
    """Yield one NDJSON line for a query that did not produce a plan.

    Args:
        result: Context-only retrieval used when decomposition fails.

    Yields:
        One line with an empty node id, the response, and its references.
    """
    yield _ndjson(
        {
            "id": None,
            "response": result.response,
            "references": [ref.model_dump() for ref in (result.references or [])],
        }
    )


async def _plan_lines(
    executor: PlanExecutor,
    nodes: list[QueryPlanNode],
    *,
    user_query: str,
    conversation_history: list[dict[str, str]] | None,
    high_level_keywords: list[str] | None,
    low_level_keywords: list[str] | None,
    timing: QueryTiming | None = None,
) -> AsyncIterator[str]:
    """Yield one NDJSON line for each result node the executor finishes.

    Args:
        executor: Plan executor that streams result-node events.
        nodes: Decomposition nodes to run.
        user_query: Rewritten question passed to the executor.
        conversation_history: Earlier turns forwarded to retrieval.
        high_level_keywords: Broad keywords from the rewriter.
        low_level_keywords: Concrete keywords from the rewriter.
        timing: Per-query timing record. ``None`` skips timing.

    Yields:
        One NDJSON line per executor event. A backend failure becomes a line
        with an ``error`` field instead of raising.
    """
    try:
        async for event in executor.stream(
            nodes,
            user_query=user_query,
            conversation_history=conversation_history,
            high_level_keywords=high_level_keywords,
            low_level_keywords=low_level_keywords,
            timing=timing,
        ):
            yield _ndjson(event)
    except LightRAGAdapterError as exc:
        yield _ndjson({"error": str(exc)})


@app.post("/query")
async def query(
    body: QueryRequest,
    adapter: LightRAGAdapter = Depends(get_adapter),
    rewriter: QueryRewriter = Depends(get_query_rewriter),
    router: QueryModeRouter = Depends(get_query_router),
    decomposer: QueryDecomposer = Depends(get_query_decomposer),
    executor: PlanExecutor = Depends(get_query_executor),
) -> StreamingResponse:
    """Rewrite, decompose, and stream an answer for one user question.

    When conversation history is present, the question is rewritten first.
    A usable plan is executed as NDJSON result events. A missing plan falls
    back to one context-only retrieval in the routed mode.

    Args:
        body: User question and optional conversation history.
        adapter: Live LightRAG adapter, used for the no-plan fallback.
        rewriter: Rewriter used when conversation history is present.
        router: Mode router used for the no-plan fallback.
        decomposer: Decomposer that builds the retrieval plan.
        executor: Executor that streams plan results.

    Returns:
        An NDJSON stream of result events, or one fallback line.

    Raises:
        HTTPException: When rewriting, decomposition, or the fallback retrieval
            fails before streaming starts. Failures during plan execution are
            written into the stream.
    """
    timing = QueryTiming(query=body.query)
    try:
        rewritten = RewrittenQuery(rewritten_query=body.query, high_level_keywords=[], low_level_keywords=[], is_context_dependent=False, ambiguities=[], confidence=0.0)
        if body.conversation_history:
            rewritten = await rewriter.rewrite(
                body.query,
                body.conversation_history,
                timing=timing,
            )
        logger.info(f"Rewritten query: {rewritten.rewritten_query}")
        plan = await decomposer.decompose(
            rewritten.rewritten_query,
            body.conversation_history,
            timing=timing,
        )
        logger.info(f"Plan: {plan}")
        if plan is None:
            mode = await router.route(body.query)
            fallback = await adapter.query(
                body.query,
                mode=mode,
                only_need_context=True,
                user_prompt=None,
                conversation_history=body.conversation_history,
                include_references=True,
                high_level_keywords=rewritten.high_level_keywords,
                low_level_keywords=rewritten.low_level_keywords,
            )
            write_query_times(timing, dag_executed=False)
            return StreamingResponse(
                _fallback_line(fallback),
                media_type="application/x-ndjson",
            )
    except LightRAGAdapterError as exc:
        write_query_times(timing, dag_executed=False)
        raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc

    return StreamingResponse(
        _plan_lines(
            executor,
            plan.nodes,
            user_query=rewritten.rewritten_query,
            conversation_history=body.conversation_history,
            high_level_keywords=rewritten.high_level_keywords,
            low_level_keywords=rewritten.low_level_keywords,
            timing=timing,
        ),
        media_type="application/x-ndjson",
    )
