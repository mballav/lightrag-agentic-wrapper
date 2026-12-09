"""Abstract LightRAG adapter: ingest documents and query by mode."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

import aiofiles.ospath

from lightrag_wrapper.adapter._catalog import (
    CATALOG_MAX_DOCUMENTS,
    CATALOG_PAGE_SIZE,
    build_document_catalog,
)
from lightrag_wrapper.adapter._status import (
    TRACK_STATUS_CONCURRENCY,
    build_track_status,
    normalize_track_ids,
)
from lightrag_wrapper.config import LightRAGConfig
from lightrag_wrapper.exceptions import LightRAGAdapterError
from lightrag_wrapper.log import get_logger
from lightrag_wrapper.models import (
    DocumentIngestStatus,
    IngestResult,
    QueryMode,
    QueryResult,
    TrackIngestStatus,
    TrackStatusBatchResult,
)

logger = get_logger(__name__)


class LightRAGAdapter(ABC):
    """Defines the ingest and query operations shared by both LightRAG backends.

    Attributes:
        config: Settings that select the backend and its storage, models, and
            query defaults.

    Subclasses implement ``initialize``, ``aclose``, text and file ingest,
    ``query``, and the two document-fetch hooks. Shared status, catalog, and
    context-manager behavior lives here. Call ``initialize`` before any ingest
    or query method. The instance is not safe to use again after ``aclose``.
    """

    def __init__(self, config: LightRAGConfig) -> None:
        """Store the configuration used by this backend.

        Args:
            config: Wrapper and LightRAG settings. The concrete class is chosen
                from ``config.lightrag_mode`` by ``create_adapter``.
        """
        self.config = config

    @abstractmethod
    async def initialize(self) -> None:
        """Open connections and prepare storage.

        Must be called before ingest or query. A second call on an already
        open adapter should do nothing.

        Raises:
            LightRAGAdapterError: If the backend cannot be opened.
        """

    @abstractmethod
    async def aclose(self) -> None:
        """Release backend resources.

        Safe to call when ``initialize`` never succeeded. After this returns,
        the adapter must be initialized again before use.
        """

    @abstractmethod
    async def ingest_texts(
        self,
        texts: Sequence[str],
        *,
        sources: Sequence[str] | None = None,
        wait: bool | None = None,
    ) -> IngestResult:
        """Index one or more text documents.

        Args:
            texts: Document bodies. Empty strings are rejected by the backends.
            sources: Source labels aligned with ``texts``. ``None`` lets the
                backend invent labels.
            wait: Whether to wait until indexing reaches a terminal state.
                ``None`` uses the backend default. The embedded SDK indexes
                before it returns, so it ignores this flag.

        Returns:
            The ingest outcome, including any track ids.

        Raises:
            LightRAGAdapterError: If the adapter is closed or the backend rejects
                the documents.
        """

    @abstractmethod
    async def ingest_file(
        self,
        path: str | Path,
        *,
        source: str | None = None,
        wait: bool | None = None,
    ) -> IngestResult:
        """Index one file from disk.

        Embedded mode reads UTF-8 text. Server mode uploads the file bytes.

        Args:
            path: File to index.
            source: Source label. ``None`` uses the file name.
            wait: Whether to wait until indexing finishes. ``None`` uses the
                backend default.

        Returns:
            The ingest outcome for that file.

        Raises:
            LightRAGAdapterError: If the file is missing, unreadable, or the
                backend rejects it.
        """

    @abstractmethod
    async def ingest_files(
        self,
        paths: Sequence[str | Path],
        *,
        sources: Sequence[str] | None = None,
        wait: bool | None = None,
    ) -> IngestResult:
        """Index multiple files from disk in one call.

        Args:
            paths: Files to index. Must be non-empty.
            sources: Source labels aligned with ``paths``.
            wait: Whether to wait until indexing finishes. ``None`` uses the
                backend default.

        Returns:
            One combined ingest result.

        Raises:
            LightRAGAdapterError: If a file is missing or the backend rejects it.
            ValueError: If ``paths`` is empty or ``sources`` has the wrong length.
        """

    @abstractmethod
    async def query(
        self,
        query: str,
        *,
        mode: QueryMode | str | None = None,
        only_need_context: bool = False,
        user_prompt: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        include_references: bool = True,
        high_level_keywords: list[str] | None = None,
        low_level_keywords: list[str] | None = None,
    ) -> QueryResult:
        """Run a retrieval query using one of LightRAG's query modes.

        Args:
            query: Search text.
            mode: Retrieval mode. ``None`` uses ``config.lightrag_query_mode``.
            only_need_context: When ``True``, return retrieved context instead
                of an answer generated by LightRAG.
            user_prompt: Extra instruction forwarded to LightRAG.
            conversation_history: Earlier turns forwarded to LightRAG.
            include_references: Whether citations are copied onto the result.
            high_level_keywords: Broad keywords forwarded as ``hl_keywords``.
            low_level_keywords: Concrete keywords forwarded as ``ll_keywords``.

        Returns:
            The response text, mode, and any references.

        Raises:
            LightRAGAdapterError: If the adapter is closed or the backend query
                fails.
        """

    async def ingest_status(
        self,
        track_ids: Sequence[str],
    ) -> TrackStatusBatchResult:
        """Return per-document ingest status for each track id.

        Unknown tracks are reported as ``not_found``. A failure fetching one
        track does not fail the rest of the batch. Lookups run with a bounded
        concurrency.

        Args:
            track_ids: Track ids returned by ingest. Blanks are dropped and
                duplicates are removed while preserving order.

        Returns:
            One status row per remaining track id, in request order.

        Raises:
            ValueError: If no non-empty id remains or too many ids are given.
        """
        ids = normalize_track_ids(track_ids)
        semaphore = asyncio.Semaphore(TRACK_STATUS_CONCURRENCY)
        tracks = await asyncio.gather(
            *[self._ingest_status_one(track_id, semaphore) for track_id in ids]
        )
        return TrackStatusBatchResult(tracks=list(tracks))

    async def _ingest_status_one(
        self,
        track_id: str,
        semaphore: asyncio.Semaphore,
    ) -> TrackIngestStatus:
        """Load one track, converting lookup failures into an error row.

        Args:
            track_id: Track id to fetch.
            semaphore: Limits how many track lookups run at once.

        Returns:
            The aggregated track status. Backend and unexpected errors are
            stored on the row instead of being raised.
        """
        async with semaphore:
            try:
                documents = await self._fetch_track_documents(track_id)
            except LightRAGAdapterError as exc:
                logger.warning(
                    "Track status failed",
                    track_id=track_id,
                    error=str(exc),
                )
                return TrackIngestStatus(
                    track_id=track_id,
                    found=False,
                    status="error",
                    message=str(exc),
                    error=str(exc),
                )
            except Exception as exc:
                logger.exception(
                    "Unexpected track status error",
                    track_id=track_id,
                )
                return TrackIngestStatus(
                    track_id=track_id,
                    found=False,
                    status="error",
                    message=f"Unexpected error fetching status for {track_id}.",
                    error=str(exc),
                )
            return build_track_status(track_id, documents)

    @abstractmethod
    async def _fetch_track_documents(
        self,
        track_id: str,
    ) -> list[DocumentIngestStatus]:
        """Load documents associated with one LightRAG track id.

        Args:
            track_id: Track id to fetch.

        Returns:
            Document rows. An empty list means the track was not found.

        Raises:
            LightRAGAdapterError: If the backend lookup fails for a reason
                other than a missing track.
        """

    async def list_document_catalog(self) -> dict[str, Any]:
        """Return processed-document metadata for the query decomposer.

        Pages through processed documents until ``CATALOG_MAX_DOCUMENTS`` rows
        are collected or the backend has no further page. Rows are newest
        update first. ``content_summary`` is exposed as ``preview`` because
        LightRAG stores the first characters of the file, not an abstract.

        Returns:
            The catalog payload built from the collected rows and status counts.

        Raises:
            LightRAGAdapterError: If a document page cannot be loaded.
        """
        collected: list[DocumentIngestStatus] = []
        total = 0
        status_counts: dict[str, int] = {}
        page = 1
        while len(collected) < CATALOG_MAX_DOCUMENTS:
            documents, page_total, counts, has_next = (
                await self._fetch_processed_document_page(
                    page=page,
                    page_size=CATALOG_PAGE_SIZE,
                )
            )
            total = page_total
            if counts:
                status_counts = counts
            if not documents:
                break
            room = CATALOG_MAX_DOCUMENTS - len(collected)
            collected.extend(documents[:room])
            if len(collected) >= CATALOG_MAX_DOCUMENTS or not has_next:
                break
            page += 1
        return build_document_catalog(
            collected,
            processed_total=total,
            status_counts=status_counts,
        )

    @abstractmethod
    async def _fetch_processed_document_page(
        self,
        *,
        page: int,
        page_size: int,
    ) -> tuple[list[DocumentIngestStatus], int, dict[str, int], bool]:
        """Load one page of processed documents.

        Args:
            page: One-based page number.
            page_size: Maximum documents to request.

        Returns:
            Documents on the page, the total processed count, status counts,
            and whether another page exists.

        Raises:
            LightRAGAdapterError: If the backend cannot list documents.
        """

    async def ingest_text(
        self,
        text: str,
        *,
        source: str | None = None,
        wait: bool | None = None,
    ) -> IngestResult:
        """Index a single text document.

        Args:
            text: Document body.
            source: Source label. ``None`` lets the backend invent one.
            wait: Whether to wait until indexing finishes.

        Returns:
            The ingest result for that one document.

        Raises:
            LightRAGAdapterError: If the adapter is closed or the text is rejected.
        """
        sources = [source] if source else None
        return await self.ingest_texts([text], sources=sources, wait=wait)

    async def _normalize_file_batch(
        self,
        paths: Sequence[str | Path],
        sources: Sequence[str] | None,
    ) -> tuple[list[Path], list[str] | None]:
        """Check that a file batch exists and that source labels line up.

        Args:
            paths: Files the caller asked to ingest.
            sources: Optional labels. ``None`` is preserved so the caller can
                invent names later.

        Returns:
            The paths and the source list, or ``None`` when no sources were given.

        Raises:
            ValueError: If ``paths`` is empty or ``sources`` has a different length.
            LightRAGAdapterError: If any path is not an existing file.
        """
        files = [Path(path) for path in paths]
        if not files:
            raise ValueError("ingest_files requires at least one file")
        missing: list[str] = []
        for path in files:
            if not await aiofiles.ospath.isfile(path):
                missing.append(str(path))
        if missing:
            raise LightRAGAdapterError(f"File not found: {', '.join(missing)}")
        if sources is None:
            return files, None
        source_list = list(sources)
        if len(source_list) != len(files):
            raise ValueError(
                f"sources length ({len(source_list)}) must match file count ({len(files)})"
            )
        return files, source_list

    def resolve_mode(self, mode: QueryMode | str | None) -> QueryMode:
        """Turn a caller mode into a ``QueryMode``.

        Args:
            mode: Explicit mode, or ``None`` to use the configured default.

        Returns:
            The resolved mode.

        Raises:
            ValueError: If ``mode`` is not a known query-mode value.
        """
        if mode is None:
            return self.config.lightrag_query_mode
        return QueryMode(mode)

    async def __aenter__(self) -> LightRAGAdapter:
        """Initialize the adapter and return it for use in an ``async with`` block.

        Returns:
            This adapter, after ``initialize`` completes.

        Raises:
            LightRAGAdapterError: If initialization fails.
        """
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the adapter when the ``async with`` block ends.

        Args:
            exc_type: Exception type being handled, or ``None``.
            exc: Exception instance being handled, or ``None``.
            tb: Traceback being handled, or ``None``.

        The exception is not swallowed.
        """
        await self.aclose()
