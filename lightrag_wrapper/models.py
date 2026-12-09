"""Shared data models used by both adapter backends."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class QueryMode(str, Enum):
    """Names a LightRAG retrieval strategy.

    Attributes:
        LOCAL: Entity-centered graph retrieval.
        GLOBAL: Theme and relationship-pattern retrieval.
        HYBRID: Named entity plus the relationship chain around it.
        NAIVE: Chunk search without the knowledge graph.
        MIX: Graph context together with the original passage wording.
        BYPASS: Skip retrieval. The query router does not select this mode.

    Values are the strings LightRAG expects on a query request. ``MIX`` is the
    wrapper default when the caller does not choose a mode.
    """

    LOCAL = "local"
    GLOBAL = "global"
    HYBRID = "hybrid"
    NAIVE = "naive"
    MIX = "mix"
    BYPASS = "bypass"


class Reference(BaseModel):
    """One source citation attached to a query response.

    Attributes:
        index: Position of the citation in the response, when the backend sends one.
        reference_id: Backend identifier for the chunk or document.
        file_path: Source path stored with the document.
        content: Passage text for this citation. ``None`` when the backend sends
            only an identifier and a path.
    """

    index: int | None = None
    reference_id: str | None = None
    file_path: str | None = None
    content: list[str] | None = None


class IngestResult(BaseModel):
    """Outcome of one ingest call, including any track ids to poll later.

    Attributes:
        status: ``success`` when indexing finished, ``pending`` when it is still
            running, or ``failure`` when it stopped with an error.
        message: Short description safe to return to the API caller.
        track_id: First LightRAG track id, when the backend assigned one.
        track_ids: Every track id produced by this call.
        sources: Source labels stored with the ingested documents.
        details: Backend payload kept for debugging. Shape depends on the adapter.
    """

    status: Literal["success", "pending", "failure"]
    message: str
    track_id: str | None = None
    track_ids: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class DocumentIngestStatus(BaseModel):
    """Records the ingest state of one document inside a LightRAG track.

    Attributes:
        id: LightRAG document id.
        status: Normalized status string, such as ``processed`` or ``pending``.
        file_path: Source path stored with the document.
        content_summary: Opening characters of the file, not a generated abstract.
        content_length: Character length of the stored content.
        chunks_count: Number of chunks produced for the document.
        error_msg: Backend error text when indexing failed.
        created_at: ISO timestamp when the document row was created.
        updated_at: ISO timestamp of the latest status change.
        track_id: Track this document belongs to.
        metadata: Public document metadata. Internal cache keys are removed
            before this field is filled.
    """

    id: str
    status: str
    file_path: str | None = None
    content_summary: str | None = None
    content_length: int | None = None
    chunks_count: int | None = None
    error_msg: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    track_id: str | None = None
    metadata: dict[str, Any] | None = None


class TrackIngestStatus(BaseModel):
    """Aggregates ingest state for every document that shares one track id.

    Attributes:
        track_id: LightRAG track id that was requested.
        found: ``True`` when at least one document exists for the track.
        status: ``success``, ``pending``, ``failure``, ``not_found``, or ``error``.
            ``error`` means the status lookup itself failed.
        message: Short explanation of ``status``.
        total_count: Number of documents included in ``documents``.
        status_summary: Count of documents by their individual status.
        documents: Per-document rows that were loaded for this track.
        error: Lookup error text. Set only when ``status`` is ``error``.
    """

    track_id: str
    found: bool
    status: Literal["success", "pending", "failure", "not_found", "error"]
    message: str
    total_count: int = 0
    status_summary: dict[str, int] = Field(default_factory=dict)
    documents: list[DocumentIngestStatus] = Field(default_factory=list)
    error: str | None = None


class TrackStatusBatchResult(BaseModel):
    """Status rows for one batch of track ids.

    Attributes:
        tracks: One row per requested track, in request order. A failure for
            one track does not remove the others.
    """

    tracks: list[TrackIngestStatus]


class QueryPlanNode(BaseModel):
    """One node in the decomposer's retrieval DAG.

    Attributes:
        id: Node identifier. Parsers accept ``Id`` or ``id`` and emit ``Id``.
        node_type: Operation name, such as ``retrieve``, ``filter``, or
            ``synthesize``. Parsers accept ``nodeType`` or ``node_type``.
        subquery: Retrieval or reasoning instruction for this node.
        depends_on: Ids of nodes that must finish before this one runs.
        is_result_node: ``True`` when this node's output is an answer the user
            should see. Parsers accept ``isResultNode`` or ``is_result_node``.

    ``model_config`` allows either the camelCase aliases used by the model or
    the snake_case names used in Python. There is no handwritten constructor;
    build instances with the field names or with ``model_validate``.
    """

    model_config = ConfigDict(populate_by_name=True)

    id: int = Field(validation_alias=AliasChoices("Id", "id"), serialization_alias="Id")
    node_type: str = Field(
        validation_alias=AliasChoices("nodeType", "node_type"),
        serialization_alias="nodeType",
    )
    subquery: str
    depends_on: list[int] = Field(default_factory=list)
    is_result_node: bool = Field(
        default=False,
        validation_alias=AliasChoices("isResultNode", "is_result_node"),
        serialization_alias="isResultNode",
    )


class QueryResult(BaseModel):
    """One retrieval or answer returned by a LightRAG adapter.

    Attributes:
        response: Answer text, or the retrieved context when the caller asked
            for context only.
        mode: Retrieval mode that produced this result.
        references: Citations attached to the response.
        response_time: Backend-reported duration in seconds, when present.
        plan: Decomposition nodes that produced the answer, when the caller
            attached a plan.
        raw: Original backend payload. Excluded from serialization.

    ``raw`` is stored for callers inside the process and is not part of the
    API response model.
    """

    response: str
    mode: QueryMode
    references: list[Reference] | None = None
    response_time: float | None = None
    plan: list[QueryPlanNode] | None = None
    raw: Any = Field(default=None, exclude=True)
