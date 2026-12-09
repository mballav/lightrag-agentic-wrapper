"""LLM-backed decomposer that turns a user query into a retrieval DAG."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from lightrag_wrapper.adapter._catalog import unavailable_catalog
from lightrag_wrapper.adapter.base import LightRAGAdapter
from lightrag_wrapper.exceptions import LightRAGAdapterError, LLMServiceError
from lightrag_wrapper.log import get_logger
from lightrag_wrapper.llm.service import LLMService
from lightrag_wrapper.models import QueryPlanNode
from lightrag_wrapper.query_decomposer.dag_visualizer import DAGVisualizer
from lightrag_wrapper.query_decomposer.plan_cache import PlanCache
from lightrag_wrapper.query_timing import QueryTiming
from lightrag_wrapper.query_decomposer.decomposer_prompt import (
    decomposer_system_prompt,
    decomposer_user_prompt,
)

logger = get_logger(__name__)

_NODE_TYPES = frozenset(
    {
        "retrieve",
        "filter",
        "transform",
        "aggregate",
        "compare",
        "assemble",
        "evaluate",
        "synthesize",
    }
)

@dataclass(frozen=True)
class Decomposition:
    """Holds a parsed retrieval DAG and the catalog text shown to the model.

    Attributes:
        nodes: Plan nodes in execution order after depth-first renumbering.
        knowledge_base_metadata: JSON catalog text included in the prompt.
            A cache hit leaves this empty because the catalog was not loaded.

    Instances are frozen.
    """

    nodes: list[QueryPlanNode]
    knowledge_base_metadata: str


class QueryDecomposer:
    """Breaks a user query into a dependency-aware retrieval plan.

    The decomposer has no public attributes. The LLM client, adapter, cache,
    and DAG-image settings are fixed at construction. A blank query, an LLM
    error, or an invalid plan returns ``None`` instead of raising. Cached
    plans skip the model and the catalog. DAG images are written on a single
    background thread and are not waited on.
    """

    def __init__(
        self,
        llm: LLMService,
        adapter: LightRAGAdapter,
        *,
        save_dag_visual: bool = False,
        dag_visual_dir: str | Path = "./data/query_dags",
        plan_cache: PlanCache | None = None,
    ) -> None:
        """Store the clients and options used to build a plan.

        Args:
            llm: LLM client. Decomposition calls its high-end model.
            adapter: Adapter whose document catalog is shown to the model.
            save_dag_visual: Whether a PNG of each new plan is written.
            dag_visual_dir: Directory for those PNG files.
            plan_cache: Cache consulted before the model call. ``None``
                disables caching.
        """
        self._llm = llm
        self._adapter = adapter
        self._plan_cache = plan_cache
        self._save_dag_visual = save_dag_visual
        self._dag_visual_dir = dag_visual_dir
        self._dag_executor: ThreadPoolExecutor | None = None
        self._dag_saves: set[Future[Path]] = set()
        self._dag_saves_lock = threading.Lock()

    async def decompose(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
        *,
        timing: QueryTiming | None = None,
    ) -> Decomposition | None:
        """Return a DAG for ``query``, or ``None`` when no usable plan exists.

        A cached plan is returned without calling the model. Otherwise the
        document catalog is loaded, the high-end model is asked for a plan,
        and a valid plan is cached. When saving is enabled, the PNG is
        scheduled and this method returns without waiting for it.

        Args:
            query: Rewritten user question.
            conversation_history: Earlier turns included in the user prompt.
            timing: Per-query timing record. ``None`` skips timing. The call
                duration is recorded even when the model fails.

        Returns:
            The plan and catalog text, or ``None`` for a blank query, an LLM
            error, or an invalid plan. A cache hit has empty catalog text.
        """
        cleaned = query.strip()
        if not cleaned:
            return None

        cached = await self._cached_plan(cleaned)
        if cached is not None:
            logger.info(
                "Decomposer plan cache hit",
                node_count=len(cached),
                query=cleaned[:120],
            )
            return Decomposition(nodes=cached, knowledge_base_metadata="")

        metadata = await self._knowledge_base_metadata()
        system_prompt, user_prompt = render_decomposer_prompt(
            cleaned,
            conversation_history,
            metadata,
        )
        started = time.perf_counter()
        try:
            raw = await self._llm.complete_prompt(
                user_prompt,
                system_prompt=system_prompt,
                model=self._llm.model_high_end,
                reasoning_effort="high",
                max_completion_tokens=12000,
                num_retries=2,
            )
        except LLMServiceError as exc:
            logger.warning("Query decomposer LLM call failed", error=str(exc))
            return None
        finally:
            if timing is not None:
                timing.add_decomposer_call(time.perf_counter() - started)

        logger.info(f"Raw output from query decomposer: {raw}")

        nodes = parse_decomposition(raw if isinstance(raw, str) else str(raw))
        if nodes is None:
            logger.warning("Query decomposer returned an unusable plan", payload=raw)
            return None

        logger.info(
            "Query decomposer produced a plan",
            node_count=len(nodes),
            query=cleaned[:120],
        )
        if self._save_dag_visual:
            self._schedule_dag_visual(nodes)
        await self._store_plan(cleaned, nodes)
        return Decomposition(nodes=nodes, knowledge_base_metadata=metadata)

    async def _cached_plan(self, rewritten_query: str) -> list[QueryPlanNode] | None:
        """Return a cached plan when a cache is configured.

        Args:
            rewritten_query: Cache key.

        Returns:
            The stored nodes, or ``None`` when caching is off or the key misses.
        """
        if self._plan_cache is None:
            return None
        return await self._plan_cache.get(rewritten_query)

    async def _store_plan(self, rewritten_query: str, nodes: list[QueryPlanNode]) -> None:
        """Store a plan when a cache is configured.

        Args:
            rewritten_query: Cache key.
            nodes: Plan nodes to store. A duplicate key leaves the first row.
        """
        if self._plan_cache is None:
            return
        await self._plan_cache.put(rewritten_query, nodes)

    def _schedule_dag_visual(self, nodes: list[QueryPlanNode]) -> None:
        """Draw the plan on one background thread and return without waiting.

        The executor is created on first use and kept for later plans. The
        future is retained until it finishes so a save is not abandoned.

        Args:
            nodes: Plan nodes to draw.
        """
        if self._dag_executor is None:
            self._dag_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="dag-visual",
            )
        future = self._dag_executor.submit(
            DAGVisualizer(self._dag_visual_dir).save_dag_visual,
            nodes,
        )
        with self._dag_saves_lock:
            self._dag_saves.add(future)
        future.add_done_callback(self._finish_dag_save)

    def _finish_dag_save(self, done: Future[Path]) -> None:
        """Log the saved path or the save error and drop the finished future.

        Args:
            done: Future returned by the background save.
        """
        with self._dag_saves_lock:
            self._dag_saves.discard(done)
        error = done.exception()
        if error is not None:
            logger.warning("Query DAG visual was not saved", exc_info=error)
            return
        logger.info("Saved query DAG visual", path=str(done.result()))

    async def _knowledge_base_metadata(self) -> str:
        """Load the document catalog as pretty-printed JSON.

        Returns:
            The catalog JSON. A catalog lookup failure becomes the unavailable
            catalog payload instead of being raised.
        """
        try:
            catalog = await self._adapter.list_document_catalog()
        except LightRAGAdapterError as exc:
            logger.warning("Document catalog unavailable", error=str(exc))
            catalog = unavailable_catalog(str(exc))
        return json.dumps(catalog, indent=2, ensure_ascii=False)


def render_decomposer_prompt(
    user_query: str,
    previous_messages: list[dict[str, str]] | None,
    knowledge_base_metadata: str,
) -> tuple[str, str]:
    """Fill the decomposer templates. Placeholders are replaced literally.

    The first string is the stable system message, ending with the catalog.
    The second string is the user message: previous messages, then the query.

    Args:
        user_query: Question placed in the user message.
        previous_messages: Conversation turns encoded as JSON. ``None`` becomes
            an empty list.
        knowledge_base_metadata: Catalog text placed in the system message.

    Returns:
        The system message and the user message.
    """
    history = json.dumps(previous_messages or [], indent=2, ensure_ascii=False)
    system = decomposer_system_prompt.replace(
        "{knowledge_base_metadata}",
        knowledge_base_metadata,
    )
    user = decomposer_user_prompt.replace("{previous_messages}", history).replace(
        "{user_query}",
        user_query,
    )
    return system, user


def initial_retrieve_nodes(nodes: list[QueryPlanNode]) -> list[QueryPlanNode]:
    """Return retrieve nodes that do not need another node's output.

    Args:
        nodes: Plan nodes.

    Returns:
        Retrieve nodes whose ``depends_on`` list is empty, in input order.
    """
    return [
        node
        for node in nodes
        if node.node_type == "retrieve" and not node.depends_on
    ]


def parse_decomposition(raw: str) -> list[QueryPlanNode] | None:
    """Parse a JSON array of DAG nodes.

    Each item must be an object with a known node type and a non-empty
    subquery. Dependencies must exist, be unique, and contain no cycle. The
    plan must have a result node, and every non-retrieve node must depend on
    another node. Valid nodes are then renumbered depth-first.

    Args:
        raw: Model text containing a JSON array, with or without a fence.

    Returns:
        Renumbered nodes, or ``None`` when the plan is missing or invalid.
    """
    payload = _extract_json_array(raw)
    if payload is None:
        return None

    nodes: list[QueryPlanNode] = []
    for item in payload:
        if not isinstance(item, dict):
            return None
        try:
            node = QueryPlanNode.model_validate(item)
        except ValueError:
            return None
        if node.node_type not in _NODE_TYPES or not node.subquery.strip():
            return None
        nodes.append(node)

    if not nodes:
        return None
    if not _dependencies_are_valid(nodes) or not _plan_structure_is_valid(nodes):
        return None
    logger.info(f"Nodes before renumbering: {nodes}")
    renumbered_nodes = _renumber_depth_first(nodes)
    logger.info(f"Nodes after renumbering: {renumbered_nodes}")
    return renumbered_nodes

def _renumber_depth_first(nodes: list[QueryPlanNode]) -> list[QueryPlanNode]:
    """Assign ids 1..n in a depth-first walk from the roots.

    Roots and siblings keep their original id order. A node is numbered only
    after everything it depends on, so one branch is followed as far as those
    dependencies allow before the next branch starts.

    Args:
        nodes: Valid plan nodes whose dependency ids refer to this list.

    Returns:
        Copies of the nodes with new ids and rewritten dependencies, sorted
        by the new id.
    """
    children: dict[int, list[QueryPlanNode]] = {node.id: [] for node in nodes}
    for node in nodes:
        for dependency in dict.fromkeys(node.depends_on):
            children[dependency].append(node)
    for kids in children.values():
        kids.sort(key=lambda node: node.id)
    roots = sorted((node for node in nodes if not node.depends_on), key=lambda node: node.id)

    assigned: dict[int, int] = {}
    next_id = 1

    def visit(node: QueryPlanNode) -> None:
        """Number a node after its dependencies, then visit its children.

        Args:
            node: Plan node. A node is skipped until every dependency has a
                new id, and a node that already has a new id is skipped.
        """
        nonlocal next_id
        if node.id in assigned:
            return
        if any(dependency not in assigned for dependency in node.depends_on):
            return
        assigned[node.id] = next_id
        next_id += 1
        for child in children[node.id]:
            visit(child)

    for root in roots:
        visit(root)

    renumbered = [
        node.model_copy(
            update={
                "id": assigned[node.id],
                "depends_on": [assigned[dependency] for dependency in node.depends_on],
            }
        )
        for node in nodes
    ]
    renumbered.sort(key=lambda node: node.id)
    return renumbered


def _plan_structure_is_valid(nodes: list[QueryPlanNode]) -> bool:
    """Require a result, result leaves, and dependencies on every non-retrieve node.

    Args:
        nodes: Parsed plan nodes.

    Returns:
        ``False`` when no node is a result, a non-result node is a leaf, or a
        non-retrieve node has no dependencies.
    """
    if not any(node.is_result_node for node in nodes):
        return False
    depended_on = {dependency for node in nodes for dependency in node.depends_on}
    for node in nodes:
        if node.id not in depended_on and not node.is_result_node:
            return False
        if node.node_type != "retrieve" and not node.depends_on:
            return False
    return True


def _dependencies_are_valid(nodes: list[QueryPlanNode]) -> bool:
    """Report whether node ids are unique, known, and free of cycles.

    Args:
        nodes: Parsed plan nodes.

    Returns:
        ``False`` when an id repeats, a dependency names a missing node, or
        the dependency graph contains a cycle.
    """
    ids = [node.id for node in nodes]
    if len(ids) != len(set(ids)):
        return False
    known = set(ids)
    graph = {node.id: list(node.depends_on) for node in nodes}
    for dependencies in graph.values():
        if any(dependency not in known for dependency in dependencies):
            return False

    visiting: set[int] = set()
    visited: set[int] = set()

    def walk(node_id: int) -> bool:
        """Report whether the dependency chain from this node contains a cycle.

        Args:
            node_id: Node to visit.

        Returns:
            ``True`` when this node is already on the current path.
        """
        if node_id in visiting:
            return True
        if node_id in visited:
            return False
        visiting.add(node_id)
        for dependency in graph[node_id]:
            if walk(dependency):
                return True
        visiting.remove(node_id)
        visited.add(node_id)
        return False

    return not any(walk(node_id) for node_id in ids)


def _extract_json_array(text: str) -> list | None:
    """Parse one JSON array from model text.

    Args:
        text: Raw model output. A surrounding markdown fence is stripped, and
            the first ``[...]`` span is tried when the whole text is not JSON.

    Returns:
        The array, or ``None`` when no JSON array can be parsed.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
        return data if isinstance(data, list) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, list) else None
