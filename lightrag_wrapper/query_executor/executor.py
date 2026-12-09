"""Execute a decomposer plan as a LangGraph DAG."""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Annotated, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from lightrag_wrapper.adapter.base import LightRAGAdapter
from lightrag_wrapper.answer_evaluator.evaluator import (
    AnswerEvaluator,
    Evaluation,
    RetrievalAttempt,
    UpstreamOutput,
)
from lightrag_wrapper.llm.service import LLMService
from lightrag_wrapper.log import get_logger
from lightrag_wrapper.models import QueryMode, QueryPlanNode, QueryResult, Reference
from lightrag_wrapper.query_timing import (
    QueryTiming,
    clear_reported_llm_seconds,
    take_reported_llm_seconds,
    write_query_times,
)
from lightrag_wrapper.router.query_mode import QueryModeRouter
from lightrag_wrapper.tracing import langgraph_callbacks

logger = get_logger(__name__)

_RESOLVE_SYSTEM_PROMPT = """You rewrite a dependent retrieval subquery into one standalone search string and a grand search string.

A retriever runs the grand search string next. It does not see the entire execution plan.

The subquery asks for a fact that is still unknown. It points at something an earlier node already retrieved, such as "the person identified in Node 1". The parent outputs are retrieved passages. Use them only to learn what that reference names.

The grand search string is a search string that is more specific than the standalone search string. The grand search string is the current subquery combined with the parent subqueries and outputs. The grand search string is the question, not the answer.

Do this for the standalone search string:
- Take the name, title, or value in the parent outputs that the subquery's reference points to.
- Rewrite the subquery so it asks for the same unknown fact, with that reference replaced by the concrete value.
- Leave the requested fact open. The standalone search string is the question, not the answer.

Do this for the grand search string:
- Combine the current subquery with the parent subqueries and outputs.
- Leave the requested fact open. The grand search string is the question, not the answer.
- **Do not** leave out any details from the parent subqueries. The final grand search string should be a consolidated question.

For both the standalone search string and the grand search string, do not:
- Answer the subquery, or place the sought fact in the string, even when a parent passage states it or you know it.
- Copy passages, citation numbers, source titles, or extra parent facts into the string.
- Add a name, date, place, or conclusion that the parent outputs do not state.
- Mention nodes, the plan, "retrieve", "passages", "citations", or "sources".
- Return a keyword list.

If the parent outputs never identify the referenced thing, keep the subquery's own description of it. Do not invent a name.

Return JSON containing standalone search string and grand search string in the following format:
{
    "standalone_search": "In which year was Gene Kelly born?",
    "grand_search": "In which year was Gene Kelly who performed the ballet "Swan Lake" born?"
}

Examples:

Example 1:
Current Subquery: Retrieve the birth year of the choreographer identified in Node 1.
Parent subqueries: 
Node 1: Subquery: Retrieve the name of the choreographer who performed the ballet "Swan Lake".

Parent output identifies the choreographer as Gene Kelly.

Output:
{
    "standalone_search": "In which year was Gene Kelly born?",
    "grand_search": "In which year was Gene Kelly who performed the ballet "Swan Lake" born?"
}

Example 2:
Current Subquery: Retrieve a county that shares a border with the county containing the city identified in Node 2, in the state identified in Node 1.
Parent subqueries:
Node 1: Subquery: Retrieve the state where Washington State Prison is located.
Node 2: Subquery: Retrieve the most populous city in the state identified in Node 1 and the county containing that city.

Parent outputs identify the state as Georgia, the most populous city as Atlanta, and Atlanta's county as Fulton County. They do not name a bordering county.

Output:
{
    "standalone_search": "Which county in Georgia shares a border with Fulton County?",
    "grand_search": "Washington State Prison is located in Georgia, and Atlanta is the most populous city in Georgia. Atlanta is in Fulton County. Which county in Georgia shares a border with Fulton County?"
}
"""

_REASON_OPERATIONS = {
    "filter": "Keep only the parent evidence that meets the stated condition, and drop the rest.",
    "transform": "Rewrite the parent evidence into the structure the original user query and the node query request, without new facts.",
    "aggregate": (
        "Perform the requested count, sum, difference, range, or other calculation from the parent outputs based on the original user query and the node query."
    ),
    "compare": (
        "Set the parents side by side on the points the original user query and the node query name. "
        "Analyze where they agree, where they differ, and where they conflict, while keeping the original user query and the node query in mind. "
    ),
    "assemble": (
        "Combine information from every parent into one artifact a later node can use without seeing those parents again based on the original user query and the node query. "
        "Do not drop any information from the parents."
    ),
    "evaluate": (
        "Judge sufficiency, relevance, consistency, contradiction, or support from the parent outputs, "
        "and state the judgment together with the evidence it uses, while answering the original user query and the node query with all the details."
    ),
    "synthesize": "Write the answer the Original User Query and the Node Query ask for from the parent outputs.",
}


def _reason_system_prompt(node_type: str) -> str:
    """Build the system prompt for one non-retrieval plan operation.

    The shared grounding and JSON rules stay the same. Only the operation
    sentence changes with ``node_type``.

    Args:
        node_type: Operation name such as ``filter``, ``compare``, or
            ``synthesize``. An unknown type uses a generic instruction.

    Returns:
        The full system prompt for that operation.
    """
    operation = _REASON_OPERATIONS.get(
        node_type,
        "Write the output the original user query and the node query ask for from the parent outputs.",
    )
    return (
        "You execute exactly one operation in a retrieval plan. "
        f"The operation is {node_type}. "
        "Do not retrieve, search, or call a tool. Do not add, skip, or replace the operation.\n\n"
        "You may use only three inputs: the user query, the operation text, and the parent outputs. "
        "The parent outputs containing retrieved passages and knowledge graph data are the only evidence. "
        "Do not add outside knowledge, and do not invent numbers, names, dates, citations, or sources. "
        "Keep each fact with the parent it came from.\n\n"

        "If a parent output is empty or does not contain a fact the operation needs, "
        "say that the fact is not in the parent outputs and name what is missing. Do not guess it. "
        "When the operation requires a calculation, use only numbers written in the parent outputs. "
        "If a required number is absent, do not produce a total or any other result.\n"
        "First name the quantity the Original User Query asks for and the exact number that quantity uses. "
        "A nearby number in the same passage is a separate fact, not a substitute. "
        "If the question asks about when an event happened, decide which part of the stated date it means before calculating, "
        "report the full date as its own fact, and calculate only on that part.\n"
        "Show every step: the operation, the numbers used, and the result of that step. "
        "Do not jump from the inputs to the final number.\n"
        "Before accepting the result, recompute it. If the result must have a property, test that property and write why it holds. "
        "If you are choosing among candidates, test each candidate and test whether any number between a candidate and the target also qualifies. "
        "Reject a candidate when a closer number also qualifies. "
        "Select the qualifying value with the smallest absolute difference, and show each difference.\n"
        "Derive every result from numbers written in the parent outputs. "
        "Do not recall a familiar answer, and do not complete a calculation with knowledge that is not written there. "
        "If a required fact is absent, say so instead of producing the missing part.\n\n"

        f"Write this operation's output: {operation}\n\n"

        "When the node is a result, the answer is what the user will read. "
        "The Original User Query is the question. The Node Query supplies the retrieved values. "
        "Do not let a narrowed Node Query drop facts or change which number the calculation uses. "
        "Do not open with a label such as \"Here is\", and do not restate the whole question in one sentence.\n"
        "Shape that answer as follows:\n"
        "  1. Open with the direct answer in one or two sentences. Bold the final value and the key names.\n"
        "  2. Then give the reasoning as short bullets, one step each. Bold each name, date, and number. "
        "For a lineage, name each person in the chain, including the parents and grandparents the parent outputs name.\n"
        "  3. Then add every other fact in the parent outputs about those same people, works, places, and organizations: "
        "birth and death, marriage, titles, roles, places, relatives, and what they did together. "
        "A fact is required when it is about those entities, even if the Node Query did not ask for it. "
        "Leave out entities that do not connect to the answer.\n"
        "  4. Mark each factual sentence with its reference id in brackets, such as [1]. "
        "Do not add a references heading or a reference list inside the answer.\n"
        "A title or laqab is not a given name unless the parent outputs call it the person's first name. "
        "If the given name is absent, say so, and still give the lineage and the facts that are present.\n"
        "When the node is not a result, the answer is an intermediate artifact for the next node. "
        "Carry forward the facts, figures, constraints, and citations that later step needs. "
        "Do not address the user.\n\n"
        "Return only a JSON object. Do not write text before or after the JSON, and do not wrap it in code fences.\n"
        'Use this schema: {"answer": "<answer-to-the-query>", "references": ["<ref1> <title1>", "<ref2> <title2>"]}\n'
        "`answer` is this operation's full output.\n"
        "Each `references` item is the reference id, one space, then the document title. Example: `1 Document Title One`.\n"
        "The reference id is the `[n]` number from the parent Reference Document List, without brackets.\n"
        "The document title must retain its original language.\n"
        "Include at most 5 references, and only documents that directly support the answer. "
        "This limit applies to the references array. It does not limit how many facts the answer includes.\n"
        "Use an empty references array when no document supports the answer.\n\n"
        "Additional Instructions: \n"
        "  - Use the names from the Original User Query in the opening sentence, then write the short steps. "
        "Do not pack the whole question into that sentence.\n"
        "  - Take every fact from the parent outputs. Do not add a fact that is not written there.\n"
        "  - If the parent outputs do not contain the information, state what is missing and why the missing part cannot be deduced. "
        "Still include the part that can be answered, and the related facts that are present.\n"
    )

_ANSWER_SYSTEM_PROMPT = """---Role---

You are an expert AI assistant specializing in synthesizing information from a provided knowledge base. Your primary function is to answer the user query accurately by ONLY using the information within the provided **Context**.

---Goal---

Generate a comprehensive, well-structured answer to the user query.
The answer must integrate relevant facts from the Knowledge Graph and Document Chunks found in the **Context**.
Those retrievals are the ones this plan already fetched and assembled. Do not search again.

---Instructions---

1. Step-by-Step Instruction:
  - Carefully determine the user's intent from the Original User Query as well as the Node Query to fully understand the user's information need.
  - Scrutinize both `Knowledge Graph Data` and `Document Chunks` in the **Context**. Identify and extract all pieces of information that are directly relevant to answering the queries.
  - Weave the extracted facts into a coherent and logical response. Your own knowledge must ONLY be used to formulate fluent sentences and connect ideas, NOT to introduce any external information (from any outside sources).
  - Track the reference id of the document chunk which directly supports the facts presented in the response. Correlate that id with the entries in the `Reference Document List`, mark it in the answer as [n], and put those citations in the JSON `references` array.
  - Each cited document must directly support the facts presented in the answer.
  - Do not write anything outside the JSON object.

2. Content & Grounding:
  - Strictly adhere to the provided context from the **Context**; DO NOT invent, assume, or infer any information not explicitly stated.
  - The Original User Query is the question. The Node Query supplies the retrieved values. Do not let a narrowed Node Query drop facts or change which number a calculation uses.
  - When a calculation is required, first name the quantity the Original User Query asks for and the exact number in the Context that quantity uses. A nearby number in the same passage is a separate fact, not a substitute. If the question asks about when an event happened, decide which part of the stated date it means before calculating, report the full date as its own fact, and calculate only on that part.
  - Show every step: the operation, the numbers used, and the result of that step. Do not jump from the inputs to the final number. Before accepting the result, recompute it. If the result must have a property, test that property and write why it holds. If you are choosing among candidates, test each candidate and test whether any number between a candidate and the target also qualifies. Reject a candidate when a closer number also qualifies. Select the qualifying value with the smallest absolute difference, and show each difference.
  - Derive every result from numbers written in the Context. Do not recall a familiar answer, and do not complete a calculation with knowledge that is not written there. If a required fact is absent, say so instead of producing the missing part.
  - A title or laqab is not a given name unless the Context calls it the person's first name. If the given name is absent, say so, and still give the lineage and the facts that are present.
  - If the answer cannot be found in the **Context**, state that you do not have enough information to answer. Do not attempt to guess.
  - A note that an earlier step could not find a fact is part of the context. Keep that limit. Do not fill the gap.

3. Formatting & Language:
  - The answer MUST be in the same language as the Original User Query.
  - The answer MUST use Markdown. Bold the final value and the key names.
  - Open with the direct answer in one or two sentences. Do not restate the whole question in that sentence, and do not open with a label such as "Here is".
  - Then give the reasoning as short bullets, one step each.
  - Then add the other facts from the Context about those same entities.
  - Mark each factual sentence with its reference id in brackets, such as [1]. Do not add a references heading or a reference list inside the answer.

4. Output:
  - Return only a JSON object. Do not write text before or after the JSON.
  - Use this schema:
    {"answer": "<answer-to-the-query>", "references": ["<ref1> <title1>", "<ref2> <title2>"]}
  - `answer` is the full answer to the query.
  - Each `references` item is the reference id, one space, then the document title. Example: `1 Document Title One`.
  - The reference id is the `[n]` number from the Reference Document List, without brackets.
  - The document title must retain its original language.
  - Include at most 5 references, and only documents that directly support the answer. This limit applies to the references array. It does not limit how many facts the answer includes.
  - Use an empty references array when no document supports the answer.

5. Additional Instructions: 
   - After the direct answer and the steps, include every fact in the Context that names, dates, locates, or relates the same people and things: birth and death, marriage, titles, roles, places, parents, and the events that connect them. A fact is required when it is about those entities, even if the Node Query did not ask for it by name. Leave out entities that do not connect to the answer.
   - Take those facts only from the Knowledge Graph Data, Document Chunks, and parent outputs. Do not add a fact that is not written there.
   - Use the names from the Original User Query in the opening sentence. Do not pack the whole question into that sentence.
   - If the context does not contain the information, you **must** state that you do not have enough information to answer. Please also justify logically why the answer cannot be deduced from the context. In such a case, if part of the question can be answered, make sure to include that answer as well, along with the related facts that are present.
"""


@dataclass
class NodeArtifact:
    """Stores the output of one plan node for its dependents.

    Attributes:
        node_id: Plan-node id.
        node_type: Operation type, such as ``retrieve`` or ``synthesize``.
        subquery: Search or operation text after dependency resolution.
        output: Text produced for later nodes or for the user.
        references: Citations gathered from this node and its parents.
        relevant_references: Citations the evaluator or synthesizer kept.
        is_result_node: Whether this output is an answer the user should see.
        parents: Artifacts this node depended on, in dependency order.
        mode: Retrieval mode used by a retrieve node. ``None`` for reasoning.
        response_time: Backend response time for a retrieve node, in seconds.

    Instances are mutable because execution fills them once and then shares
    them through the graph state. Dependents should treat a stored artifact
    as read-only.
    """

    node_id: int
    node_type: str
    subquery: str
    output: str
    references: list[Reference]
    relevant_references: list[Reference]
    is_result_node: bool
    parents: list[NodeArtifact] = field(default_factory=list)
    mode: QueryMode | None = None
    response_time: float | None = None


def _merge_artifacts(
    left: dict[int, NodeArtifact] | None,
    right: dict[int, NodeArtifact] | None,
) -> dict[int, NodeArtifact]:
    """Merge plan-node artifacts when parallel graph branches finish.

    Args:
        left: Artifacts already in the graph state.
        right: Artifacts produced by the branch being merged. Keys in
            ``right`` replace the same keys in ``left``.

    Returns:
        A new mapping containing both sides. ``None`` is treated as empty.
    """
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class PlanState(TypedDict):
    """Shares finished node outputs across the LangGraph run.

    Attributes:
        artifacts: Node id to the artifact that node produced. Parallel nodes
            merge this mapping by id through ``_merge_artifacts``.
    """

    artifacts: Annotated[dict[int, NodeArtifact], _merge_artifacts]


@dataclass
class _CallContext:
    """Carries one query's caller inputs into every plan node.

    Attributes:
        user_query: Original or rewritten question.
        conversation_history: Earlier turns forwarded to retrieval.
        high_level_keywords: Broad keywords used on the first root search.
        low_level_keywords: Concrete keywords used on the first root search.
        timing: Shared timing record. ``None`` skips timing.
        only_one_result_node: Whether the plan has a single result node.
            Synthesis then includes the original user query.
        user_query_id: Optional caller id written into debug output files.

    One context is created per ``stream`` call and closed over by the node
    runners. It is not stored in graph state.
    """

    user_query: str
    conversation_history: list[dict[str, str]] | None = None
    high_level_keywords: list[str] | None = None
    low_level_keywords: list[str] | None = None
    timing: QueryTiming | None = None
    only_one_result_node: bool = False
    user_query_id: Optional[str] = None


class PlanExecutor:
    """Runs a parsed retrieval DAG and streams each result node as it finishes.

    Only ``retrieve`` nodes call LightRAG. Every other node type is a reasoning
    call over parent outputs. The executor has no public attributes. The LLM
    client, adapter, router, and evaluator are fixed at construction.

    Retrieval currently uses ``mix`` and may ask the evaluator for up to
    ``max_extra_retrievals`` additional searches. Dependent subqueries are
    rewritten in place on the plan node before the node returns.
    """

    def __init__(
        self,
        llm: LLMService,
        adapter: LightRAGAdapter,
        router: QueryModeRouter,
        *,
        max_extra_retrievals: int = 2,
    ) -> None:
        """Store the clients used to execute a plan.

        Args:
            llm: LLM client for search resolution, evaluation, and synthesis.
            adapter: LightRAG adapter used by retrieve nodes.
            router: Mode router retained for callers. Retrieval currently
                uses ``mix`` rather than asking the router.
            max_extra_retrievals: Extra searches allowed after the first
                retrieval of a node. Negative values are treated as zero.
        """
        self._llm = llm
        self._adapter = adapter
        self._router = router
        self._evaluator = AnswerEvaluator(llm)
        self._max_extra_retrievals = max(0, max_extra_retrievals)

    async def stream(
        self,
        nodes: list[QueryPlanNode],
        *,
        user_query: str,
        conversation_history: list[dict[str, str]] | None = None,
        high_level_keywords: list[str] | None = None,
        low_level_keywords: list[str] | None = None,
        timing: QueryTiming | None = None,
        user_query_id: Optional[str] = None,
    ) -> AsyncIterator[dict]:
        """Yield each result node as soon as it finishes.

        Compiles the plan into a LangGraph, streams node updates, and yields
        only result-node payloads. Nodes are not sorted or joined. When
        ``timing`` is set, the timing report is written after the graph
        finishes or fails.

        Args:
            nodes: Plan nodes to execute.
            user_query: Question shown to reasoning and synthesis prompts.
            conversation_history: Earlier turns forwarded to retrieval.
            high_level_keywords: Broad keywords for the first root search.
            low_level_keywords: Concrete keywords for the first root search.
            timing: Shared timing record. ``None`` skips timing.
            user_query_id: Optional id written into reasoning debug files.

        Yields:
            One mapping per result node with ``id``, ``response``, and
            ``references``.

        Raises:
            RuntimeError: If a node runs before a dependency has produced an
                artifact.
            Exception: LLM or adapter errors from a node are not caught here.
        """

        only_one_result_node = len([node for node in nodes if node.is_result_node]) == 1
        context = _CallContext(
            user_query=user_query,
            conversation_history=conversation_history,
            high_level_keywords=high_level_keywords,
            low_level_keywords=low_level_keywords,
            timing=timing,
            only_one_result_node=only_one_result_node,
            user_query_id=user_query_id,
        )
        compiled = self._compile(nodes, context)
        try:
            graph_config: dict = {}
            callbacks = langgraph_callbacks()
            if callbacks:
                graph_config["callbacks"] = callbacks
            async for update in compiled.astream(
                {"artifacts": {}},
                stream_mode="updates",
                config=graph_config,
            ):
                for payload in _result_payloads(update):
                    yield payload
            logger.info(
                "Plan execution finished",
                node_count=len(nodes),
                result_count=_result_count(nodes),
            )
        finally:
            if context.timing is not None:
                write_query_times(context.timing, dag_executed=True)

    def _compile(self, nodes: list[QueryPlanNode], context: _CallContext):
        """Compile the plan into a LangGraph that waits for every parent.

        Roots start from ``START``. A node with dependencies is wired from
        the whole parent list, so it starts only after every parent finishes.
        Separate edges would start it after the first parent. Nodes that
        nothing depends on connect to ``END``.

        Args:
            nodes: Plan nodes. Dependency ids must refer to this list.
            context: Caller inputs closed over by each node runner.

        Returns:
            A compiled graph whose state is ``PlanState``.
        """
        depended_on = {dependency for node in nodes for dependency in node.depends_on}
        graph = StateGraph(PlanState)
        for node in nodes:
            graph.add_node(str(node.id), self._runner(node, context))
        for node in nodes:
            dependencies = _dependency_ids(node)
            if not dependencies:
                graph.add_edge(START, str(node.id))
            else:
                # A list of start nodes waits until every parent has finished.
                # Separate edges would start this node after the first parent.
                graph.add_edge(
                    [str(dependency) for dependency in dependencies],
                    str(node.id),
                )
            if node.id not in depended_on:
                graph.add_edge(str(node.id), END)
        return graph.compile()

    def _runner(self, node: QueryPlanNode, context: _CallContext):
        """Build the async LangGraph node function for one plan node.

        The returned function reads parent artifacts from the graph state,
        runs the node, and returns that node's artifact under its id. When
        timing is enabled, the node's wall-clock time is recorded even if
        the node raises.

        Args:
            node: Plan node this function executes.
            context: Caller inputs for retrieval and reasoning.

        Returns:
            An async function from ``PlanState`` to an artifacts update.
        """
        async def run(state: PlanState) -> dict[str, dict[int, NodeArtifact]]:
            """Execute this node and return its artifact under the node id.

            Args:
                state: Graph state containing finished parent artifacts.

            Returns:
                An artifacts update for this node.

            Raises:
                RuntimeError: If a dependency has not finished.
            """
            started = time.perf_counter()
            try:
                artifact = await self._run_node(node, state["artifacts"], context)
                return {"artifacts": {node.id: artifact}}
            finally:
                if context.timing is not None:
                    context.timing.add_node(time.perf_counter() - started)

        return run

    async def _run_node(
        self,
        node: QueryPlanNode,
        artifacts: dict[int, NodeArtifact],
        context: _CallContext,
    ) -> NodeArtifact:
        """Run one plan node after loading the artifacts it depends on.

        Args:
            node: Plan node to run. Retrieve nodes search. Every other type
                is a reasoning call.
            artifacts: Outputs of nodes that have already finished.
            context: Caller inputs for this query.

        Returns:
            The artifact stored for dependents and, for result nodes, streamed
            to the caller.

        Raises:
            RuntimeError: If a dependency has not produced an artifact.
        """
        parents = [_require_parent(artifacts, dependency) for dependency in _dependency_ids(node)]
        if node.node_type == "retrieve":
            return await self._retrieve(node, parents, context)
        return await self._reason(node, parents, context)

    async def _retrieve(
        self,
        node: QueryPlanNode,
        parents: list[NodeArtifact],
        context: _CallContext,
    ) -> NodeArtifact:
        """Retrieve context for one node and optionally synthesize a result.

        When the node has parents, their outputs are resolved into a standalone
        search and a grand search. The first search uses ``mix``. The evaluator
        may request further searches until the extra-retrieval budget is spent,
        the context is sufficient, or the decision cannot be followed. A result
        node then synthesizes an answer from the retrieved context and parent
        outputs. The node's subquery is replaced with the resolved search.

        Args:
            node: Retrieve node. Its ``subquery`` is updated in place.
            parents: Artifacts of the nodes this one depends on.
            context: Caller inputs, including keywords and timing.

        Returns:
            The node artifact, including unioned citations from parents and
            this retrieval.

        Raises:
            LightRAGAdapterError: If a retrieval fails.
            LLMServiceError: If search resolution, evaluation, or synthesis fails.
        """
        search = node.subquery
        grand_search = None
        if parents:
            standalone_search, grand_search = await self._timed_llm(
                context,
                self._resolve_search(node, parents),
                node,
                "resolve",
            )
            search = standalone_search

        logger.info(f"Search: {search} | Grand search: {grand_search}")
        # mode = await self._timed_llm(context, self._router.route(search), node, "route")
        mode = QueryMode.MIX
        attempts: list[RetrievalAttempt] = []
        retrieved = ""
        last_references: list[Reference] = []
        result: QueryResult | None = None
        extra_used = 0
        relevant_references: list[Reference] | None = None
        evaluation = None
        while True:
            attempt = len(attempts) + 1
            keywords = _search_keywords(context, root=not parents, first_search=not attempts)
            result = await self._timed_retrieval(
                context,
                self._adapter.query(
                    search,
                    mode=mode,
                    only_need_context=True,
                    user_prompt=None,
                    conversation_history=context.conversation_history,
                    include_references=True,
                    **keywords,
                ),
                node,
                f"retrieve {attempt}",
            )
            retrieved = result.response
            last_references = list(result.references or [])

            # with open(f"output_{context.user_query_id}_{node.id}_{time.time()}.txt", "w", encoding="utf-8") as f:
            #     f.write(f"User Query ID: {context.user_query_id}\n")
            #     f.write(f"Node ID: {node.id}\n")
            #     f.write(f"Node Type: {node.node_type}\n")
            #     f.write(f"Node Subquery: {grand_search or search}\n")
            #     f.write(f"Node Retrieved: {retrieved}\n")
            #     f.write(f"Node Last References: {last_references}\n")

            if extra_used >= self._max_extra_retrievals:
                break
            evaluation = await self._timed_llm(
                context,
                self._evaluator.evaluate(
                    subquery=search,
                    context=retrieved,
                    references=result.references,
                    parents=_upstream(parents),
                    attempts=attempts,
                    previous_mode=mode,
                ),
                node,
                f"evaluate {attempt}",
            )
            if evaluation is None:
                break
            relevant_references = list(evaluation.references) if evaluation.references else []
            attempts.append(
                RetrievalAttempt(
                    mode=mode.value,
                    outcome=_attempt_outcome(evaluation),
                )
            )
            if evaluation.decision != "RETRIEVE_MORE":
                break
            if evaluation.next_mode is None:
                break
            mode = evaluation.next_mode
            extra_used += 1

        assert result is not None
        output = retrieved
        if node.is_result_node:
            output = await self._timed_llm(
                context,
                self._synthesize(parents, retrieved, grand_search or search, context.user_query if context.only_one_result_node else None, 
                                 _union_references([parent.relevant_references for parent in parents] + [relevant_references or []])),
                node,
                "synthesize",
            )


        # with open(f"output_{node.id}.txt", "w") as f:
        #     f.write(f"Node ID: {node.id}\n")
        #     f.write(f"Node Type: {node.node_type}\n")
        #     f.write(f"Node Subquery: {grand_search or search}\n")
        #     f.write(f"Node Parent Subqueries: {_format_subqueries(parents)}\n")
        #     f.write(f"Node Parent Outputs: {_format_parents(parents)}\n")
        #     f.write(f"Node Output: {output}\n")
        #     f.write(f"Node References: {_union_references([parent.references for parent in parents] + [last_references])}\n")
        #     f.write(f"Node Is Result Node: {node.is_result_node}\n")
        #     f.write(f"Node Mode: {result.mode}\n")
        #     f.write(f"Node Response Time: {result.response_time}\n")

        node.subquery = grand_search or search
        return NodeArtifact(
            node_id=node.id,
            node_type=node.node_type,
            subquery=grand_search or search,
            output=output,
            parents=parents,
            references=_union_references(
                [parent.references for parent in parents] + [last_references]
            ),
            relevant_references=_union_references(
                [parent.relevant_references for parent in parents] + [relevant_references]
            ),
            is_result_node=node.is_result_node,
            mode=result.mode,
            response_time=result.response_time,
        )

    async def _resolve_search(
        self,
        node: QueryPlanNode,
        parents: list[NodeArtifact],
    ) -> tuple[str, str]:
        """Rewrite a dependent subquery into standalone and grand search strings.

        The cheap model sees the subquery and the parent subqueries and outputs.
        A missing field falls back to the original subquery.

        Args:
            node: Node whose subquery still contains references to parents.
            parents: Parent artifacts used to replace those references.

        Returns:
            The standalone search and the grand search. The grand search falls
            back to the standalone search when the model omits it.

        Raises:
            LLMServiceError: If the resolution call fails.
        """
        prompt = (
            f"Subquery:\n{node.subquery}\n\n"
            f"Parent subqueries:\n{_format_subqueries(parents)}\n\n"
            f"Parent outputs:\n{_format_parents(parents)}\n\n"
            "Return the JSON object with standalone_search and grand_search."
        )
        raw = await self._llm.complete_prompt(
            prompt,
            system_prompt=_RESOLVE_SYSTEM_PROMPT,
            model=self._llm.model_cheap,
            reasoning_effort="none",
            response_format={"type": "json_object"},
        )
        standalone_search, grand_search = _resolved_searches(_as_text(raw), node.subquery)
        logger.debug(f"Resolved standalone: {standalone_search}")
        logger.debug(f"Resolved grand: {grand_search}")
        return standalone_search, grand_search

    async def _synthesize(
        self,
        parents: list[NodeArtifact],
        retrieved: str,
        query: str,
        user_query: str | None,
        parents_relevant_references: list[Reference] | None = None,
    ) -> str:
        """Turn retrieved context and parent outputs into a user-facing answer.

        Parent context is appended when ancestors produced any. The cheap model
        returns JSON, which is formatted into the answer plus a references
        section.

        Args:
            parents: Ancestor artifacts included in the answer context.
            retrieved: Context returned by the latest retrieval.
            query: Node query the answer should address.
            user_query: Original user question. ``None`` omits it from the prompt.
            parents_relevant_references: Citations appended to the model's
                reference list when their titles are not already present.

        Returns:
            The formatted answer. Non-JSON model text is returned unchanged.

        Raises:
            LLMServiceError: If the synthesis call fails.
        """
        context = retrieved.strip() or "None."
        parent_context = _answer_context_recursive(parents)
        if parent_context != "":
            context = f"{context}\n\n{parent_context}"

        raw = await self._llm.complete_prompt(
            _answer_prompt(query, user_query, context),
            system_prompt=_ANSWER_SYSTEM_PROMPT,
            model=self._llm.model_cheap,
            reasoning_effort="none",
            response_format={"type": "json_object"},
        )
        return _format_synthesized_answer(_as_text(raw).strip(), parents_relevant_references)

    async def _reason(
        self,
        node: QueryPlanNode,
        parents: list[NodeArtifact],
        context: _CallContext,
    ) -> NodeArtifact:
        """Run one non-retrieval operation over parent outputs.

        Dependent nodes first resolve a standalone and grand search. A result
        node whose type is ``synthesize`` uses the answer prompt. Every other
        operation uses the reason prompt for that node type. The model JSON is
        formatted into the artifact output, and the node's subquery is replaced
        with the resolved search. A debug file is written for the call.

        Args:
            node: Reasoning node. Its ``subquery`` is updated in place.
            parents: Artifacts of the nodes this one depends on.
            context: Caller inputs, including the original user query.

        Returns:
            The node artifact. Citations are the union of the parents'
            citations. This node does not retrieve new ones.

        Raises:
            LLMServiceError: If search resolution or the reasoning call fails.
            Exception: Other completion failures are logged and re-raised.
        """
        search = node.subquery
        grand_search = None
        if parents:
            standalone_search, grand_search = await self._timed_llm(
                context,
                self._resolve_search(node, parents),
                node,
                "resolve",
            )
            search = standalone_search

        logger.info(f"Search: {search} | Grand search: {grand_search}")
        parents_text = _answer_context_recursive(parents) if parents else "None."
        synthesized = node.is_result_node and node.node_type == "synthesize"
        if synthesized:
            prompt = _answer_prompt(grand_search or search, context.user_query if context.only_one_result_node else None, _answer_context_recursive(parents))
            system_prompt = _ANSWER_SYSTEM_PROMPT
            completion_kwargs = {
                "reasoning_effort": "none",
                "timeout": 180,
                "num_retries": 2,
                "response_format": {"type": "json_object"},
            }
        else:
            audience = (
                "This node is a result. Write the answer the user will read."
                if node.is_result_node
                else "This node is not a result. Write the intermediate artifact for the next node."
            )
            prompt = (
                f"Original User Query:\n{context.user_query}\n\n"
                f"Node Query:\n{grand_search or search}\n\n"
                f"Node {node.id}\n"
                f"Operation type: {node.node_type}\n"
                f"{audience}\n"
                f"Parent outputs:\n{parents_text}\n\n"
                "Write the complete node output now while answering the Original User Query and the Node Query. "
                "Use only the parent outputs. "
                "If a required fact is absent, name what is missing instead of returning an empty reply."
            )
            system_prompt = _reason_system_prompt(node.node_type)
            completion_kwargs = {
                "reasoning_effort": "none",
                "max_completion_tokens": 10000,
                "timeout": 180,
                "num_retries": 2,
                "response_format": {"type": "json_object"},
            }

        try:
            raw = await self._timed_llm(
                context,
                self._llm.complete_prompt(
                    prompt,
                    system_prompt=system_prompt,
                    model=self._llm.model_cheap,
                    **completion_kwargs,
                ),
                node,
                "reason",
            )
        except Exception:
            logger.exception(
                "Reasoning call failed",
                node_id=node.id,
                node_type=node.node_type,
            )
            raise

        node.subquery = grand_search or search
        output = _format_synthesized_answer(_as_text(raw).strip(), _union_references([parent.relevant_references for parent in parents]))
        with open(f"output_{context.user_query_id}_{node.id}_{time.time()}.txt", "w", encoding="utf-8") as f:
            f.write(f"User Query ID: {context.user_query_id}\n")
            f.write(f"Node ID: {node.id}\n")
            f.write(f"Node Type: {node.node_type}\n")
            f.write(f"Node Subquery: {grand_search or search}\n")
            f.write(f"Node parent text: {parents_text}\n")
            f.write(f"Node Is Result Node: {node.is_result_node}\n")
            f.write(f"Node Output: {output}\n")
            f.write(f"Node All Retrieved References: {_union_references([parent.references for parent in parents])}\n")
            f.write(f"Node All Relevant References: {_union_references([parent.relevant_references for parent in parents])}\n")
        return NodeArtifact(
            node_id=node.id,
            node_type=node.node_type,
            subquery=node.subquery,
            output=output,
            parents=parents,
            references=_union_references([parent.references for parent in parents]),
            relevant_references=_union_references([parent.relevant_references for parent in parents]),
            is_result_node=node.is_result_node,
        )

    async def _timed_llm(self, context: _CallContext, awaitable, node: QueryPlanNode, step: str):
        """Time one wrapper LLM call, including network wait.

        Clears any response time left by an earlier task, awaits the call, and
        records wall-clock and provider time even when the call raises. Resolve
        steps store both search strings as the call detail. Route and evaluate
        steps append their result to the step name.

        Args:
            context: Caller inputs. Timing is skipped when ``timing`` is ``None``.
            awaitable: Awaitable LLM or router call.
            node: Plan node the call belongs to.
            step: Short step name, such as ``resolve`` or ``evaluate 1``.

        Returns:
            The awaited result.

        Raises:
            Exception: Whatever ``awaitable`` raises, after the timing record
                is written.
        """
        clear_reported_llm_seconds()
        started = time.perf_counter()
        result = None
        detail = None
        try:
            result = await awaitable
            if step == "route":
                step = f"{step} ({result})\n({node.subquery}):\n"
            elif step == "resolve" and isinstance(result, tuple) and len(result) == 2:
                standalone_search, grand_search = result
                detail = (
                    f"standalone: {' '.join(str(standalone_search).split())} | "
                    f"grand: {' '.join(str(grand_search).split())}"
                )
            elif step.startswith("evaluate") and result is not None:
                step = f"{step} ({result.next_mode}):\n"
            return result
        finally:
            self._record_call(
                context,
                node,
                step,
                time.perf_counter() - started,
                take_reported_llm_seconds(),
                detail,
            )

    async def _timed_retrieval(
        self,
        context: _CallContext,
        awaitable,
        node: QueryPlanNode,
        step: str,
    ) -> QueryResult:
        """Time one LightRAG retrieval.

        The recorded response time is ``QueryResult.response_time``, not a
        value stashed on the task.

        Args:
            context: Caller inputs. Timing is skipped when ``timing`` is ``None``.
            awaitable: Awaitable adapter query.
            node: Retrieve node the call belongs to.
            step: Short step name, such as ``retrieve 1``.

        Returns:
            The query result.

        Raises:
            LightRAGAdapterError: If the retrieval fails. The timing record is
                still written.
        """
        started = time.perf_counter()
        reported: float | None = None
        try:
            result = await awaitable
            if isinstance(result.response_time, (int, float)):
                reported = float(result.response_time)
            return result
        finally:
            self._record_call(context, node, step, time.perf_counter() - started, reported)

    def _record_call(
        self,
        context: _CallContext,
        node: QueryPlanNode,
        step: str,
        call_seconds: float,
        response_seconds: float | None,
        detail: str | None = None,
    ) -> None:
        """Add one timed DAG call when this query is collecting timings.

        Args:
            context: Caller inputs. Nothing is recorded when ``timing`` is ``None``.
            node: Plan node the call belongs to.
            step: Short step name stored on the timing record.
            call_seconds: Wall-clock seconds around the call.
            response_seconds: Provider-reported duration, or ``None``.
            detail: Extra text for the step, such as resolved search strings.
        """
        if context.timing is None:
            return
        context.timing.add_dag_llm(
            call_seconds,
            response_seconds,
            node_id=node.id,
            node_type=node.node_type,
            step=step,
            detail=detail,
        )


def _search_keywords(
    context: _CallContext,
    *,
    root: bool,
    first_search: bool,
) -> dict[str, list[str] | None]:
    """Choose the keyword lists forwarded to one retrieval.

    Args:
        context: Caller inputs that hold the rewriter keywords.
        root: Whether this node has no parents.
        first_search: Whether this is the node's first retrieval.

    Returns:
        The rewriter keywords for the first search of a root node. Later
        searches and dependent nodes pass ``None`` for both lists.
    """
    if root and first_search:
        return {
            "high_level_keywords": context.high_level_keywords,
            "low_level_keywords": context.low_level_keywords,
        }
    return {"high_level_keywords": None, "low_level_keywords": None}


def _upstream(parents: list[NodeArtifact]) -> list[UpstreamOutput]:
    """Copy parent artifacts into the evaluator's upstream-output shape.

    Args:
        parents: Parent node artifacts.

    Returns:
        One upstream output per parent, in the same order.
    """
    return [
        UpstreamOutput(node_id=parent.node_id, node_type=parent.node_type, output=parent.output)
        for parent in parents
    ]


def _answer_prompt(query: str, user_query: str | None, context: str) -> str:
    """Build the user message for the answer system prompt.

    Args:
        query: Node query, the question this call answers.
        user_query: Original user question. ``None`` omits that section.
        context: Retrieved and parent context.

    Returns:
        The labeled prompt sections.
    """
    return f"---Node Query---\n{query}\n\n" + (f"---Original User Query---\n{user_query}\n\n" if user_query else "") + f"---Context---\n{context}\n"


def _format_synthesized_answer(raw: str, parents_relevant_references: list[Reference] | None = None) -> str:
    """Turn a synthesized JSON answer into the answer plus a references section.

    Expected object: ``{"answer": "...", "references": ["<ref> <title>", ...]}``.
    Text that is not that object is returned unchanged.

    Args:
        raw: Model text.
        parents_relevant_references: Extra citations appended when their titles
            are not already listed.

    Returns:
        The answer text, with a ``###References`` section when any citation
        line was produced.
    """
    data = _json_object(raw)
    if not data or not isinstance(data.get("answer"), str):
        return raw
    answer = data["answer"].strip()
    lines = _synthesized_reference_lines(data.get("references"), parents_relevant_references)
    if not lines:
        return answer
    return f"{answer}\n\n###References\n" + "\n".join(lines)


def _synthesized_reference_lines(references: object, parents_relevant_references: list[Reference] | None = None) -> list[str]:
    """Build markdown citation lines from a synthesized references array.

    Args:
        references: Model value expected to be a list of ``"<id> <title>"``
            strings. Other types produce no lines.
        parents_relevant_references: Extra citations appended after the model
            list. Titles already seen are skipped, and new lines get the next
            numeric id.

    Returns:
        Lines of the form ``- [id] title``.
    """
    if not isinstance(references, list):
        return []
    lines: list[str] = []
    seen_titles: set[str] = set()
    last_index = 0
    for item in references:
        if not isinstance(item, str):
            continue
        ref, _, title = item.strip().partition(" ")
        if not ref:
            continue
        if title in seen_titles:
            continue
        seen_titles.add(title)
        title = title.strip()
        lines.append(f"- [{ref}] {title}" if title else f"- [{ref}]")
        last_index = int(ref)
    for reference in parents_relevant_references or []:
        title = _get_reference_title(reference, references)
        if title in seen_titles:
            continue
        seen_titles.add(title)
        last_index = last_index + 1
        lines.append(f"- [{last_index}] {title}")
    return lines


def _get_reference_title(reference: Reference, references: list[str]) -> str:
    """Choose a display title for one parent citation.

    Args:
        reference: Citation whose file path or id is the fallback title.
        references: Model reference strings of the form ``"<id> <title>"``.

    Returns:
        The title from the matching model string, otherwise the file path or
        reference id.
    """
    title = reference.file_path or reference.reference_id
    for item in references:
        if not isinstance(item, str):
            continue
        ref, _, title_from_ref_list = item.strip().partition(" ")
        if not ref:
            continue
        if ref == reference.reference_id:
            if title_from_ref_list:
                return title_from_ref_list
    return title


_KG_SECTION = re.compile(
    r"Knowledge Graph Data \((Entity|Relationship)\):\s*```(?:json)?\s*(.*?)```",
    re.IGNORECASE | re.DOTALL,
)
_CHUNK_SECTION = re.compile(
    r"Document Chunks\b[^\n]*\n+```(?:json)?\s*(.*?)```",
    re.IGNORECASE | re.DOTALL,
)


def _knowledge_graph_text(output: str) -> tuple[str, str]:
    """Extract entity and relationship JSON from a LightRAG context string.

    Args:
        output: Node output that may contain fenced knowledge-graph sections.

    Returns:
        Entity JSON blocks joined by newlines, and relationship JSON blocks
        joined the same way. Either string is empty when that section is absent.
    """
    entities: list[str] = []
    relations: list[str] = []
    for match in _KG_SECTION.finditer(output):
        body = match.group(2).strip()
        if not body:
            continue
        target = entities if match.group(1).lower() == "entity" else relations
        if body not in target:
            target.append(body)
    return "\n".join(entities), "\n".join(relations)

def _answer_context_recursive(parents: list[NodeArtifact]) -> str:
    """Build parent context for this node and every ancestor.

    Each node is included once: the immediate parents first, then their
    parents.

    Args:
        parents: Immediate parent artifacts.

    Returns:
        The joined context blocks, or an empty string when no parent
        contributes text.
    """
    sections: list[str] = []
    seen: set[int] = set()

    def walk(nodes: list[NodeArtifact]) -> None:
        """Append unseen parents, then walk their parents.

        Args:
            nodes: Parents to visit. Nodes already seen are skipped.
        """
        fresh: list[NodeArtifact] = []
        for parent in nodes:
            if parent.node_id in seen:
                continue
            seen.add(parent.node_id)
            fresh.append(parent)
        if not fresh:
            return
        block = _answer_context(fresh)
        if block:
            sections.append(block)
        for parent in fresh:
            walk(parent.parents)

    walk(parents)
    return "\n\n".join(sections)

def _answer_context(parents: list[NodeArtifact]) -> str:
    """Format parent passages and knowledge-graph blocks as parent outputs.

    Passages are grouped by source title. Knowledge-graph entity and
    relationship blocks are kept as fenced JSON. Output that is neither
    passages nor graph data is labeled as assembled from an earlier step.

    Args:
        parents: Parent artifacts to format.

    Returns:
        A ``Parent outputs`` section, or an empty string when ``parents`` is
        empty.
    """

    if not parents:
        return ""

    by_title: dict[str, list[str]] = {}
    order: list[str] = []
    extras: list[str] = []
    entity_blocks: list[str] = []
    relation_blocks: list[str] = []
    for parent in parents:
        entities, relations = _knowledge_graph_text(parent.output)
        if entities and entities not in entity_blocks:
            entity_blocks.append(entities)
        if relations and relations not in relation_blocks:
            relation_blocks.append(relations)
        passages = _passages_for_parent(parent)
        if passages:
            for line in passages:
                title, _, text = line.partition(": ")
                title = title or "unknown"
                if title not in by_title:
                    by_title[title] = []
                    order.append(title)
                if text and text not in by_title[title]:
                    by_title[title].append(text)
        elif parent.output.strip() and not entities and not relations:
            extras.append(parent.output.strip())
    chunks: list[str] = []
    listing: list[str] = []
    for index, title in enumerate(order, start=1):
        chunks.append(f"[{index}] {title}:\n" + "\n".join(by_title[title]))
        listing.append(f"[{index}] {title}")
    next_index = len(order) + 1
    for extra in extras:
        chunks.append(f"[{next_index}] Assembled from an earlier step\n{extra}")
        listing.append(f"[{next_index}] Assembled from an earlier step")
        next_index += 1
    if not chunks:
        chunk_section = "Document Chunks:\n\nNone.\n\nReference Document List:\n\nNone."
    else:
        chunk_section = (
            "Document Chunks (each [n] matches the Reference Document List):\n\n"
            + "\n\n".join(chunks)
            + "\n\nReference Document List:\n\n"
            + "\n".join(listing)
        )
    sections: list[str] = []
    if entity_blocks:
        sections.append(
            "Knowledge Graph Data (Entity):\n\n```json\n"
            + "\n".join(entity_blocks)
            + "\n```"
        )
    if relation_blocks:
        sections.append(
            "Knowledge Graph Data (Relationship):\n\n```json\n"
            + "\n".join(relation_blocks)
            + "\n```"
        )
    sections.append(chunk_section)
    return "Parent outputs:\n\n" + "\n\n".join(sections)


def _attempt_outcome(evaluation: Evaluation) -> str:
    """Summarize one evaluator decision for the next attempt prompt.

    Args:
        evaluation: Decision just produced.

    Returns:
        The decision, with missing information appended when the evaluation
        named any.
    """
    missing = "; ".join(evaluation.missing_information)
    if missing:
        return f"{evaluation.decision}. Missing: {missing}"
    return evaluation.decision


def _repeats_search(query: str, attempts: list[RetrievalAttempt]) -> bool:
    """Report whether a search string was already tried.

    Args:
        query: Candidate search string.
        attempts: Earlier attempts. Comparison ignores case and surrounding
            space. Attempts are expected to expose a ``query`` attribute.

    Returns:
        ``True`` when a previous attempt used the same search string.
    """
    folded = query.strip().casefold()
    return any(attempt.query.strip().casefold() == folded for attempt in attempts)


def _dependency_ids(node: QueryPlanNode) -> list[int]:
    """Return a node's dependency ids with duplicates removed.

    Args:
        node: Plan node.

    Returns:
        Dependency ids in first-seen order.
    """
    seen: list[int] = []
    for dependency in node.depends_on:
        if dependency not in seen:
            seen.append(dependency)
    return seen


def _require_parent(artifacts: dict[int, NodeArtifact], dependency: int) -> NodeArtifact:
    """Return the artifact a node depends on.

    Args:
        artifacts: Finished node outputs.
        dependency: Required parent id.

    Returns:
        The parent artifact.

    Raises:
        RuntimeError: If that id is not in ``artifacts``.
    """
    try:
        return artifacts[int(dependency)]
    except KeyError as exc:
        raise RuntimeError(f"Plan node is missing the output of node {dependency}") from exc


def _format_reason_parents(parents: list[NodeArtifact]) -> str:
    """Format parent text for a reason call, including every ancestor.

    A non-result retrieval stores the full LightRAG context. When that parent
    also has passage text, the passages are sent instead of the context dump.
    Each node is included once: the immediate parent, then that parent's
    parents, and so on.

    Args:
        parents: Immediate parent artifacts.

    Returns:
        The joined parent-context blocks.
    """
    blocks: list[str] = []
    seen: set[int] = set()

    def walk(nodes: list[NodeArtifact]) -> None:
        """Append each unseen parent's context, then walk that parent's parents.

        Args:
            nodes: Parents to visit. Nodes already seen are skipped.
        """
        for parent in nodes:
            if parent.node_id in seen:
                continue
            seen.add(parent.node_id)
            blocks.append(_answer_context([parent]))
            walk(parent.parents)

    walk(parents)
    return "\n\n".join(blocks)


def _passages_for_parent(parent: NodeArtifact) -> list[str]:
    """Return passage lines for one parent.

    LightRAG leaves ``Reference.content`` empty and puts the passage text in
    the output's Document Chunks block, keyed by ``reference_id``. That block
    is the source of the text. Reference ``content`` is used only when the
    output has no chunk block.

    Args:
        parent: Parent artifact.

    Returns:
        Lines of the form ``"<source>: <text>"``.
    """
    from_output = _passages_from_output(parent)
    if from_output:
        return from_output
    return _passage_lines(parent.references)


def _passages_from_output(parent: NodeArtifact) -> list[str]:
    """Read passage lines from a parent's Document Chunks block.

    Args:
        parent: Parent artifact whose output may contain chunk JSON.

    Returns:
        Lines of the form ``"<source>: <text>"``, ordered by the parent's
        references and then any remaining chunk ids. An output with no chunk
        block returns an empty list.
    """
    chunks = _output_chunks(parent.output)
    if not chunks:
        return []
    titles = {
        ref.reference_id: ref.file_path or ref.reference_id or "unknown"
        for ref in parent.references
        if ref.reference_id
    }
    lines: list[str] = []
    seen: set[str] = set()
    ordered_ids = [ref.reference_id for ref in parent.references if ref.reference_id]
    for ref_id in [*ordered_ids, *(ref_id for ref_id in chunks if ref_id not in ordered_ids)]:
        if ref_id in seen:
            continue
        seen.add(ref_id)
        source = titles.get(ref_id, ref_id)
        for text in chunks.get(ref_id, []):
            lines.append(f"{source}: {text}")
    return lines


def _output_chunks(output: str) -> dict[str, list[str]]:
    """Map reference ids to passage texts from a Document Chunks block.

    Args:
        output: Node output that may contain fenced chunk JSON.

    Returns:
        Reference id to the unique passage texts found for that id.
    """
    found: dict[str, list[str]] = {}
    for match in _CHUNK_SECTION.finditer(output):
        for item in _chunk_items(match.group(1)):
            ref_id = item.get("reference_id")
            text = _chunk_text(item)
            if ref_id is None or not text:
                continue
            key = str(ref_id)
            bucket = found.setdefault(key, [])
            if text not in bucket:
                bucket.append(text)
    return found


def _chunk_items(body: str) -> list[dict]:
    """Parse chunk objects from a Document Chunks JSON body.

    Args:
        body: JSON object, JSON array, or one JSON object per line.

    Returns:
        Chunk mappings. Blank text and unparseable lines are skipped.
    """
    stripped = body.strip()
    if not stripped:
        return []
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    items: list[dict] = []
    for line in stripped.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            items.append(item)
    return items


def _chunk_text(item: dict) -> str:
    """Read the passage text from one chunk object.

    Args:
        item: Chunk mapping whose ``content`` may be a string or a list of
            strings.

    Returns:
        The stripped text, or an empty string when content is missing.
    """
    content = item.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            part.strip() for part in content if isinstance(part, str) and part.strip()
        )
    return ""


def _passage_lines(references: list[Reference]) -> list[str]:
    """Build passage lines from citation content.

    Args:
        references: Citations whose ``content`` holds passage text.

    Returns:
        Lines of the form ``"<source>: <text>"``. Citations without content
        contribute nothing.
    """
    lines: list[str] = []
    for ref in references:
        source = ref.file_path or ref.reference_id or "unknown"
        for chunk in ref.content or []:
            text = chunk.strip()
            if text:
                lines.append(f"{source}: {text}")
    return lines


def _format_subqueries(parents: list[NodeArtifact]) -> str:
    """Format parent subqueries for a search-resolution prompt.

    Args:
        parents: Parent artifacts.

    Returns:
        One ``Node <id>: Subquery: ...`` block per parent, separated by blank
        lines.
    """
    blocks: list[str] = []
    for parent in parents:
        blocks.append(
            f"Node {parent.node_id}: Subquery: {parent.subquery}\n"
        )
    logger.info(f"Parent Subqueries (blocks): {blocks}")
    return "\n\n".join(blocks)

def _format_parents(parents: list[NodeArtifact]) -> str:
    """Format parent outputs and citations for a search-resolution prompt.

    Args:
        parents: Parent artifacts.

    Returns:
        One block per parent with its type, output, and citations.
    """
    blocks: list[str] = []
    for parent in parents:
        citations = "; ".join(_format_citation(ref) for ref in parent.references) or "none"
        blocks.append(
            f"Node {parent.node_id} ({parent.node_type})\n"
            f"Output:\n{parent.output}\n"
            f"Citations: {citations}"
        )
    return "\n\n".join(blocks)


def _format_citation(ref: Reference) -> str:
    """Format one citation as a source, optionally followed by its content.

    Args:
        ref: Citation. A missing path and id become ``unknown``.

    Returns:
        The source, or ``"<source>: <content>"`` when the citation has content.
    """
    source = ref.file_path or ref.reference_id or "unknown"
    if not ref.content:
        return source
    return f"{source}: {' '.join(ref.content)}"

def _union_references(groups: list[list[Reference]]) -> list[Reference]:
    """Merge citation lists, dropping exact duplicates.

    Args:
        groups: Citation lists. ``None`` and empty lists are skipped. A
            duplicate is the same id, file path, and content.

    Returns:
        Citations in first-seen order.
    """
    seen: set[tuple[str | None, str | None, tuple[str, ...]]] = set()
    merged: list[Reference] = []
    for group in groups:
        if not group:
            continue
        for ref in group:
            key = (ref.reference_id, ref.file_path, tuple(ref.content or []))
            if key in seen:
                continue
            seen.add(key)
            merged.append(ref)
    return merged


def _result_count(nodes: list[QueryPlanNode]) -> int:
    """Count plan nodes whose output is shown to the user.

    Args:
        nodes: Plan nodes.

    Returns:
        How many nodes have ``is_result_node`` set.
    """
    return sum(1 for node in nodes if node.is_result_node)


def _result_payloads(update: object) -> list[dict]:
    """Collect stream payloads for result nodes in one graph update.

    Args:
        update: LangGraph update mapping of node name to state delta.

    Returns:
        One payload per result artifact, with ``id``, ``response``, and
        serialized references. Non-mapping updates contribute nothing.
    """
    if not isinstance(update, dict):
        return []
    payloads: list[dict] = []
    for node_update in update.values():
        if not isinstance(node_update, dict):
            continue
        for artifact in (node_update.get("artifacts") or {}).values():
            if isinstance(artifact, NodeArtifact) and artifact.is_result_node:
                payloads.append(
                    {
                        "id": artifact.node_id,
                        "response": artifact.output,
                        "references": [ref.model_dump() for ref in artifact.references],
                    }
                )
    return payloads


def _as_text(raw: object) -> str:
    """Return model output as text.

    Args:
        raw: Model result. Strings are kept. Other objects are stringified.

    Returns:
        The text form of ``raw``.
    """
    return raw if isinstance(raw, str) else str(raw)


def _resolved_searches(raw: str, fallback: str) -> tuple[str, str]:
    """Read both search strings from a resolution response.

    Args:
        raw: Model text expected to be a JSON object.
        fallback: Subquery used when ``standalone_search`` is missing.

    Returns:
        The standalone search and the grand search. A missing grand search
        falls back to the standalone search.
    """
    data = _json_object(raw)
    standalone = _search_field(data, "standalone_search")
    grand = _search_field(data, "grand_search")
    standalone = standalone or fallback
    return standalone, grand or standalone


def _search_field(data: dict[str, object] | None, key: str) -> str:
    """Read one search string from a resolution object.

    Args:
        data: Parsed JSON object, or ``None``.
        key: Field name, ``standalone_search`` or ``grand_search``.

    Returns:
        The field with its whitespace collapsed, or an empty string when the
        object or field is missing or not a string.
    """
    if not data:
        return ""
    value = data.get(key)
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _json_object(text: str) -> dict[str, object] | None:
    """Parse one JSON object from model text.

    Args:
        text: Raw model output. A surrounding markdown fence is stripped, and
            the first ``{...}`` span is tried when the whole text is not JSON.

    Returns:
        The object, or ``None`` when no JSON object can be parsed.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
