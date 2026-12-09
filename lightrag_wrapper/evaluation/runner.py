"""Run native LightRAG and the agentic pipeline on an isolated index."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lightrag_wrapper.adapter import create_adapter
from lightrag_wrapper.config import LightRAGConfig, apply_llm_profile, get_config
from lightrag_wrapper.evaluation.datasets import EvalQuestion
from lightrag_wrapper.evaluation.judge import (
    JUDGE_SYSTEM_PROMPT,
    CombinedJudgment,
    Judgment,
    combine_judgments,
    parse_judgment,
    render_judge_prompt,
)
from lightrag_wrapper.evaluation.metrics import question_documents
from lightrag_wrapper.exceptions import LightRAGAdapterError, LLMServiceError
from lightrag_wrapper.llm.service import LLMService, close_llm_clients
from lightrag_wrapper.llm.usage import TokenUsage, begin_token_usage, take_token_usage
from lightrag_wrapper.models import QueryMode, QueryResult
from lightrag_wrapper.query_decomposer import QueryDecomposer
from lightrag_wrapper.query_decomposer.plan_cache import open_plan_cache
from lightrag_wrapper.query_executor import PlanExecutor
from lightrag_wrapper.query_timing import QueryTiming
from lightrag_wrapper.router import QueryModeRouter
from lightrag_wrapper.log import get_logger


logger = get_logger(__name__)

_retrieval_count: ContextVar[list[int] | None] = ContextVar("eval_retrieval_count", default=None)


@dataclass
class SystemRun:
    """Holds one system's answer and the measurements around it.

    Attributes:
        answer: Answer text. Empty when the run failed.
        references: Citations or evaluation reference payloads.
        latency_s: Wall-clock seconds for the run, including a failed run.
        retrievals: Number of adapter ``query`` calls counted for the run.
        usages: Token-usage records taken during the run.
        calls_by_component: Component name to how many timed calls it made.
        plan: Dumped plan nodes for an agentic run, including each node's
            original subquery. ``None`` for native runs and failed plans.
        error: Failure text. ``None`` when the run produced an answer.

    A failed run still keeps the latency, retrieval count, and usages collected
    before the exception.
    """

    answer: str
    references: list[Any]
    latency_s: float
    retrievals: int
    usages: list[TokenUsage]
    calls_by_component: dict[str, int] = field(default_factory=dict)
    plan: list[dict[str, Any]] | None = None
    error: str | None = None


@dataclass
class QuestionComparison:
    """Holds both answers, the combined judgment, and any question-level error.

    Attributes:
        question: Evaluation question that was compared.
        native: Native LightRAG run. ``None`` when it never started.
        agentic: Agentic pipeline run. ``None`` when it never started.
        judgment: Agreement across both presentation orders. ``None`` when
            judging did not finish.
        judge_usages: Token usage from the judge calls.
        error: Why the question could not finish. ``None`` on success.
        repeat: One-based repeat index. The default is the first repeat.

    An error on either system skips judging and is stored here.
    """

    question: EvalQuestion
    native: SystemRun | None
    agentic: SystemRun | None
    judgment: CombinedJudgment | None
    judge_usages: list[TokenUsage]
    error: str | None = None
    repeat: int = 1


class RetrievalCounter:
    """Counts ``query`` calls without changing the adapter's other methods.

    Attribute lookup other than ``query`` is forwarded to the wrapped adapter.
    The count is stored on a context variable so concurrent questions do not
    share a tally. The wrapper does not expose the inner adapter as a public
    attribute.
    """

    def __init__(self, inner: Any) -> None:
        """Wrap an adapter whose ``query`` calls should be counted.

        Args:
            inner: Adapter or another object with a ``query`` method. All other
                attributes are forwarded.
        """
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        """Forward an unknown attribute to the wrapped adapter.

        Args:
            name: Attribute name that was not found on this wrapper.

        Returns:
            The attribute from the wrapped adapter.

        Raises:
            AttributeError: If the wrapped adapter has no such attribute.
        """
        return getattr(self._inner, name)

    async def query(self, *args: Any, **kwargs: Any) -> Any:
        """Count one retrieval and forward it to the wrapped adapter.

        Args:
            *args: Positional arguments for the wrapped ``query``.
            **kwargs: Keyword arguments for the wrapped ``query``.

        Returns:
            Whatever the wrapped ``query`` returns.

        Raises:
            Exception: Whatever the wrapped ``query`` raises. The count is
                incremented before the call.
        """
        bucket = _retrieval_count.get()
        if bucket is not None:
            bucket[0] += 1
        return await self._inner.query(*args, **kwargs)


def isolated_config(
    base: LightRAGConfig,
    working_dir: Path,
    workspace: str = "evaluation",
    *,
    enable_rerank: bool | None = None,
) -> LightRAGConfig:
    """Isolate the working directory and workspace without changing the profile's mode.

    OpenAI stays embedded. Gemini stays on the LightRAG server.
    ``enable_rerank=False`` turns off LightRAG's reranker for every query in the
    run. ``None`` keeps the value already on ``base``. DAG images are disabled.

    Args:
        base: Configuration to copy.
        working_dir: Working directory for this evaluation index.
        workspace: LightRAG workspace name.
        enable_rerank: Override for the reranker. ``None`` keeps ``base``.

    Returns:
        A copied configuration with the evaluation paths applied.
    """
    update: dict[str, Any] = {
        "working_dir": str(working_dir),
        "workspace": workspace,
        "save_dag_visual": False,
    }
    if enable_rerank is not None:
        update["enable_rerank"] = enable_rerank
    return base.model_copy(update=update)


async def ingest_questions(questions: list[EvalQuestion], *, config: LightRAGConfig) -> int:
    """Ingest every unique passage for these questions.

    Args:
        questions: Questions whose documents should be indexed.
        config: Adapter configuration. The adapter is closed before return.

    Returns:
        How many unique passages were prepared for ingest.

    Raises:
        LightRAGAdapterError: If the adapter cannot be initialized.
    """
    adapter = create_adapter(config)
    try:
        await adapter.initialize()
        return await _ingest_questions(adapter, questions)
    finally:
        await adapter.aclose()
        await close_llm_clients()


async def compare_questions(
    questions: list[EvalQuestion],
    *,
    config: LightRAGConfig,
    judge_model: str,
    native_mode: QueryMode = QueryMode.MIX,
    concurrency: int = 2,
    repeats: int = 1,
) -> list[QuestionComparison]:
    """Ingest the sampled passages once, then compare each question ``repeats`` times.

    Questions in one repeat run together, limited by ``concurrency``. The next
    repeat starts only after that batch finishes. The adapter, plan cache, and
    LLM clients are closed before return.

    Args:
        questions: Questions to compare.
        config: Isolated evaluation configuration.
        judge_model: Model name used for both judge orders.
        native_mode: Retrieval mode for the native LightRAG answer.
        concurrency: Maximum questions running at once.
        repeats: How many times to compare the same questions.

    Returns:
        One comparison per question per repeat, with repeats in order.

    Raises:
        ValueError: If ``repeats`` is less than 1.
        LightRAGAdapterError: If the adapter cannot be initialized.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    adapter = RetrievalCounter(create_adapter(config))
    llm = LLMService(config)
    plan_cache = await open_plan_cache(config)
    try:
        await adapter.initialize()
        await _ingest_questions(adapter, questions)
        decomposer = QueryDecomposer(
            llm,
            adapter,
            save_dag_visual=False,
            plan_cache=plan_cache,
        )
        router = QueryModeRouter(llm)
        executor = PlanExecutor(llm, adapter, router)
        semaphore = asyncio.Semaphore(max(1, concurrency))

        async def _one(question: EvalQuestion, repeat_index: int) -> QuestionComparison:
            """Compare one question under the shared concurrency limit.

            Args:
                question: Question to compare.
                repeat_index: One-based repeat number stored on the result.

            Returns:
                The comparison for this repeat.
            """
            async with semaphore:
                comparison = await compare_question(
                    question,
                    native=lambda item: run_native(adapter, item, native_mode),
                    agentic=lambda item: run_agentic(
                        item,
                        decomposer=decomposer,
                        executor=executor,
                        router=router,
                    ),
                    judge=lambda item, left, right: judge_pair(
                        llm,
                        item,
                        left,
                        right,
                        model=judge_model,
                    ),
                )
                comparison.repeat = repeat_index
                return comparison

        results: list[QuestionComparison] = []
        for repeat_index in range(1, repeats + 1):
            pending = [
                asyncio.create_task(_one(question, repeat_index)) for question in questions
            ]
            try:
                batch = await asyncio.gather(*pending)
            finally:
                unfinished = [task for task in pending if not task.done()]
                for task in unfinished:
                    task.cancel()
                if unfinished:
                    await asyncio.gather(*unfinished, return_exceptions=True)
            results.extend(batch)
        return results
    finally:
        await adapter.aclose()
        await plan_cache.aclose()
        await close_llm_clients()


async def compare_question(
    question: EvalQuestion,
    *,
    native: Callable[[EvalQuestion], Awaitable[SystemRun]],
    agentic: Callable[[EvalQuestion], Awaitable[SystemRun]],
    judge: Callable[[EvalQuestion, SystemRun, SystemRun], Awaitable[tuple[CombinedJudgment | None, list[TokenUsage]]]],
) -> QuestionComparison:
    """Compare one question.

    Native and agentic answers are collected first. Judging runs only when
    both runs have no error. A runner exception is stored on the row instead
    of being raised.

    Args:
        question: Question to compare.
        native: Callable that produces the native run.
        agentic: Callable that produces the agentic run.
        judge: Callable that compares the two runs and returns a judgment plus
            judge token usage.

    Returns:
        The comparison. ``error`` is set when a run fails, judging fails, or
        the judge returns no usable comparison.
    """
    native_run: SystemRun | None = None
    agentic_run: SystemRun | None = None
    try:
        native_run = await native(question)
        agentic_run = await agentic(question)
        if native_run.error or agentic_run.error:
            return QuestionComparison(
                question=question,
                native=native_run,
                agentic=agentic_run,
                judgment=None,
                judge_usages=[],
                error=native_run.error or agentic_run.error,
            )
        judgment, judge_usages = await judge(question, native_run, agentic_run)
        error = None if judgment is not None else "The judge returned an unusable comparison."
        return QuestionComparison(
            question=question,
            native=native_run,
            agentic=agentic_run,
            judgment=judgment,
            judge_usages=judge_usages,
            error=error,
        )
    except (LightRAGAdapterError, LLMServiceError, RuntimeError, OSError) as exc:
        return QuestionComparison(
            question=question,
            native=native_run,
            agentic=agentic_run,
            judgment=None,
            judge_usages=[],
            error=str(exc),
        )


async def run_native(adapter: Any, question: EvalQuestion, mode: QueryMode) -> SystemRun:
    """Produce one native LightRAG answer.

    Args:
        adapter: Adapter whose ``query`` calls are measured.
        question: Question to ask.
        mode: Retrieval mode.

    Returns:
        The measured run. Adapter and LLM failures are stored on ``error``.
    """
    return await _measured(
        "native",
        lambda: adapter.query(question.question, mode=mode, only_need_context=False),
    )


async def run_agentic(
    question: EvalQuestion,
    *,
    decomposer: QueryDecomposer,
    executor: PlanExecutor,
    router: QueryModeRouter,
) -> SystemRun:
    """Run the query pipeline used when there is no conversation history.

    A missing plan falls back to one context-only retrieval. A plan is streamed
    and its original subqueries are saved beside the resolved ones.

    Args:
        question: Question to answer.
        decomposer: Decomposer that builds the plan.
        executor: Executor that streams the plan.
        router: Router kept for the same construction the API uses. This path
            does not call it when the plan is missing.

    Returns:
        The measured run, with the dumped plan attached when decomposition
        produced one.
    """
    timing = QueryTiming(query=question.question)
    captured_plan: dict[str, list[dict[str, Any]] | None] = {"plan": None}

    async def _answer() -> QueryResult:
        """Decompose and answer one question, saving the plan beside the result.

        Returns:
            A query result whose raw payload carries evaluation references and
            component call counts.

        Raises:
            LightRAGAdapterError: If retrieval fails.
            LLMServiceError: If a pipeline model call fails.
        """
        plan = await decomposer.decompose(question.question, None, timing=timing)
        if plan is None:
            mode = QueryMode.MIX
            result = await executor._adapter.query(
                question.question,
                mode=mode,
                only_need_context=True,
            )
            references = list(result.references or [])
            raw = dict(result.raw) if isinstance(result.raw, dict) else {}
            raw["evaluation_calls"] = _component_calls(timing)
            raw["evaluation_references"] = [item.model_dump() if hasattr(item, "model_dump") else item for item in references]
            return result.model_copy(update={"raw": raw})
        original_subqueries = {node.id: node.subquery for node in plan.nodes}
        parts: list[str] = []
        references: list[Any] = []
        try:
            async for event in executor.stream(
                plan.nodes,
                user_query=question.question,
                timing=timing,
                user_query_id=question.id,
            ):
                if event.get("response"):
                    parts.append(str(event["response"]))
                references.extend(event.get("references") or [])
            return QueryResult(
                response="\n\n".join(parts),
                mode=QueryMode.MIX,
                references=[],
                raw={
                    "evaluation_references": references,
                    "evaluation_calls": _component_calls(timing),
                },
            )
        finally:
            # Stream replaces dependent subqueries in place. Save both wordings.
            dumped: list[dict[str, Any]] = []
            for node in plan.nodes:
                row = node.model_dump(by_alias=True)
                row["original_subquery"] = original_subqueries[node.id]
                dumped.append(row)
            captured_plan["plan"] = dumped

    run = await _measured("agentic", _answer)
    run.plan = captured_plan["plan"]
    return run


async def judge_pair(
    llm: LLMService,
    question: EvalQuestion,
    native: SystemRun,
    agentic: SystemRun,
    *,
    model: str,
) -> tuple[CombinedJudgment | None, list[TokenUsage]]:
    """Judge both presentation orders with the same model and prompt.

    Args:
        llm: LLM client used for both judge calls.
        question: Question the answers address.
        native: Native system run.
        agentic: Agentic system run.
        model: Judge model name.

    Returns:
        The combined judgment and the judge token usages. The judgment is
        ``None`` when either order cannot be parsed. Usages are returned in
        both cases.
    """
    begin_token_usage()
    try:
        first = await _one_judgment(
            llm,
            question.question,
            agentic.answer,
            native.answer,
            agentic_first=True,
            model=model,
        )
        second = await _one_judgment(
            llm,
            question.question,
            native.answer,
            agentic.answer,
            agentic_first=False,
            model=model,
        )
    finally:
        usages = take_token_usage()
    if first is None or second is None:
        return None, usages
    return combine_judgments(first, second), usages


async def _one_judgment(
    llm: LLMService,
    question: str,
    answer_1: str,
    answer_2: str,
    *,
    agentic_first: bool,
    model: str,
) -> Judgment | None:
    """Judge one presentation order.

    Args:
        llm: LLM client.
        question: Question both answers address.
        answer_1: Answer presented as Answer 1.
        answer_2: Answer presented as Answer 2.
        agentic_first: Whether ``answer_1`` is the agentic answer.
        model: Judge model name.

    Returns:
        The parsed judgment, or ``None`` when the model text is not a usable
        judgment.
    """
    raw = await llm.complete_prompt(
        render_judge_prompt(question, answer_1, answer_2),
        system_prompt=JUDGE_SYSTEM_PROMPT,
        model=model,
        response_format={"type": "json_object"},
        reasoning_effort="none",
    )
    if not isinstance(raw, str):
        return None
    return parse_judgment(raw, agentic_first=agentic_first)


async def _measured(label: str, call: Callable[[], Awaitable[Any]]) -> SystemRun:
    """Time one system call and collect its token usage and retrieval count.

    Args:
        label: System name prefixed to a stored error.
        call: Awaitable factory that returns a query result.

    Returns:
        A successful run, or a run whose ``error`` contains ``label`` and the
        exception text. Adapter, LLM, runtime, and OS errors are caught.
    """
    begin_token_usage()
    _retrieval_count.set([0])
    started = time.perf_counter()
    try:
        result = await call()
    except (LightRAGAdapterError, LLMServiceError, RuntimeError, OSError) as exc:
        return SystemRun(
            answer="",
            references=[],
            latency_s=time.perf_counter() - started,
            retrievals=_take_retrievals(),
            usages=take_token_usage(),
            error=f"{label}: {exc}",
        )
    latency = time.perf_counter() - started
    usages = take_token_usage()
    retrievals = _take_retrievals()
    references, calls = _references_and_calls(result)
    return SystemRun(
        answer=getattr(result, "response", "") or "",
        references=references,
        latency_s=latency,
        retrievals=retrievals,
        usages=usages,
        calls_by_component=calls,
    )


def _references_and_calls(result: Any) -> tuple[list[Any], dict[str, int]]:
    """Read evaluation references and component call counts from a result.

    Args:
        result: Query result. Agentic results store both values on ``raw``.
            A native result uses its references and counts one query call.

    Returns:
        The reference list and the component call counts.
    """
    raw = getattr(result, "raw", None)
    if isinstance(raw, dict) and "evaluation_calls" in raw:
        return list(raw.get("evaluation_references") or []), dict(raw["evaluation_calls"])
    references = getattr(result, "references", None) or []
    return list(references), {"query": 1}


def _component_calls(timing: QueryTiming) -> dict[str, int]:
    """Count rewriter, decomposer, and DAG steps recorded for one question.

    Args:
        timing: Timings collected while the agentic pipeline ran.

    Returns:
        Component or step name to how many calls it made. A DAG step name is
        the first word before a space or parenthesis.
    """
    counts: dict[str, int] = {}
    if timing.rewriter_calls_s:
        counts["rewriter"] = len(timing.rewriter_calls_s)
    if timing.decomposer_calls_s:
        counts["decomposer"] = len(timing.decomposer_calls_s)
    for call in timing.dag_calls:
        name = call.step.split(" ", 1)[0].split("(", 1)[0].strip() or call.node_type
        counts[name] = counts.get(name, 0) + 1
    return counts


def _take_retrievals() -> int:
    """Return and clear the retrieval count for the current task.

    Returns:
        The counted adapter ``query`` calls, or ``0`` when counting was not
        started.
    """
    bucket = _retrieval_count.get()
    _retrieval_count.set(None)
    if not bucket:
        return 0
    return bucket[0]


async def _ingest_questions(adapter: Any, questions: list[EvalQuestion]) -> None:
    """Prepare the unique passages for these questions.

    Duplicate title-and-text pairs are kept once. The adapter argument is
    accepted so a later change can send the batch. The current body counts
    the passages and does not call the adapter.

    Args:
        adapter: Adapter that would receive the documents.
        questions: Questions whose documents are collected.

    Returns:
        How many unique passages were prepared.
    """
    texts: list[str] = []
    sources: list[str] = []
    seen: set[str] = set()
    for question in questions:
        for index, passage in enumerate(question_documents(question), start=1):
            key = f"{passage.title}\n{passage.text}"
            if key in seen:
                continue
            seen.add(key)
            texts.append(passage.text)
            title = passage.title or f"{question.id}-{index}"
            sources.append(title)
    if texts:
        print(f"\n\nIngesting {len(texts)} passages for question {question.id}\n\n")
        # await adapter.ingest_texts(texts, sources=sources, wait=True)
    return len(texts)


async def load_isolated_config(
    working_dir: Path,
    workspace: str = "evaluation",
    *,
    enable_rerank: bool | None = None,
    model_profile: str | None = None,
) -> LightRAGConfig:
    """Load the process configuration for one evaluation run.

    ``model_profile`` selects the OpenAI or Gemini overlay and replaces LLM
    settings already in the process. The profile's mode is kept.

    Args:
        working_dir: Working directory for this evaluation index.
        workspace: LightRAG workspace name.
        enable_rerank: Override for the reranker. ``None`` keeps the loaded value.
        model_profile: ``openai`` or ``gemini``. ``None`` keeps the current profile.

    Returns:
        The isolated configuration.

    Raises:
        RuntimeError: If the requested profile did not load.
        ValueError: If ``model_profile`` is not supported.
    """
    selected = apply_llm_profile(model_profile) if model_profile else None
    config = isolated_config(
        await get_config(),
        working_dir,
        workspace=workspace,
        enable_rerank=enable_rerank,
    )
    if selected and config.llm_profile != selected:
        raise RuntimeError(
            f"--model-profile {selected} did not load. "
            f"The configuration is {config.llm_profile} "
            f"({config.llm_binding}, {config.llm_model_cheap})."
        )
    return config
