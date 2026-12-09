"""LLM-backed rewriter that turns a user turn into a retrieval query and keywords."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from lightrag_wrapper.exceptions import LLMServiceError
from lightrag_wrapper.log import get_logger
from lightrag_wrapper.llm.service import LLMService
from lightrag_wrapper.query_rewriter.rewrite_prompt import SYSTEM_PROMPT
from lightrag_wrapper.query_timing import QueryTiming

logger = get_logger(__name__)

# LightRAG /query rejects longer lists and longer individual keywords.
_MAX_KEYWORDS = 64
_MAX_KEYWORD_CHARS = 512


@dataclass(frozen=True)
class RewrittenQuery:
    """Holds the retrieval query and keywords produced by the rewriter.

    Attributes:
        rewritten_query: Self-contained retrieval query. Falls back to the
            original question when the model omits it.
        high_level_keywords: Broad concepts passed to LightRAG. At most 64
            unique items, each truncated to 512 characters.
        low_level_keywords: Concrete entities and terms, with the same limits.
        is_context_dependent: Whether conversation history was required to
            interpret the question.
        ambiguities: Unresolved references the model refused to guess.
        confidence: Model confidence from 0 to 1. Non-numeric values become 0.

    Instances are frozen. A failed rewrite still returns an instance whose
    query is the original text and whose lists are empty.
    """

    rewritten_query: str
    high_level_keywords: list[str] = field(default_factory=list)
    low_level_keywords: list[str] = field(default_factory=list)
    is_context_dependent: bool = False
    ambiguities: list[str] = field(default_factory=list)
    confidence: float = 0.0


class QueryRewriter:
    """Rewrites a user turn into a retrieval query and keyword lists.

    The rewriter has no public attributes. The LLM client is fixed at
    construction. A blank query, an LLM error, or an unusable payload returns
    the original text with empty keyword lists instead of raising.
    """

    def __init__(self, llm: LLMService) -> None:
        """Store the LLM client used for rewriting.

        Args:
            llm: LLM client. Rewriting calls its cheap model.
        """
        self._llm = llm

    async def rewrite(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
        *,
        timing: QueryTiming | None = None,
    ) -> RewrittenQuery:
        """Return a retrieval query and keyword lists for ``query``.

        Conversation history is included only so the model can resolve
        references. The call duration is recorded on ``timing`` even when the
        model fails.

        Args:
            query: Current user question.
            conversation_history: Earlier turns, each with ``role`` and
                ``content``. ``None`` sends an empty history.
            timing: Per-query timing record. ``None`` skips timing.

        Returns:
            The parsed rewrite, or a fallback that keeps the stripped query.
        """
        cleaned = query.strip()
        if not cleaned:
            return _fallback(query)

        user_prompt = _render_input(cleaned, conversation_history)
        started = time.perf_counter()
        try:
            raw = await self._llm.complete_prompt(
                user_prompt,
                system_prompt=SYSTEM_PROMPT,
                response_format={"type": "json_object"},
                model=self._llm.model_cheap,
                reasoning_effort="none",
            )
        except LLMServiceError as exc:
            logger.warning(
                "Query rewriter LLM call failed; using the original query",
                error=str(exc),
            )
            return _fallback(cleaned)
        finally:
            if timing is not None:
                timing.add_rewriter_call(time.perf_counter() - started)

        parsed = _parse_rewrite(raw if isinstance(raw, str) else str(raw), cleaned)
        if parsed is None:
            logger.warning(
                "Query rewriter returned an unusable payload; using the original query",
                payload=raw,
            )
            return _fallback(cleaned)

        logger.info(
            "Query rewriter produced a retrieval query",
            rewritten_query=parsed.rewritten_query[:120],
            high_level_keywords=parsed.high_level_keywords,
            low_level_keywords=parsed.low_level_keywords,
        )
        return parsed


def _render_input(
    query: str,
    conversation_history: list[dict[str, str]] | None,
) -> str:
    """Inject the current query and conversation history into the user prompt.

    Args:
        query: Current user question, already stripped.
        conversation_history: Earlier turns. ``None`` or an empty list becomes
            the text ``(none)``.

    Returns:
        The user message sent to the rewriter model.
    """
    if conversation_history:
        lines: list[str] = []
        for message in conversation_history:
            role = str(message.get("role") or "user").strip() or "user"
            content = str(message.get("content") or "").strip()
            lines.append(f"{role}: {content}")
        history = "\n".join(lines) if lines else "(none)"
    else:
        history = "(none)"
    return f"Conversation history:\n{history}\n\nCurrent user query:\n{query}"


def _fallback(query: str) -> RewrittenQuery:
    """Build a rewrite that keeps the original query and no keywords.

    Args:
        query: Question text. It is stripped.

    Returns:
        A rewrite with empty keyword and ambiguity lists and zero confidence.
    """
    return RewrittenQuery(rewritten_query=query.strip())


def _parse_rewrite(raw: str, original_query: str) -> RewrittenQuery | None:
    """Parse a rewriter JSON object.

    Args:
        raw: Model text.
        original_query: Question used when ``rewritten_query`` is missing or blank.

    Returns:
        The rewrite, or ``None`` when the text is not a JSON object.
    """
    payload = _extract_json_object(raw)
    if payload is None:
        return None

    rewritten = payload.get("rewritten_query")
    if not isinstance(rewritten, str) or not rewritten.strip():
        rewritten_query = original_query
    else:
        rewritten_query = rewritten.strip()

    return RewrittenQuery(
        rewritten_query=rewritten_query,
        high_level_keywords=_keyword_list(payload.get("high_level_keywords")),
        low_level_keywords=_keyword_list(payload.get("low_level_keywords")),
        is_context_dependent=bool(payload.get("is_context_dependent")),
        ambiguities=_string_list(payload.get("ambiguities")),
        confidence=_confidence(payload.get("confidence")),
    )


def _keyword_list(value: Any) -> list[str]:
    """Normalize a keyword field to a short unique list.

    Args:
        value: A string, a list of strings, or another value.

    Returns:
        Unique keywords in first-seen order, each truncated to 512 characters,
        with at most 64 items. Comparison is case-insensitive.
    """
    keywords = _string_list(value)
    trimmed = [item[:_MAX_KEYWORD_CHARS] for item in keywords if item]
    # Preserve order while dropping duplicates.
    seen: set[str] = set()
    unique: list[str] = []
    for item in trimmed:
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique[:_MAX_KEYWORDS]


def _string_list(value: Any) -> list[str]:
    """Coerce a model field into a list of non-empty strings.

    Args:
        value: A string split on newlines, commas, and semicolons, a list, or
            another value.

    Returns:
        Stripped strings. Non-strings and blank items are dropped. A non-list,
        non-string value becomes an empty list.
    """
    if isinstance(value, str):
        value = [part.strip() for part in re.split(r"[\n,;]+", value)]
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if text:
            items.append(text)
    return items


def _confidence(value: Any) -> float:
    """Clamp a model confidence value to the range 0 through 1.

    Args:
        value: Candidate confidence. Booleans and non-numbers are rejected.

    Returns:
        The clamped float, or ``0.0`` when ``value`` is not numeric.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return min(1.0, max(0.0, float(value)))


def _extract_json_object(text: str) -> dict[str, Any] | None:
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
