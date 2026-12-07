"""Judge one LightRAG retrieval and decide whether to search again."""

from __future__ import annotations

import json
import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from lightrag_wrapper.answer_evaluator.evaluator_prompt import SYSTEM_PROMPT
from lightrag_wrapper.exceptions import LLMServiceError
from lightrag_wrapper.llm.service import LLMService
from lightrag_wrapper.log import get_logger
from lightrag_wrapper.models import QueryMode, Reference

logger = get_logger(__name__)

_DECISIONS = frozenset({"SUFFICIENT", "RETRIEVE_MORE", "CANNOT_ANSWER"})
_MODE_RANK = {
    QueryMode.NAIVE: 1,
    QueryMode.LOCAL: 2,
    QueryMode.HYBRID: 3,
    QueryMode.MIX: 4,
}
_CLAIM_STATUSES = frozenset({"SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED"})
_CONFLICTS = frozenset({"resolved", "unresolved"})
_RETRY_MODES = frozenset(
    {
        QueryMode.NAIVE,
        QueryMode.LOCAL,
        QueryMode.GLOBAL,
        QueryMode.HYBRID,
        QueryMode.MIX,
    }
)


@dataclass(frozen=True)
class UpstreamOutput:
    """A parent node's output. It is context for the subquery, not evidence."""

    node_id: int
    node_type: str
    output: str


@dataclass(frozen=True)
class RetrievalAttempt:
    """One earlier search for this same node."""

    mode: str
    outcome: str


@dataclass(frozen=True)
class ClaimAssessment:
    """One material claim and how this call's evidence treats it."""

    claim: str
    status: str
    evidence_ids: tuple[str, ...]
    conflict: str | None


@dataclass(frozen=True)
class Evaluation:
    """A usable evaluator decision."""

    decision: str
    next_mode: QueryMode | None
    missing_information: list[str]
    claims: tuple[ClaimAssessment, ...]
    references: tuple[Reference, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return values that ``json.dumps`` can encode."""
        return {
            "decision": self.decision,
            "next_mode": None if self.next_mode is None else self.next_mode.value,
            "missing_information": list(self.missing_information),
            "claims": [
                {
                    "claim": claim.claim,
                    "status": claim.status,
                    "evidence_ids": list(claim.evidence_ids),
                    "conflict": claim.conflict,
                }
                for claim in self.claims
            ],
            "references": [reference.model_dump() for reference in self.references],
        }


class AnswerEvaluator:
    """Ask the LLM whether the context retrieved for one node is enough."""

    def __init__(self, llm: LLMService) -> None:
        self._llm = llm

    async def evaluate(
        self,
        *,
        subquery: str,
        context: str,
        references: list[Reference] | None,
        previous_mode: QueryMode,
        parents: list[UpstreamOutput],
        attempts: list[RetrievalAttempt],
    ) -> Evaluation | None:
        """Return a decision, or None when the model output cannot be followed."""
        prompt = _render_prompt(
            subquery=subquery,
            context=context,
            references=references or [],
            parents=parents,
            attempts=attempts,
            previous_mode=previous_mode,
        )
        try:
            raw = await self._llm.complete_prompt(
                prompt,
                system_prompt=SYSTEM_PROMPT,
                response_format={"type": "json_object"},
                model=self._llm.model_cheap,
                reasoning_effort="none",
            )
        except LLMServiceError as exc:
            logger.warning("Retrieval evaluator LLM call failed", error=str(exc))
            return None

        used_modes = {previous_mode.value, *(attempt.mode for attempt in attempts)}
        evaluation = parse_evaluation(
            raw if isinstance(raw, str) else str(raw),
            used_modes=used_modes,
            references=references or [],
        )
        if evaluation is None:
            logger.warning("Retrieval evaluator returned an unusable decision", payload=raw)
            return None
        logger.info(
            "Retrieval evaluator decided",
            decision=evaluation.decision,
            subquery=subquery[:120],
        )
        return evaluation


def parse_evaluation(
    raw: str,
    *,
    used_modes: Collection[str] | None = None,
    references: list[Reference] | None = None,
) -> Evaluation | None:
    """Parse one evaluator JSON object. Return None when it cannot be followed.

    The decision is the one the claims require. A covered subquery is
    ``SUFFICIENT``. An uncovered subquery cannot stay ``SUFFICIENT``.
    """
    payload = _extract_json_object(raw)
    if payload is None:
        return None

    stated = _token(payload.get("decision"))
    if stated not in _DECISIONS:
        return None
    action = payload.get("next_action")
    if not isinstance(action, dict) or _token(action.get("type")) != stated:
        return None
    claims = _claims(payload.get("claims"))
    if claims is None:
        return None

    missing = _missing_information(payload.get("missing_information"))
    mode = _retry_mode(action.get("mode"))
    decided = _decision_from_claims(
        stated,
        claims,
        mode=mode,
        used_modes=frozenset(used_modes or ()),
    )
    if decided is None:
        return None
    decision, next_mode = decided

    return Evaluation(
        decision=decision,
        next_mode=next_mode,
        missing_information=missing,
        claims=claims,
        references=_relevant_references(payload.get("references"), references or []) if decision == "SUFFICIENT" else (),
    )


def _render_prompt(
    *,
    subquery: str,
    context: str,
    references: list[Reference],
    parents: list[UpstreamOutput],
    attempts: list[RetrievalAttempt],
    previous_mode: QueryMode,
) -> str:
    return (
        f"SUBQUERY:\n{subquery}\n\n"
        f"RETRIEVED EVIDENCE:\n{_format_evidence(references, context)}\n\n"
        f"PREVIOUS RETRIEVAL MODE:\n{previous_mode}\n\n"
        f"PARENT OUTPUTS:\n{_format_parents(parents)}\n\n"
        f"PREVIOUS ATTEMPTS:\n{_format_attempts(attempts)}\n\n"
    )


def _format_evidence(references: list[Reference], context: str) -> str:
    """One evidence line per retrieved reference.

    Chunk text stays on the line when the reference has it. A reference list
    with ids and file paths but no chunk text still names those references,
    and the passage text follows as RETRIEVED CONTEXT.
    """
    lines: list[str] = []
    for reference in references:
        if reference.reference_id is None and reference.file_path is None:
            continue
        chunks = [chunk.strip() for chunk in reference.content or [] if chunk and chunk.strip()]
        if chunks:
            for chunk in chunks:
                lines.append(_evidence_line(len(lines) + 1, reference, chunk))
            continue
    if not lines:
        #  return f'[1] Reference-ID(None), File-path(None), Content("{_escape_evidence(context)}")'
        return ""
    body = "\n".join(lines)
    return body


def _evidence_line(index: int, reference: Reference, content: str | None) -> str:
    line = (
        f"[{index}] Reference-ID({_evidence_value(reference.reference_id)}), "
        f"File-path({_evidence_value(reference.file_path)})"
    )
    if content is not None:
        line += f', Content("{_escape_evidence(content)}")'
    return line


def _evidence_value(value: str | None) -> str:
    if value is None:
        return "None"
    return f'"{_escape_evidence(value)}"'


def _escape_evidence(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _format_parents(parents: list[UpstreamOutput]) -> str:
    if not parents:
        return "None."
    return "\n\n".join(
        f"[Upstream node {parent.node_id}, {parent.node_type}] {parent.output}"
        for parent in parents
    )


def _format_attempts(attempts: list[RetrievalAttempt]) -> str:
    if not attempts:
        return "None."
    lines: list[str] = []
    for index, attempt in enumerate(attempts, start=1):
        lines.append(
            f'{index}. Outcome: {attempt.outcome}, Mode: {attempt.mode}'
        )
    return "\n".join(lines)


def _claims(value: object) -> tuple[ClaimAssessment, ...] | None:
    if not isinstance(value, list) or not value:
        return None
    claims: list[ClaimAssessment] = []
    for item in value:
        claim = _claim(item)
        if claim is None:
            return None
        claims.append(claim)
    return tuple(claims)


def _claim(value: object) -> ClaimAssessment | None:
    if not isinstance(value, dict):
        return None
    text = value.get("claim")
    if not isinstance(text, str) or not text.strip():
        return None
    status = _token(value.get("status"))
    if status not in _CLAIM_STATUSES:
        return None
    evidence_ids = _evidence_ids(value.get("evidence_ids"))
    if evidence_ids is None:
        return None
    conflict = _conflict(value.get("conflict"))
    if status == "CONTRADICTED" and conflict is None:
        conflict = "unresolved"
    if status != "CONTRADICTED":
        conflict = None
    return ClaimAssessment(
        claim=text.strip(),
        status=status,
        evidence_ids=evidence_ids,
        conflict=conflict,
    )


def _evidence_ids(value: object) -> tuple[str, ...] | None:
    if value is None:
        return ()
    if not isinstance(value, list):
        return None
    ids: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            return None
        ids.append(item.strip())
    return tuple(ids)


def _conflict(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    conflict = value.strip().lower()
    if conflict not in _CONFLICTS:
        return None
    return conflict


def _claim_is_covered(claim: ClaimAssessment) -> bool:
    if claim.status == "SUPPORTED" and claim.evidence_ids:
        return True
    return claim.status == "CONTRADICTED" and claim.conflict == "resolved"


def _decision_from_claims(
    stated: str,
    claims: tuple[ClaimAssessment, ...],
    *,
    mode: QueryMode | None,
    used_modes: frozenset[str],
) -> tuple[str, QueryMode | None] | None:
    """Return the decision the claims allow, or None when a retry cannot be followed."""
    if all(_claim_is_covered(claim) for claim in claims):
        return "SUFFICIENT", None
    if stated != "RETRIEVE_MORE":
        return "CANNOT_ANSWER", None
    if mode is None:
        return None
    if mode.value in used_modes or _lower_than_a_used_mode(mode, used_modes):
        return "CANNOT_ANSWER", None
    return "RETRIEVE_MORE", mode


def _lower_than_a_used_mode(mode: QueryMode, used_modes: frozenset[str]) -> bool:
    """A lower ladder mode after a higher one is not another search. ``global`` is off the ladder."""
    rank = _MODE_RANK.get(mode)
    if rank is None:
        return False
    for used in used_modes:
        try:
            used_mode = QueryMode(used)
        except ValueError:
            continue
        used_rank = _MODE_RANK.get(used_mode)
        if used_rank is not None and used_rank > rank:
            return True
    return False


def _relevant_references(value: object, available: list[Reference]) -> tuple[Reference, ...]:
    """Reference objects named by a sufficient evaluation.

    Each item has the form ``[n]: Reference-ID(...), File-path(...)``.
    The content is copied from the retrieved reference with the same id and file path.
    An unquoted ``None`` for the reference id or file path is a missing value.
    """
    if not isinstance(value, list):
        return ()
    references: list[Reference] = []
    for item in value:
        reference = _reference_from_text(item, available)
        if reference is not None:
            references.append(reference)
    return tuple(references)


def _reference_from_text(value: object, available: list[Reference]) -> Reference | None:
    if not isinstance(value, str):
        return None
    parsed = _parse_reference_text(value.strip())
    if parsed is None:
        return None
    reference_id, file_path = parsed
    source = _matching_reference(available, reference_id, file_path)
    content = list(source.content) if source is not None and source.content else None
    return Reference(
        reference_id=reference_id,
        file_path=file_path,
        content=content,
    )


def _parse_reference_text(text: str) -> tuple[str | None, str | None] | None:
    """Read index, Reference-ID, and File-path. A trailing Content(...) is ignored."""
    if not text.startswith("[") or "]" not in text:
        return None
    rest = text[text.index("]") + 1 :].lstrip()
    if rest.startswith(":"):
        rest = rest[1:].lstrip()
    reference_id = _labeled_value(rest, "Reference-ID")
    file_path = _labeled_value(rest, "File-path")
    if reference_id is _ABSENT or file_path is _ABSENT:
        return None
    return reference_id, file_path


_ABSENT = object()


def _labeled_value(text: str, label: str) -> str | None | object:
    marker = f"{label}("
    start = text.lower().find(marker.lower())
    if start < 0:
        return _ABSENT
    value = _read_paren_value(text, start + len(marker))
    if value is None:
        return _ABSENT
    return _missing_or_text(value)


def _read_paren_value(text: str, start: int) -> str | None:
    """Value inside the parentheses that begin at ``start``."""
    if start >= len(text):
        return None
    if text[start] in {'"', "'"}:
        quote = text[start]
        chars: list[str] = []
        index = start + 1
        while index < len(text):
            char = text[index]
            if char == "\\" and index + 1 < len(text):
                chars.append(text[index + 1])
                index += 2
                continue
            if char == quote:
                return "".join(chars)
            chars.append(char)
            index += 1
        return None
    depth = 1
    index = start
    while index < len(text):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return text[start:index]
        index += 1
    return None


def _matching_reference(
    available: list[Reference],
    reference_id: str | None,
    file_path: str | None,
) -> Reference | None:
    """Find the retrieved reference named by id, file path, or both."""
    for reference in available:
        id_matches = reference.reference_id == reference_id
        path_matches = reference.file_path == file_path
        if reference_id is not None and file_path is not None:
            if id_matches and path_matches:
                return reference
        elif reference_id is not None and id_matches:
            return reference
        elif file_path is not None and path_matches:
            return reference
        elif reference_id is None and file_path is None and id_matches and path_matches:
            return reference
    return None


def _missing_or_text(value: str) -> str | None:
    text = _unwrap_quoted(value)
    if not text or text == "None":
        return None
    return text


def _unwrap_quoted(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1]
    return text


def _missing_information(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _retry_mode(value: object) -> QueryMode | None:
    if not isinstance(value, str):
        return None
    try:
        mode = QueryMode(value.strip().lower())
    except ValueError:
        return None
    if mode not in _RETRY_MODES:
        return None
    return mode


def _token(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip().upper() or None


def _extract_json_object(text: str) -> dict | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match is None:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None
