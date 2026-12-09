"""Pairwise answer comparison using LightRAG's evaluation prompt."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

CRITERIA = ("Comprehensiveness", "Diversity", "Empowerment", "Overall")

JUDGE_SYSTEM_PROMPT_WITH_TIE = """
You compare two answers to the same question. You do not know which system wrote either answer.

Score each criterion independently, then choose an overall winner.

Comprehensiveness: How much detail does the answer provide to cover all aspects and details of the question?
Diversity: How varied and rich is the answer in providing different perspectives and insights on the question?
Empowerment: How well does the answer help the reader understand and make informed judgments about the topic?

For each criterion, the winner is "Answer 1", "Answer 2", or "Tie".
Use "Tie" when the answers are equally strong on that criterion.

Return one JSON object and nothing else:

{
  "Comprehensiveness": {"Winner": "Answer 1 | Answer 2 | Tie", "Explanation": "..."},
  "Diversity": {"Winner": "Answer 1 | Answer 2 | Tie", "Explanation": "..."},
  "Empowerment": {"Winner": "Answer 1 | Answer 2 | Tie", "Explanation": "..."},
  "Overall": {"Winner": "Answer 1 | Answer 2 | Tie", "Explanation": "..."}
}
"""

# System message from HKUDS/LightRAG reproduce/batch_eval.py. The criteria,
# question, answers, and JSON schema are in the user message.
JUDGE_SYSTEM_PROMPT = """
---Role---
You are an expert tasked with evaluating two answers to the same question based on three criteria: **Comprehensiveness**, **Diversity**, and **Empowerment**.
"""


@dataclass(frozen=True)
class CriterionJudgment:
    """Holds one criterion score from one presentation order.

    Attributes:
        winner: ``answer 1``, ``answer 2``, or ``tie``.
        explanation: Judge explanation. Empty when the model omitted it.

    Instances are frozen. The winner names a presentation side, not native or
    agentic. ``Judgment.agentic_first`` records which system was Answer 1.
    """

    winner: str
    explanation: str


@dataclass(frozen=True)
class Judgment:
    """Holds one blinded comparison of the two answers.

    Attributes:
        agentic_first: ``True`` when the agentic answer was presented as
            Answer 1.
        criteria: Criterion name to that criterion's winner and explanation.
            The names are the entries in ``CRITERIA``.

    Instances are frozen. A judgment is discarded when any criterion is missing.
    """

    agentic_first: bool
    criteria: dict[str, CriterionJudgment]


@dataclass(frozen=True)
class CombinedJudgment:
    """Combines both presentation orders into one winner per criterion.

    Attributes:
        winners: Criterion name to ``agentic``, ``native``, or ``tie``. A
            criterion is a tie unless both orders name the same system.
        judgments: The agentic-first judgment and the native-first judgment,
            in that call order.

    Instances are frozen.
    """

    winners: dict[str, str]
    judgments: tuple[Judgment, Judgment]


def render_judge_prompt(question: str, answer_1: str, answer_2: str) -> str:
    """Build the user message from LightRAG's batch evaluation.

    Args:
        question: Question both answers address.
        answer_1: Answer presented as Answer 1.
        answer_2: Answer presented as Answer 2.

    Returns:
        The user message for one presentation order. It asks for comprehensiveness,
        diversity, empowerment, and an overall winner.
    """
    return f"""
You will evaluate two answers to the same question based on three criteria: **Comprehensiveness**, **Diversity**, and **Empowerment**.

- **Comprehensiveness**: How much detail does the answer provide to cover all aspects and details of the question?
- **Diversity**: How varied and rich is the answer in providing different perspectives and insights on the question?
- **Empowerment**: How well does the answer help the reader understand and make informed judgments about the topic?

For each criterion, choose the better answer (either Answer 1 or Answer 2) and explain why. Then, select an overall winner based on these three categories.

Here is the question:
{question}

Here are the two answers:

**Answer 1:**
{answer_1}

**Answer 2:**
{answer_2}

Evaluate both answers using the three criteria listed above and provide detailed explanations for each criterion.

Output your evaluation in the following JSON format:

{{
    "Comprehensiveness": {{
        "Winner": "[Answer 1 or Answer 2]",
        "Explanation": "[Provide explanation here]"
    }},
    "Diversity": {{
        "Winner": "[Answer 1 or Answer 2]",
        "Explanation": "[Provide explanation here]"
    }},
    "Empowerment": {{
        "Winner": "[Answer 1 or Answer 2]",
        "Explanation": "[Provide explanation here]"
    }},
    "Overall Winner": {{
        "Winner": "[Answer 1 or Answer 2]",
        "Explanation": "[Summarize why this answer is the overall winner based on the three criteria]"
    }}
}}
"""


def parse_judgment(raw: str, *, agentic_first: bool) -> Judgment | None:
    """Parse one judge JSON object.

    Args:
        raw: Model text.
        agentic_first: Whether the agentic answer was presented as Answer 1.

    Returns:
        The judgment, or ``None`` when a criterion block or winner is missing.
    """
    payload = _json_object(raw)
    if payload is None:
        return None
    criteria: dict[str, CriterionJudgment] = {}
    for name in CRITERIA:
        block = _block(payload, name)
        if block is None:
            return None
        winner = _winner(block.get("Winner"))
        if winner is None:
            return None
        explanation = block.get("Explanation")
        criteria[name] = CriterionJudgment(
            winner=winner,
            explanation=explanation.strip() if isinstance(explanation, str) else "",
        )
    return Judgment(agentic_first=agentic_first, criteria=criteria)


def combine_judgments(first: Judgment, second: Judgment) -> CombinedJudgment:
    """Map both presentation orders onto native, agentic, or tie.

    Args:
        first: Judgment from one presentation order.
        second: Judgment from the opposite presentation order.

    Returns:
        A combined judgment. A criterion is a tie unless both orders name the
        same system.
    """
    winners: dict[str, str] = {}
    for name in CRITERIA:
        left = _system(first.criteria[name].winner, agentic_first=first.agentic_first)
        right = _system(second.criteria[name].winner, agentic_first=second.agentic_first)
        winners[name] = left if left == right else "tie"
    return CombinedJudgment(winners=winners, judgments=(first, second))


def _system(winner: str, *, agentic_first: bool) -> str:
    """Map an Answer 1 or Answer 2 winner onto a system name.

    Args:
        winner: ``answer 1``, ``answer 2``, or ``tie``.
        agentic_first: Whether the agentic answer was Answer 1.

    Returns:
        ``agentic``, ``native``, or ``tie``.
    """
    if winner == "tie":
        return "tie"
    agentic_is_answer_1 = winner == "answer 1"
    if agentic_first:
        return "agentic" if agentic_is_answer_1 else "native"
    return "native" if agentic_is_answer_1 else "agentic"


def _winner(value: Any) -> str | None:
    """Normalize a judge winner string.

    Args:
        value: Winner text such as ``Answer 1``, ``2``, or ``Tie``.

    Returns:
        ``answer 1``, ``answer 2``, or ``tie``, or ``None`` when the text is
        not one of those.
    """
    if not isinstance(value, str):
        return None
    folded = value.strip().casefold()
    if folded in {"answer 1", "1"}:
        return "answer 1"
    if folded in {"answer 2", "2"}:
        return "answer 2"
    if folded == "tie":
        return "tie"
    return None


def _block(payload: dict[str, Any], name: str) -> dict[str, Any] | None:
    """Find a criterion object, accepting a ``winner`` suffix and underscores.

    Args:
        payload: Judge JSON object.
        name: Criterion name, such as ``Overall``.

    Returns:
        The criterion mapping, or ``None`` when no matching object is present.
    """
    folded_name = name.casefold()
    aliases = {folded_name, f"{folded_name} winner"}
    for key, value in payload.items():
        folded = str(key).replace("_", " ").casefold().strip()
        if folded in aliases and isinstance(value, dict):
            return value
    return None


def _json_object(raw: str) -> dict[str, Any] | None:
    """Parse one JSON object from judge text.

    Args:
        raw: Model text. A surrounding markdown fence is stripped, and the
            first ``{...}`` span is tried when the whole text is not JSON.

    Returns:
        The object, or ``None`` when no JSON object can be parsed.
    """
    cleaned = raw.strip()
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
