"""Load evaluation questions into one shape."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlopen

DATASETS = frozenset({"dragonball", "fanoutqa", "hotpotqa", "morehopqa", "musique"})

_DRAGONBALL_QUERIES = (
    "https://raw.githubusercontent.com/OpenBMB/RAGEval/main/dragonball_dataset/dragonball_queries.jsonl"
)
_DRAGONBALL_DOCS = (
    "https://raw.githubusercontent.com/OpenBMB/RAGEval/main/dragonball_dataset/dragonball_docs.jsonl"
)


@dataclass(frozen=True)
class Passage:
    """Holds one source passage.

    Attributes:
        title: Passage or document title. Empty when the dataset row has none.
        text: Passage body.

    Supporting passages are the labeled evidence for a question. Instances are
    frozen.
    """

    title: str
    text: str


@dataclass(frozen=True)
class EvalQuestion:
    """Holds one evaluation question in the shape every dataset loader returns.

    Attributes:
        id: Stable question id from the dataset, or a generated index.
        question: Question text.
        reference_answer: Gold answer text.
        category: Dataset category, domain, or reasoning type. ``None`` when
            the row has none.
        supporting: Passages labeled as evidence for the question.
        documents: Passages that should be ingested. May equal ``supporting``
            when the dataset does not separate them.

    Instances are frozen. Loaders drop rows whose question text is empty.
    """

    id: str
    question: str
    reference_answer: str
    category: str | None
    supporting: tuple[Passage, ...]
    documents: tuple[Passage, ...]


def load_dataset(name: str, path: str | Path) -> list[EvalQuestion]:
    """Read one official dataset file and return normalized questions.

    Args:
        name: Dataset name: ``dragonball``, ``fanoutqa``, ``hotpotqa``,
            ``morehopqa``, or ``musique``.
        path: JSON or JSONL file. FanOutQA may also read ``fanoutqa_pages.json``
            beside this file.

    Returns:
        Questions with non-empty question text.

    Raises:
        ValueError: If ``name`` is not a known dataset.
    """
    key = name.strip().lower()
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Choose one of {sorted(DATASETS)}.")
    payload = _read_payload(Path(path))
    if key == "dragonball":
        return _load_dragonball(payload)
    if key == "hotpotqa":
        return _load_hotpotqa(payload)
    if key == "morehopqa":
        return _load_morehopqa(payload)
    if key == "fanoutqa":
        return _load_fanoutqa(payload, Path(path))
    return _load_musique(payload)


def parse_question_ids(question_id: str | None) -> list[str]:
    """Split a comma-separated id list.

    Args:
        question_id: Comma-separated ids. ``None`` and blank text select nothing.

    Returns:
        Ids in input order. Blank entries and repeats are dropped.
    """
    if not question_id or not question_id.strip():
        return []
    seen: list[str] = []
    for part in question_id.split(","):
        item = part.strip()
        if item and item not in seen:
            seen.append(item)
    return seen


def select_questions(
    questions: list[EvalQuestion],
    *,
    category: str | None = None,
    limit: int | None = None,
    seed: int = 0,
    question_id: str | None = None,
) -> list[EvalQuestion]:
    """Filter by category, then take a deterministic sample.

    A comma-separated question id list selects those questions, in that order,
    and ignores category, limit, and seed. Ids that are not in the dataset are
    skipped.

    Args:
        questions: Loaded questions.
        category: Category or domain to keep. ``None`` keeps every category.
            Matching ignores case.
        limit: Maximum questions after filtering. ``None`` keeps all matches.
            A limit below 1 returns an empty list.
        seed: Seed for the sample. The same seed and input return the same ids.
        question_id: Comma-separated ids. When set, this is the only filter.

    Returns:
        The selected questions, sorted by id except when explicit ids keep
        the requested order.
    """
    wanted = parse_question_ids(question_id)
    if wanted:
        by_id: dict[str, EvalQuestion] = {}
        for item in questions:
            by_id.setdefault(item.id, item)
        return [by_id[item] for item in wanted if item in by_id]
    chosen = list(questions)
    if category:
        folded = category.casefold()
        chosen = [item for item in chosen if (item.category or "").casefold() == folded]
    chosen.sort(key=lambda item: item.id)
    if limit is None or limit >= len(chosen):
        return chosen
    if limit < 1:
        return []
    picker = random.Random(seed)
    return sorted(picker.sample(chosen, limit), key=lambda item: item.id)


def download_dragonball(destination: str | Path) -> Path:
    """Download the official DRAGONBall queries and documents into one JSON file.

    Args:
        destination: File to write. Parent directories are created.

    Returns:
        ``destination`` as a path.

    Raises:
        RuntimeError: If either official file cannot be downloaded or parsed.
    """
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        queries = _fetch_jsonl(_DRAGONBALL_QUERIES)
        documents = _fetch_jsonl(_DRAGONBALL_DOCS)
    except Exception as exc:
        raise RuntimeError("DRAGONBall could not be downloaded.") from exc
    target.write_text(
        json.dumps(_combine_dragonball(queries, documents), ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def _fetch_jsonl(url: str) -> list[Any]:
    """Download one JSONL file and parse each non-blank line.

    Args:
        url: HTTP URL of a JSONL document.

    Returns:
        One parsed JSON value per non-blank line.

    Raises:
        Exception: If the download or a line's JSON parse fails.
    """
    with urlopen(url, timeout=120) as response:
        text = response.read().decode("utf-8")
    rows: list[Any] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def _combine_dragonball(queries: list[Any], documents: list[Any]) -> list[dict[str, Any]]:
    """Join query rows to the documents named by their evidence ids.

    Args:
        queries: DRAGONBall query JSONL rows.
        documents: DRAGONBall document JSONL rows, matched on language, domain,
            and document id.

    Returns:
        Combined question rows with documents and evidence attached.
    """
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for document in documents:
        if not isinstance(document, dict):
            continue
        by_key[
            (
                _text(document.get("language")),
                _text(document.get("domain")),
                _text(document.get("doc_id")),
            )
        ] = document
    combined: list[dict[str, Any]] = []
    for row in queries:
        if not isinstance(row, dict):
            continue
        query = row.get("query") if isinstance(row.get("query"), dict) else {}
        truth = row.get("ground_truth") if isinstance(row.get("ground_truth"), dict) else {}
        language = _text(row.get("language"))
        domain = _text(row.get("domain"))
        documents_for_query = []
        for doc_id in truth.get("doc_ids") or []:
            document = by_key.get((language, domain, _text(doc_id)))
            if document is None:
                continue
            documents_for_query.append(
                {
                    "title": _text(document.get("company_name")) or _text(doc_id),
                    "content": _text(document.get("content")),
                }
            )
        evidence = truth.get("references") or truth.get("keypoints") or []
        combined.append(
            {
                "id": f"{language}-{domain}-{_text(query.get('query_id')) or len(combined) + 1}",
                "question": _text(query.get("content") or row.get("question")),
                "answer": _text(truth.get("content") or row.get("answer")),
                "domain": domain or None,
                "documents": documents_for_query,
                "evidence": evidence if isinstance(evidence, list) else [evidence],
            }
        )
    return combined


def _read_payload(path: Path) -> Any:
    """Read a JSON document or a JSONL file.

    Args:
        path: Dataset file.

    Returns:
        The parsed JSON value, or a list of parsed lines when the file is not
        one JSON value.
    """
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _load_dragonball(payload: Any) -> list[EvalQuestion]:
    """Normalize DRAGONBall rows, expanding ``qa_pairs`` into separate questions.

    Args:
        payload: Combined DRAGONBall JSON.

    Returns:
        Questions with non-empty question text.
    """
    questions: list[EvalQuestion] = []
    for index, row in enumerate(_rows(payload), start=1):
        if "qa_pairs" in row and isinstance(row["qa_pairs"], list):
            documents = _passages(row.get("documents") or row.get("document") or row.get("doc"))
            category = _text(row.get("domain") or row.get("category"))
            for pair_index, pair in enumerate(row["qa_pairs"], start=1):
                questions.append(
                    _question(
                        f"{_text(row.get('id')) or index}-{pair_index}",
                        pair,
                        category=category or _text(pair.get("type")),
                        documents=documents,
                    )
                )
            continue
        questions.append(_question(str(index), row, category=_category(row), documents=()))
    return [item for item in questions if item.question]


def _load_hotpotqa(payload: Any) -> list[EvalQuestion]:
    """Normalize HotpotQA rows, keeping supporting-fact titles as evidence.

    Args:
        payload: HotpotQA JSON or JSONL payload.

    Returns:
        Questions with non-empty question text. Supporting passages fall back
        to the full context when no supporting title matches.
    """
    questions: list[EvalQuestion] = []
    for index, row in enumerate(_rows(payload), start=1):
        context = _hotpot_passages(row.get("context"))
        titles = {str(fact[0]) for fact in row.get("supporting_facts") or [] if fact}
        supporting = tuple(item for item in context if item.title in titles) or context
        questions.append(
            EvalQuestion(
                id=_text(row.get("_id") or row.get("id")) or str(index),
                question=_text(row.get("question")),
                reference_answer=_answer(row),
                category=_text(row.get("type") or row.get("level")),
                supporting=supporting,
                documents=context,
            )
        )
    return [item for item in questions if item.question]


def _load_musique(payload: Any) -> list[EvalQuestion]:
    """Normalize MuSiQue rows and skip questions marked unanswerable.

    Args:
        payload: MuSiQue JSON or JSONL payload.

    Returns:
        Answerable questions with non-empty question text. The category is the
        prefix of the question id before the first underscore.
    """
    questions: list[EvalQuestion] = []
    for index, row in enumerate(_rows(payload), start=1):
        if row.get("answerable") is False:
            continue
        documents = _musique_passages(row.get("paragraphs"))
        supporting = tuple(
            item
            for item, paragraph in zip(documents, row.get("paragraphs") or [])
            if isinstance(paragraph, dict) and paragraph.get("is_supporting")
        )
        questions.append(
            EvalQuestion(
                id=_text(row.get("id")) or str(index),
                question=_text(row.get("question")),
                reference_answer=_answer(row),
                category=_text(row.get("id") or "").split("_", 1)[0] or None,
                supporting=supporting or documents,
                documents=documents,
            )
        )
    return [item for item in questions if item.question]


def _load_morehopqa(payload: Any) -> list[EvalQuestion]:
    """Normalize human-verified MoreHopQA rows.

    Context uses HotpotQA's title-and-sentences shape. Supporting titles come
    from the question decomposition.

    Args:
        payload: MoreHopQA JSON or JSONL payload.

    Returns:
        Questions with non-empty question text.
    """
    questions: list[EvalQuestion] = []
    for index, row in enumerate(_rows(payload), start=1):
        documents = _hotpot_passages(row.get("context"))
        titles = {
            _text(item.get("paragraph_support_title"))
            for item in row.get("question_decomposition") or []
            if isinstance(item, dict)
        }
        titles.discard("")
        supporting = tuple(item for item in documents if item.title in titles) or documents
        questions.append(
            EvalQuestion(
                id=_text(row.get("_id") or row.get("id")) or str(index),
                question=_text(row.get("question")),
                reference_answer=_answer(row),
                category=_text(row.get("reasoning_type")) or None,
                supporting=supporting,
                documents=documents,
            )
        )
    return [item for item in questions if item.question]


def _load_fanoutqa(payload: Any, path: Path) -> list[EvalQuestion]:
    """Normalize FanOutQA dev questions.

    Evidence text comes from the row or from ``fanoutqa_pages.json`` beside
    the dataset file.

    Args:
        payload: FanOutQA JSON or JSONL payload.
        path: Dataset file used to locate the pages file.

    Returns:
        Questions with non-empty question text.
    """
    pages = _fanout_pages(path.parent / "fanoutqa_pages.json")
    questions: list[EvalQuestion] = []
    for index, row in enumerate(_rows(payload), start=1):
        documents = _fanout_passages(row.get("decomposition"), pages)
        category = ", ".join(_text(item) for item in row.get("categories") or [] if _text(item)) or None
        questions.append(
            EvalQuestion(
                id=_text(row.get("id")) or str(index),
                question=_text(row.get("question")),
                reference_answer=_fanout_answer(row.get("answer")),
                category=category,
                supporting=documents,
                documents=documents,
            )
        )
    return [item for item in questions if item.question]


def _fanout_pages(path: Path) -> dict[str, str]:
    """Load FanOutQA page text keyed by page id or title.

    Args:
        path: ``fanoutqa_pages.json``. A missing file or a non-object payload
            yields no pages.

    Returns:
        Page key to stripped page text.
    """
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    pages: dict[str, str] = {}
    for key, value in payload.items():
        if isinstance(value, str):
            text = value.strip()
        elif isinstance(value, dict):
            text = _text(value.get("text"))
        else:
            continue
        if text:
            pages[str(key)] = text
    return pages


def _fanout_passages(decomposition: Any, pages: dict[str, str]) -> tuple[Passage, ...]:
    """Collect unique evidence passages from a FanOutQA decomposition tree.

    Args:
        decomposition: Nested decomposition nodes.
        pages: Page id or title to page text used when a node has no text.

    Returns:
        Passages that have both a title and text, in first-seen order.
    """
    found: list[dict[str, Any]] = []
    _fanout_evidence(decomposition, found)
    passages: list[Passage] = []
    seen: set[str] = set()
    for evidence in found:
        title = _text(evidence.get("title"))
        key = _fanout_page_key(evidence)
        if not key or key in seen:
            continue
        seen.add(key)
        text = _text(evidence.get("text")) or pages.get(key, "") or pages.get(title, "")
        if title and text:
            passages.append(Passage(title=title, text=text))
    return tuple(passages)


def _fanout_page_key(evidence: dict[str, Any]) -> str:
    """Choose the page-file key for one FanOutQA evidence object.

    Args:
        evidence: Evidence mapping that may contain ``pageid`` or ``title``.

    Returns:
        The page id when it is an integer or a digit string, otherwise the title.
    """
    page_id = evidence.get("pageid")
    if isinstance(page_id, int) or (isinstance(page_id, str) and page_id.isdigit()):
        return str(page_id)
    return _text(evidence.get("title"))


def _fanout_evidence(nodes: Any, found: list[dict[str, Any]]) -> None:
    """Append evidence objects from a FanOutQA decomposition tree.

    Args:
        nodes: Decomposition nodes. Non-mappings are skipped.
        found: List that receives evidence mappings in visit order.
    """
    for node in nodes or []:
        if not isinstance(node, dict):
            continue
        evidence = node.get("evidence")
        if isinstance(evidence, dict):
            found.append(evidence)
        _fanout_evidence(node.get("decomposition"), found)


def _fanout_answer(value: Any) -> str:
    """Flatten a FanOutQA answer into one string.

    Args:
        value: A string, a list, or a mapping of nested answers.

    Returns:
        A semicolon-joined rendering of the answer.
    """
    if isinstance(value, dict):
        return "; ".join(f"{_text(key)}: {_fanout_answer(item)}" for key, item in value.items())
    if isinstance(value, list):
        return "; ".join(_fanout_answer(item) for item in value if _fanout_answer(item))
    return _text(value)


def _question(
    fallback_id: str,
    row: dict[str, Any],
    *,
    category: str | None,
    documents: tuple[Passage, ...],
) -> EvalQuestion:
    """Build one normalized question from a loosely shaped dataset row.

    Args:
        fallback_id: Id used when the row has neither ``id`` nor ``_id``.
        row: Dataset row.
        category: Category already chosen by the loader. ``None`` reads one
            from the row.
        documents: Passages already parsed by the loader. Empty means the row's
            own document fields are used.

    Returns:
        A question whose supporting passages fall back to its documents, and
        whose documents fall back to its supporting passages.
    """
    own_documents = documents or _passages(
        row.get("documents") or row.get("document") or row.get("doc") or row.get("context")
    )
    supporting = _passages(
        row.get("evidence")
        or row.get("supporting_evidence")
        or row.get("positive")
        or row.get("key_points")
        or row.get("references")
    )
    return EvalQuestion(
        id=_text(row.get("id") or row.get("_id")) or fallback_id,
        question=_text(row.get("question") or row.get("query")),
        reference_answer=_answer(row),
        category=category or _category(row),
        supporting=supporting or own_documents,
        documents=own_documents or supporting,
    )


def _rows(payload: Any) -> list[dict[str, Any]]:
    """Return the question rows inside a dataset payload.

    Args:
        payload: A list of rows, or an object with ``data``, ``questions``,
            ``examples``, or ``qa_pairs``. A bare object is one row.

    Returns:
        Mapping rows. Other values become an empty list.
    """
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        for key in ("data", "questions", "examples", "qa_pairs"):
            value = payload.get(key)
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]
        return [payload]
    return []


def _passages(value: Any) -> tuple[Passage, ...]:
    """Normalize a passage field into frozen passages.

    Args:
        value: A string, one passage mapping, a list of those, or ``None``.

    Returns:
        Passages with non-empty text. Nested lists are flattened.
    """
    if value is None:
        return ()
    if isinstance(value, str) and value.strip():
        return (Passage(title="", text=value.strip()),)
    if isinstance(value, dict):
        text = _text(value.get("content") or value.get("text") or value.get("paragraph"))
        if not text:
            return ()
        return (Passage(title=_text(value.get("title")), text=text),)
    if isinstance(value, list):
        passages: list[Passage] = []
        for item in value:
            passages.extend(_passages(item))
        return tuple(passages)
    return ()


def _hotpot_passages(value: Any) -> tuple[Passage, ...]:
    """Normalize HotpotQA context pairs of title and sentences.

    Args:
        value: Context list. Items that are not ``[title, sentences]`` are
            parsed as generic passages.

    Returns:
        One passage per context item.
    """
    passages: list[Passage] = []
    for item in value or []:
        if isinstance(item, list) and len(item) >= 2:
            sentences = item[1] if isinstance(item[1], list) else [item[1]]
            text = " ".join(str(sentence) for sentence in sentences)
            passages.append(Passage(title=str(item[0]), text=text))
        else:
            passages.extend(_passages(item))
    return tuple(passages)


def _musique_passages(value: Any) -> tuple[Passage, ...]:
    """Normalize MuSiQue paragraph rows.

    Args:
        value: Paragraph mappings with ``paragraph_text`` or ``text``.

    Returns:
        Passages that have text.
    """
    passages: list[Passage] = []
    for item in value or []:
        if not isinstance(item, dict):
            continue
        text = _text(item.get("paragraph_text") or item.get("text"))
        if text:
            passages.append(Passage(title=_text(item.get("title")), text=text))
    return tuple(passages)


def _answer(row: dict[str, Any]) -> str:
    """Read the gold answer from the first populated answer field.

    Args:
        row: Dataset row. ``answer``, ``ground_truth``, ``answers``, and
            ``reference`` are tried in that order. A list uses its first item.

    Returns:
        The stripped answer, or an empty string when none is present.
    """
    value = row.get("answer", row.get("ground_truth", row.get("answers", row.get("reference"))))
    if isinstance(value, list):
        return _text(value[0] if value else "")
    return _text(value)


def _category(row: dict[str, Any]) -> str | None:
    """Read a category from domain, category, or type.

    Args:
        row: Dataset row.

    Returns:
        The first non-empty field, or ``None``.
    """
    return _text(row.get("domain") or row.get("category") or row.get("type")) or None


def _text(value: Any) -> str:
    """Convert a dataset value to stripped text.

    Args:
        value: Field value. ``None`` becomes an empty string.

    Returns:
        ``str(value).strip()``.
    """
    if value is None:
        return ""
    return str(value).strip()
