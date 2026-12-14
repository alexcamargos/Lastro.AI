"""Resolve an official document scope before reranking passages."""

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

from lastro_ai import config as Cfg
from lastro_ai.api.qa import Evidence, Passage, Retrieval, Scope, Snapshot

_DECISION_QUERY = re.compile(
    r"\b(?:selic|taxa\s+(?:b[áa]sica|de juros)|decis[ãa]o|decidiu)\b",
    re.IGNORECASE,
)
_DECISION_EVIDENCE = re.compile(
    r"\bdecidi(?:u|ram)\b[\s\S]{0,150}?"
    r"(?:selic|taxa\s+b[áa]sica)[\s\S]{0,100}?"
    r"\b\d{1,2},\d{1,2}\s*%\s*a\s*\.\s*a\s*\.",
    re.IGNORECASE,
)

_MONTHS = (
    "janeiro",
    "fevereiro",
    "marco",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
)


def resolve_scope(
    question: str, previous: Scope = Scope(), *, default: Scope = Scope()
) -> Scope:
    """Find explicit type, meeting and edition references.

    Args:
        question: Current conversational query.
        previous: Last resolved scope for elliptical follow-ups.
        default: Dashboard scope for questions without an explicit recorte.

    Returns:
        Document constraints independent of semantic scores.
    """
    normalized = "".join(
        char
        for char in unicodedata.normalize("NFKD", question.casefold())
        if not unicodedata.combining(char)
    )
    comparison = re.split(
        r"\s+(?:com|versus|vs\.?)\s+", normalized, maxsplit=1
    )
    if len(comparison) == 2 and re.search(
        r"\b(?:compar\w+|diferenca|versus|vs)\b", normalized
    ):
        left, right = (resolve_scope(part) for part in comparison)
        if (left.kinds or left.periods or left.meetings) and (
            right.kinds or right.periods or right.meetings
        ):
            if left.kinds and not right.kinds and right.periods:
                right = replace(right, kinds=left.kinds)
            return Scope(
                kinds=tuple(dict.fromkeys(left.kinds + right.kinds)),
                parts=(left, right),
            )
    patterns = {
        "rpm": r"\b(?:rpms?|relatorios? de politica monetaria)\b",
        "ri": r"\b(?:ris?|relatorios? de inflacao)\b",
        "ata_copom": r"\b(?:copom|atas?|reunio(?:es|ao))\b",
    }
    kinds = tuple(
        kind for kind, rule in patterns.items() if re.search(rule, normalized)
    )
    if (
        "ata_copom" in kinds
        and len(kinds) > 1
        and not re.search(r"\b(?:atas?|reunio(?:es|ao))\b", normalized)
    ):
        kinds = tuple(kind for kind in kinds if kind != "ata_copom")
    meetings = [
        int(left or right)
        for left, right in re.findall(
            r"\b(?:reuniao|ata|copom)\s+(?:n[o.]?\s*)?(\d{2,3})\b"
            r"|\b(\d{2,3})[ao]?\s+(?:reuniao|ata)\b",
            normalized,
        )
    ]
    joined = r"\d{2,3}[ao]?(?:\s*(?:,|e|ou)\s*\d{2,3}[ao]?)+"
    for left, right in re.findall(
        rf"\b(?:atas|reunioes)\s+({joined})\b"
        rf"|\b({joined})\s+(?:atas|reunioes)\b",
        normalized,
    ):
        meetings.extend(int(n) for n in re.findall(r"\d+", left or right))
    if meetings and "ata_copom" not in kinds:
        kinds += ("ata_copom",)
    date_phrase = re.sub(
        r"\bpara\s+(?:(?:o|os)\s+)?(?:anos?\s+de\s+)?"
        r"(?:19|20)\d{2}(?:\s+e\s+(?:19|20)\d{2})?",
        "",
        normalized,
    )
    named = re.findall(
        r"\b(" + "|".join(_MONTHS) + r")\s+(?:de\s+)?((?:19|20)\d{2})\b",
        date_phrase,
    )
    periods = [
        f"{year}-{_MONTHS.index(month) + 1:02}" for month, year in named
    ]
    periods.extend(
        re.findall(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])\b", date_phrase)
    )
    periods.extend(
        year
        for year in re.findall(r"\b(?:19|20)\d{2}\b", date_phrase)
        if not any(period.startswith(year) for period in periods)
    )
    latest = 0
    if re.search(r"\b(?:ultim[ao]s?|mais recentes?|atual|hoje)\b", normalized):
        latest = 2 if re.search(r"\b(?:dois|duas|2)\b", normalized) else 1
        if not kinds and re.search(r"\bselic\b", normalized):
            kinds = ("ata_copom",)
    follow_up = re.search(
        r"^(?:e\b|por que\b|quais foram os motivos\b|"
        r"qual foi a justificativa\b)|\b(?:dessa|desse|daquela|daquele)\b",
        normalized,
    )
    relative = re.search(r"\b(?:anterior|seguinte)\b", normalized)
    if not (meetings or periods or latest or relative):
        if (
            follow_up
            and previous != Scope()
            and (not kinds or kinds == previous.kinds)
        ):
            return previous
        if default.meetings and (not kinds or kinds == default.kinds):
            return default
    if (periods or latest) and not kinds and follow_up:
        kinds = previous.kinds
    return Scope(
        kinds,
        tuple(dict.fromkeys(periods)),
        tuple(dict.fromkeys(meetings)),
        latest,
    )


def _matches_meeting(meta: dict[str, Any], number: int) -> bool:
    """Check whether catalog metadata matches a Copom meeting number.

    Args:
        meta: Edition metadata dictionary.
        number: Requested meeting number.

    Returns:
        Whether the edition belongs to the meeting.
    """
    return meta.get("meeting_number") == number


def _matches_period(meta: dict[str, Any], period: str) -> bool:
    """Check whether catalog metadata starts with a period prefix.

    Args:
        meta: Edition metadata dictionary.
        period: Year or year-month prefix.

    Returns:
        Whether the edition reference date matches the period.
    """
    return str(meta.get("reference_date") or "").startswith(period)


def _matches_kind(meta: dict[str, Any], kind: str) -> bool:
    """Check whether catalog metadata matches a document type.

    Args:
        meta: Edition metadata dictionary.
        kind: Canonical document kind identifier.

    Returns:
        Whether the edition has the requested type.
    """
    return meta.get("document_type") == kind


def _edition_groups(
    documents: Sequence[Passage],
    scope: Scope,
) -> tuple[list[set[str] | None], tuple[str, ...], str]:
    """Resolve usable editions and coverage for each requested recorte.

    Args:
        documents: Indexed passages carrying catalog metadata.
        scope: Constraints to apply before semantic ranking.

    Returns:
        Allowed catalog identifiers by group, gaps and coverage date.
    """
    if scope.parts:
        groups = []
        gaps: list[str] = []
        covered_dates = []
        for part in scope.parts:
            selected, missing, covered = _edition_groups(documents, part)
            for group in selected:
                if group not in groups:
                    groups.append(group)
            gaps.extend(missing)
            covered_dates.append(covered)
        return groups, tuple(gaps), max(covered_dates)
    catalog = {}
    for doc in documents:
        meta = doc.metadata
        key = meta.get("document_id")
        if key and (
            not scope.kinds or meta.get("document_type") in scope.kinds
        ):
            catalog[key] = meta
    covered = max(
        (meta.get("reference_date") or "" for meta in catalog.values()),
        default="",
    )
    if scope.catalog_ids:
        return (
            [{key} for key in scope.catalog_ids if key in catalog],
            tuple(key for key in scope.catalog_ids if key not in catalog),
            covered,
        )
    if not (scope.kinds or scope.periods or scope.meetings or scope.latest):
        return [None], (), covered

    filters: list[tuple[str, Callable[[dict[str, Any]], bool]]] = [
        (str(number), partial(_matches_meeting, number=number))
        for number in scope.meetings
    ]
    if not filters and scope.periods:
        filters = [
            (period, partial(_matches_period, period=period))
            for period in scope.periods
        ]
    if not filters and len(scope.kinds) > 1:
        filters = [
            (kind, partial(_matches_kind, kind=kind)) for kind in scope.kinds
        ]
    if not filters:
        filters = [("edição solicitada", lambda meta: True)]

    groups = []
    missing_labels: list[str] = []
    for label, accept in filters:
        matching = {key for key, meta in catalog.items() if accept(meta)}
        if scope.periods and scope.meetings:
            matching = {
                key
                for key in matching
                if any(
                    (catalog[key].get("reference_date") or "").startswith(p)
                    for p in scope.periods
                )
            }
        if scope.latest:
            dated = [
                key for key in matching if catalog[key].get("reference_date")
            ]
            ordered = sorted(
                dated,
                key=lambda key: (catalog[key]["reference_date"], key),
                reverse=True,
            )
            if len(ordered) >= scope.latest:
                groups.extend({key} for key in ordered[: scope.latest])
            else:
                missing_labels.append(label)
        elif matching:
            groups.append(matching)
        else:
            missing_labels.append(label)
    return groups, tuple(missing_labels), covered


class Retriever:
    """Obtain scored passages within each eligible group of editions."""

    def __init__(
        self,
        snapshot: Callable[[], Snapshot],
        rank: Callable[[list[list[str]]], Sequence[float]],
        initial_k: int = Cfg.INITIAL_RETRIEVAL_K,
    ) -> None:
        """Connect the corpus and reranker adapters.

        Args:
            snapshot: Read the current immutable generation.
            rank: Score query-passage pairs.
            initial_k: Number of initial candidates per group.
        """
        self.snapshot = snapshot
        self.rank = rank
        self.initial_k = initial_k

    def retrieve(
        self,
        question: str,
        previous: Scope = Scope(),
        k: int = 5,
        *,
        default: Scope = Scope(),
    ) -> Retrieval:
        """Retrieve evidence within each requested scope.

        Args:
            question: Current user question.
            previous: Last resolved conversational scope.
            k: Preferred evidence budget, shared across requested groups.
            default: Dashboard scope for questions without a recorte.

        Returns:
            Evidence passages with stable citations and coverage gaps.
        """
        scope = resolve_scope(question, previous, default=default)
        snapshot = self.snapshot()
        groups, missing, covered = _edition_groups(snapshot.documents, scope)
        if missing or not groups:
            return Retrieval(scope, missing=missing, covered_through=covered)
        evidence: list[Evidence] = []
        seen = set()
        for group in groups:
            candidates = list(
                snapshot.search(
                    question,
                    k=self.initial_k,
                    document_ids=group,
                )
            )
            decision = None
            if group and len(group) == 1 and _DECISION_QUERY.search(question):
                decision = next(
                    (
                        doc
                        for doc in snapshot.documents
                        if doc.metadata.get("document_id") in group
                        and doc.metadata.get("document_type") == "ata_copom"
                        and _DECISION_EVIDENCE.search(doc.page_content)
                    ),
                    None,
                )
                if decision is not None and decision not in candidates:
                    candidates.append(decision)
            available = [
                doc
                for doc in candidates
                if doc.metadata.get("chunk_id") not in seen
            ]
            if not available:
                if group and not any(
                    item.document_id in group for item in evidence
                ):
                    return Retrieval(
                        scope,
                        missing=tuple(sorted(group)),
                        covered_through=covered,
                    )
                continue
            scores = self.rank(
                [[question, doc.page_content] for doc in available]
            )
            ordered = sorted(
                zip(available, scores, strict=True),
                key=lambda pair: (pair[0] is decision, float(pair[1])),
                reverse=True,
            )
            for doc, _ in ordered[: max(1, k // len(groups))]:
                meta = doc.metadata
                if not meta.get("source") or not meta.get("page"):
                    continue
                seen.add(meta["chunk_id"])
                evidence.append(
                    Evidence(
                        f"E{len(evidence) + 1}",
                        meta["document_id"],
                        meta["reference_date"],
                        meta["source"],
                        meta["page"],
                        doc.page_content,
                    )
                )
        bound_scope = scope
        latest = bool(scope.latest or any(part.latest for part in scope.parts))
        if (latest or scope.parts) and evidence:
            identifiers = tuple(
                dict.fromkeys(item.document_id for item in evidence)
            )
            bound_scope = Scope(scope.kinds, catalog_ids=identifiers)
        return Retrieval(
            bound_scope,
            tuple(evidence),
            covered_through=covered,
            latest_requested=latest,
        )
