"""Contracts for scoped retrieval and verifiable answers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "evidence": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["text", "evidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["claims"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Scope:
    """Constraints extracted from a question and its conversation."""

    kinds: tuple[str, ...] = ()
    periods: tuple[str, ...] = ()
    meetings: tuple[int, ...] = ()
    latest: int = 0
    parts: tuple[Scope, ...] = ()
    catalog_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Evidence:
    """Evidence bound to an official dataset or a specific PDF page."""

    identifier: str
    document_id: str
    reference_date: str
    url: str
    page: int | None
    text: str


@dataclass(frozen=True)
class Retrieval:
    """Evidence and coverage for a resolved question."""

    scope: Scope
    evidence: tuple[Evidence, ...] = ()
    missing: tuple[str, ...] = ()
    covered_through: str = ""
    latest_requested: bool = False


class Passage(Protocol):
    """Passage shape consumed by the retrieval implementation."""

    @property
    def page_content(self) -> str:
        """Return the indexed passage text.

        Returns:
            Passage text.
        """

    @property
    def metadata(self) -> dict:
        """Return searchable provenance.

        Returns:
            Passage metadata.
        """


class Snapshot(Protocol):
    """Point-in-time corpus exposed to retrieval."""

    @property
    def documents(self) -> Sequence[Passage]:
        """Return indexed passages from the selected generation.

        Returns:
            The indexed passages in this snapshot.
        """

    def search(
        self,
        query: str,
        k: int,
        document_ids: set[str] | None,
    ) -> Sequence[Passage]:
        """Search inside the selected catalog identities.

        Args:
            query: User question.
            k: Maximum number of nearest passages.
            document_ids: Restriction to particular official editions.

        Returns:
            Candidate passages for the reranker.
        """
