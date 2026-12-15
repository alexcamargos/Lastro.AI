"""Contracts for the official Copom agenda and documentary comparison."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal

ReleaseKind = Literal["comunicado", "ata"]


@dataclass(frozen=True)
class ReleaseRef:
    """Identify one published document in the BCB catalog by ISO dates."""

    kind: ReleaseKind
    number: int
    decision_date: str
    published_on: str
    title: str
    publication_path: str | None = None


@dataclass(frozen=True)
class Meeting:
    """Join the agenda and official documents for one decision date."""

    decision_date: str
    number: int | None = None
    first_day: str | None = None
    minutes_expected_at: str | None = None
    statement: ReleaseRef | None = None
    minutes: ReleaseRef | None = None


@dataclass(frozen=True)
class Projection:
    """Store an official inflation projection for a calendar horizon."""

    index: str
    year: int
    quarter: int | None
    value: str


@dataclass(frozen=True)
class Release:
    """Store passages and projections extracted from one publication."""

    url: str
    projections: tuple[Projection, ...] = ()
    risks: tuple[str, ...] = ()
    guidance: tuple[str, ...] = ()
    projection_notes: tuple[str, ...] = ()
    statement_text: str | None = None


@dataclass(frozen=True)
class LexicalTone:
    """Hold the directional weights, normalized score and tone label."""

    hawkish: int
    dovish: int
    score: float
    label: str


@dataclass(frozen=True)
class ProjectionChange:
    """Pair official projections for the same price index and horizon."""

    index: str
    horizon: str
    before: Decimal | None
    after: Decimal | None
    change: Decimal | None


@dataclass(frozen=True)
class TextChange:
    """Record the full passages and short quotations used in a note."""

    topic: str
    before: str
    after: str
    excerpt_before: str
    excerpt_after: str
    changed: bool | None


@dataclass(frozen=True)
class NoteSource:
    """Identify a source cited in the PDF or a row of the CSV."""

    role: str
    label: str
    url: str


@dataclass(frozen=True)
class FocusReading:
    """One dated market estimate included in the exported Focus snapshot."""

    group: str
    indicator: str
    horizon: str
    median: float
    unit: str
    observation: date
    publication: date
    deviation: float | None = None
    respondents: int | None = None
    revision: float | None = None
    window: int | None = None


@dataclass(frozen=True)
class MeetingNote:
    """Pin the decision, comparison, Focus cutoff and official sources."""

    reference: date
    number: int | None
    previous_number: int | None
    decision: str
    target: Decimal | None
    previous_target: Decimal | None
    target_change: Decimal | None
    comparison_kind: ReleaseKind | None
    projections: tuple[ProjectionChange, ...]
    wording: tuple[TextChange, ...]
    focus_cutoff: date | None
    focus: tuple[FocusReading, ...]
    sources: tuple[NoteSource, ...]
