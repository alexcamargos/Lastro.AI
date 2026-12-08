"""Document provenance contracts."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    """Identify an edition in the BCB catalog."""

    document_id: str
    document_type: str
    reference_date: str
    url: str
    meeting_number: int | None = None
    publication_date: str | None = None


@dataclass(frozen=True)
class RawDocument:
    """An archived PDF and its collection receipt."""

    source: Source
    path: Path
    sha256: str
    collected_at: str
