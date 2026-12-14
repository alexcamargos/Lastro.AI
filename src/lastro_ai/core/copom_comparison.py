"""Extract comparable evidence from the BCB's document HTML."""

import re
from decimal import Decimal
from html.parser import HTMLParser

from lastro_ai.api.copom import (
    Projection,
    ProjectionChange,
    Release,
    ReleaseKind,
)

_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_RISKS = re.compile(
    r"riscos? (?:de (?:alta|baixa)|(?:para (?:a )?|à )inflação)|"
    r"assimetria (?:altista|baixista)",
    re.I,
)
_GUIDANCE = re.compile(
    r"próxim[oa]s? (?:reuni(?:ão|ões)|passos?)|passos futuros|"
    r"ajustes? futuros?|estratégia em curso|período (?:prolongado|"
    r"suficientemente)|poderá retomar|não hesitará|"
    r"(?:seguirá|continuará) (?:acompanhando|monitorando)|"
    r"tempo (?:que for )?necessário|eventuais? ajustes?",
    re.I,
)
_PROJECTIONS = re.compile(
    r"projeç(?:ão|ões).{0,90}inflação|inflação.{0,90}cenário de referência",
    re.I,
)
_QUARTER = re.compile(
    r"([1-4])\s*[º°o.]?\s*(?:tri\w*|t)\s*(?:de\s+)?(\d{4})", re.I
)
_VALUE = re.compile(r"[−-]?\d+(?:[,.]\d+)?\s*%?")
_INDICES = {
    "ipca": "IPCA",
    "ipca livres": "IPCA livres",
    "ipca administrados": "IPCA administrados",
}


class _Blocks(HTMLParser):
    """Collect text blocks and table cells without carrying page markup."""

    def __init__(self) -> None:
        """Initialize buffers for one official document."""
        super().__init__()
        self.paragraphs: list[tuple[str, str]] = []
        self.tables: list[list[list[str]]] = []
        self._buffer: list[str] = []
        self._row: list[str] = []
        self._table: list[list[str]] = []
        self._in_table = False
        self._ignored = False

    def _text(self) -> str:
        """Drain one text buffer.

        Returns:
            Text without layout whitespace or invisible separators.
        """
        result = " ".join("".join(self._buffer).replace("\u200b", "").split())
        self._buffer.clear()
        return result

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        """Track the start of a text block, cell or table.

        Args:
            tag: Opening HTML tag.
            attrs: Attributes supplied by the parser.
        """
        if tag in {"script", "style", "sup"}:
            self._ignored = True
        elif tag == "table":
            self._in_table = True
            self._table = []
        elif tag == "tr":
            self._row = []
        elif tag in _HEADINGS or tag in {"p", "li", "th", "td"}:
            if tag in {"th", "td"} or not self._in_table:
                self._buffer.clear()
        elif tag == "br":
            self._buffer.append(" ")

    def handle_endtag(self, tag: str) -> None:
        """Commit completed blocks and cells.

        Args:
            tag: Closing HTML tag.
        """
        if tag in {"script", "style", "sup"}:
            self._ignored = False
        elif tag in {"th", "td"}:
            self._row.append(self._text())
        elif tag == "tr" and self._row:
            self._table.append(self._row)
        elif tag == "table":
            self.tables.append(self._table)
            self._in_table = False
            self._buffer.clear()
        elif not self._in_table and (tag in _HEADINGS or tag in {"p", "li"}):
            if text := self._text():
                self.paragraphs.append((tag, text))

    def handle_data(self, data: str) -> None:
        """Collect visible text from the source.

        Args:
            data: Text in the current HTML node.
        """
        if not self._ignored:
            self._buffer.append(data)


def _horizon(label: str) -> tuple[int, int | None] | None:
    """Read the calendar horizon from a table heading.

    Args:
        label: Official heading for a period.

    Returns:
        Calendar year and optional quarter when explicitly identified.
    """
    if match := _QUARTER.fullmatch(label):
        return int(match[2]), int(match[1])
    if re.fullmatch(r"\d{4}", label):
        return int(label), None
    return None


def _reference_projections(
    tables: list[list[list[str]]],
) -> tuple[Projection, ...]:
    """Read the official inflation table using its explicit period labels.

    Args:
        tables: Document tables in their original order.

    Returns:
        Comparable projection values, when present in the official table.
    """
    for table in tables:
        for index, heading in enumerate(table):
            if not heading[0].casefold().startswith("índice de preço"):
                continue
            result = []
            for name, *values in table[index + 1 :]:
                if name.casefold() not in _INDICES:
                    continue
                for label, raw in zip(heading[1:], values, strict=False):
                    horizon = _horizon(label)
                    if horizon is not None and _VALUE.fullmatch(raw):
                        year, quarter = horizon
                        value = (
                            raw.rstrip("%").replace(",", ".").replace("−", "-")
                        )
                        result.append(
                            Projection(
                                _INDICES[name.casefold()],
                                year,
                                quarter,
                                value.strip(),
                            )
                        )
            if result:
                return tuple(result)
    return ()


def extract_release(kind: ReleaseKind, html: str, url: str) -> Release:
    """Extract the official reference table and cite the selected passages.

    Args:
        kind: Type of official document.
        html: Body delivered by the BCB for the selected meeting.
        url: Official source URL.

    Returns:
        Documentary evidence for the three topics, with gaps left empty.
    """
    parser = _Blocks()
    parser.feed(html)
    parser.close()
    risks = []
    guidance = []
    projection_notes = []
    policy_section = kind == "comunicado"
    for tag, text in parser.paragraphs:
        if tag in _HEADINGS and kind == "ata":
            if re.match(r"[A-Z]\)", text):
                policy_section = bool(
                    re.search(
                        r"condução da política|decisão de política", text, re.I
                    )
                )
            continue
        if _RISKS.search(text):
            risks.append(text)
        if policy_section and _GUIDANCE.search(text):
            guidance.append(text)
        if _PROJECTIONS.search(text):
            projection_notes.append(text)
    return Release(
        url,
        _reference_projections(parser.tables),
        tuple(dict.fromkeys(risks)),
        tuple(dict.fromkeys(guidance)),
        tuple(dict.fromkeys(projection_notes)),
        statement_text=(
            "\n".join(
                text for tag, text in parser.paragraphs if tag in {"p", "li"}
            )
            if kind == "comunicado"
            else None
        ),
    )


def compare_projections(
    prior: Release | None, current: Release | None
) -> tuple[ProjectionChange, ...]:
    """Match official projections by index and explicit calendar horizon.

    Args:
        prior: Published analysis of the preceding meeting's document.
        current: Published analysis of the selected meeting's document.

    Returns:
        All reported horizons, with changes for matching pairs only.
    """
    before = {
        (item.index, item.year, item.quarter): Decimal(item.value)
        for item in (prior.projections if prior else ())
    }
    after = {
        (item.index, item.year, item.quarter): Decimal(item.value)
        for item in (current.projections if current else ())
    }
    comparisons = []
    for index, year, quarter in dict.fromkeys((*before, *after)):
        key = (index, year, quarter)
        previous, latest = before.get(key), after.get(key)
        change = (
            latest - previous
            if latest is not None and previous is not None
            else None
        )
        horizon = f"{quarter}º tri {year}" if quarter else str(year)
        comparisons.append(
            ProjectionChange(index, horizon, previous, latest, change)
        )
    return tuple(comparisons)
