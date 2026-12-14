"""Render the Copom note as a single A4 page with clickable sources."""

from decimal import Decimal
from html import escape
from io import BytesIO
from textwrap import shorten

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from lastro_ai.api.copom import MeetingNote, TextChange

_MARGIN = 44
_WIDTH = A4[0] - 2 * _MARGIN
_INK = HexColor("#17243A")
_MUTED = HexColor("#42536A")
_ACCENT = HexColor("#115E61")
_TINT = HexColor("#EEF5F5")
_LINE = HexColor("#CDD8DF")


def _number(
    value: Decimal | float | None, places: int = 2, *, signed: bool = False
) -> str:
    """Format one report number using Brazilian decimal notation.

    Args:
        value: Official figure or calculated difference.
        places: Number of displayed decimal places.
        signed: Add a plus sign to positive differences.

    Returns:
        Localized figure, or a hyphen for an unavailable value.
    """
    if value is None:
        return "-"
    spec = f"+.{places}f" if signed and value > 0 else f".{places}f"
    return format(value, spec).replace(".", ",")


class _Page:
    """Draw the fixed header and a sequence of compact sections."""

    def __init__(self, canvas: Canvas) -> None:
        """Bind the page to the report canvas.

        Args:
            canvas: A4 canvas that receives the report.
        """
        self.canvas = canvas
        self.y = A4[1] - _MARGIN

    def text(self, text: str, *, size: float = 9, bold: bool = False) -> None:
        """Add a wrapping paragraph to the current content area.

        Args:
            text: Plain document text.
            size: Font size in PDF points.
            bold: Render the paragraph in bold.
        """
        style = ParagraphStyle(
            "Nota",
            fontName="Helvetica-Bold" if bold else "Helvetica",
            fontSize=size,
            leading=size + 3,
            textColor=_INK if bold else _MUTED,
        )
        safe = text.replace("–", "-").replace("—", "-").replace("−", "-")
        para = Paragraph(escape(safe), style)
        _, height = para.wrap(_WIDTH, A4[1])
        self.y -= height
        para.drawOn(self.canvas, _MARGIN, self.y)
        self.y -= 4

    def section(self, title: str) -> None:
        """Add spacing, a rule and a section heading.

        Args:
            title: Visible heading of the next section.
        """
        self.y -= 9
        self.canvas.setStrokeColor(_LINE)
        self.canvas.line(_MARGIN, self.y, A4[0] - _MARGIN, self.y)
        self.y -= 8
        self.text(title, size=13, bold=True)

    def table(
        self,
        header: tuple[str, ...],
        rows: list[tuple[str, ...]],
        widths: tuple[float, ...],
    ) -> None:
        """Draw a compact table with aligned data and lightly shaded header.

        Args:
            header: Display labels for the columns.
            rows: Short strings that fit within the assigned columns.
            widths: Column widths in PDF points.
        """
        for index, values in enumerate((header, *rows)):
            self.y -= 17
            if index == 0:
                self.canvas.setFillColor(_TINT)
                self.canvas.rect(
                    _MARGIN, self.y, sum(widths), 17, fill=1, stroke=0
                )
            else:
                self.canvas.setStrokeColor(_LINE)
                self.canvas.line(
                    _MARGIN, self.y, _MARGIN + sum(widths), self.y
                )
            self.canvas.setFillColor(_INK)
            self.canvas.setFont(
                "Helvetica-Bold" if index == 0 else "Helvetica", 8.5
            )
            x: float = _MARGIN + 7
            for value, width in zip(values, widths, strict=True):
                self.canvas.drawString(x, self.y + 5.2, value)
                x += width
        self.y -= 7

    def wording(self, item: TextChange) -> None:
        """Show opposing literal excerpts or report the comparison status.

        Args:
            item: Change in the official wording of one topic.
        """
        self.text(item.topic, bold=True)
        if item.changed:
            self.text(f"Anterior  «{item.excerpt_before}»", size=8.7)
            self.text(f"Atual  «{item.excerpt_after}»", size=8.7)
        elif item.changed is False:
            self.text("Redação mantida nos trechos identificados.", size=8.7)
        else:
            self.text("Trechos insuficientes para comparar.", size=8.7)
            if item.excerpt_after:
                self.text(f"Atual  «{item.excerpt_after}»", size=8.7)


def _draw_comparison(page: _Page, note: MeetingNote) -> None:
    """Draw the comparable IPCA horizons and changes in official wording.

    Args:
        page: Page drawing helpers.
        note: Snapshot holding projections and official excerpts.
    """
    page.section("O que mudou em relação à reunião anterior")
    if note.comparison_kind and note.previous_number is not None:
        label = "Atas" if note.comparison_kind == "ata" else "Comunicados"
        page.text(
            f"{label} das reuniões {note.previous_number} e {note.number}."
        )
    else:
        page.text("Documentos comparáveis indisponíveis no acervo.")
    ipca = [item for item in note.projections if item.index == "IPCA"][:4]
    if ipca:
        page.table(
            (
                "Projeção de IPCA",
                "Anterior (%)",
                "Atual (%)",
                "Variação (p.p.)",
            ),
            [
                (
                    item.horizon,
                    _number(item.before, 1),
                    _number(item.after, 1),
                    _number(item.change, 1, signed=True),
                )
                for item in ipca
            ],
            (172, 105, 105, _WIDTH - 382),
        )
    else:
        page.text("Projeções tabuladas indisponíveis para estes documentos.")
    for item in note.wording:
        page.wording(item)


def _draw_focus(page: _Page, note: MeetingNote) -> None:
    """Draw the dated Focus readings included in the user's cutoff.

    Args:
        page: Page drawing helpers.
        note: Snapshot containing the selected Focus data.
    """
    page.section("Pesquisa Focus")
    if note.focus_cutoff is None:
        page.text("Datas de divulgação indisponíveis no acervo Focus.")
        return
    page.text(f"Publicações até {note.focus_cutoff:%d/%m/%Y}", bold=True)
    meeting = [
        reading
        for reading in note.focus
        if reading.group == "Focus por reunião"
    ]
    if meeting:
        page.table(
            (
                "Reunião (Focus)",
                "Mediana (% a.a.)",
                "Desvio-padrão (p.p.)",
                "Respondentes",
                "Coleta",
                "Publicação",
            ),
            [
                (
                    reading.horizon,
                    _number(reading.median),
                    _number(reading.deviation, 4),
                    str(reading.respondents)
                    if reading.respondents is not None
                    else "-",
                    reading.observation.strftime("%d/%m/%Y"),
                    reading.publication.strftime("%d/%m/%Y"),
                )
                for reading in meeting
            ],
            (88, 88, 99, 79, 76, _WIDTH - 430),
        )
    else:
        page.text(
            "Sem estimativas da Selic por reunião no recorte pré-decisão."
        )
    annual = {
        (reading.indicator, reading.horizon): reading.median
        for reading in note.focus
        if reading.group == "Focus anual"
    }
    years = sorted(
        {year for indicator, year in annual if indicator in ("IPCA", "Selic")}
    )[:4]
    if years:
        page.table(
            ("Medianas anuais", *years),
            [
                (
                    label,
                    *(
                        _number(annual.get((indicator, year)))
                        for year in years
                    ),
                )
                for indicator, label in (
                    ("IPCA", "IPCA (%)"),
                    ("Selic", "Selic de fim de ano (% a.a.)"),
                )
            ],
            (169, *((_WIDTH - 169) / len(years),) * len(years)),
        )
    post = [
        reading
        for reading in note.focus
        if reading.group == "Focus nas janelas"
        and reading.indicator == "Selic"
        and reading.window in (7, 14)
        and "/" in reading.horizon
    ]
    if post:
        recent = max(post, key=lambda item: (item.publication, item.horizon))
        page.text(
            f"Leitura pós-decisão para {recent.horizon} em "
            f"{recent.publication:%d/%m/%Y} · {_number(recent.median)}% a.a."
        )


def _draw_sources(
    canvas: Canvas, note: MeetingNote, content_bottom: float
) -> None:
    """Add the clickable official links and a single-page footer.

    Args:
        canvas: Report canvas.
        note: Pinned sources and meeting identity.
        content_bottom: Bottom of the final analytical section in points.
    """
    top = max(103, content_bottom - 13)
    canvas.setStrokeColor(_LINE)
    canvas.line(_MARGIN, top, A4[0] - _MARGIN, top)
    canvas.setFillColor(_INK)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(_MARGIN, top - 13, "Fontes oficiais")
    links: dict[str, str] = {}
    for source in note.sources:
        links.setdefault(source.url, source.label)
    canvas.setFont("Helvetica", 8.7)
    canvas.setFillColor(_ACCENT)
    for index, (url, label) in enumerate(links.items()):
        x = _MARGIN + (index % 2) * (_WIDTH / 2)
        y = top - 29 - (index // 2) * 11
        canvas.drawString(x, y, label)
        width = canvas.stringWidth(label, "Helvetica", 8.7)
        canvas.linkURL(url, (x, y - 2, x + width, y + 9), thickness=0)
    canvas.setFillColor(_MUTED)
    canvas.drawString(_MARGIN, 31, "Lastro.ai · Política monetária")
    canvas.drawRightString(A4[0] - _MARGIN, 31, "1 / 1")


def note_pdf(note: MeetingNote) -> bytes:
    """Render a one-page A4 PDF without calling a language model.

    Args:
        note: Pinned decision, comparison, Focus statistics and sources.

    Returns:
        PDF bytes ready to download.
    """
    output = BytesIO()
    canvas = Canvas(output, pagesize=A4, invariant=1)
    title = (
        f"Nota da {note.number}ª reunião do Copom"
        if note.number
        else "Nota da reunião do Copom"
    )
    canvas.setTitle(title)
    canvas.setAuthor("Lastro.ai")
    canvas.setFillColor(_ACCENT)
    canvas.rect(_MARGIN, A4[1] - 34, 28, 3, fill=1, stroke=0)
    page = _Page(canvas)
    page.text("LASTRO.AI  /  COPOM", bold=True)
    page.text(title, size=25, bold=True)
    page.text(f"Reunião de {note.reference:%d/%m/%Y}")
    page.section("Decisão de política monetária")
    page.text(
        shorten(note.decision, width=155, placeholder=" ..."),
        size=11,
        bold=True,
    )
    if note.target is not None:
        decision = f"Meta Selic  {_number(note.target)}% a.a."
        if note.previous_target is not None:
            decision += (
                f"   |   Anterior  {_number(note.previous_target)}% a.a."
            )
            variation = _number(note.target_change, signed=True)
            decision += f"   |   Variação  {variation} p.p."
        page.text(decision)
    _draw_comparison(page, note)
    _draw_focus(page, note)
    _draw_sources(canvas, note, page.y)
    canvas.showPage()
    canvas.save()
    return output.getvalue()
