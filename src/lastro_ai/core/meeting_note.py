"""Assemble a documentary Copom note and export its complete data as CSV."""

import csv
import re
from datetime import date
from decimal import Decimal
from difflib import SequenceMatcher
from io import StringIO
from textwrap import shorten

import pandas as pd

from lastro_ai.api.copom import (
    FocusReading,
    Meeting,
    MeetingNote,
    NoteSource,
    ProjectionChange,
    Release,
    ReleaseKind,
    TextChange,
)

_MEETING_PREFIX = re.compile(r"^\d+[ªa]\s+reunião\s*[-–]\s*", re.I)
_SELIC = re.compile(r"\bSelic\s+(?:em|para)\s+(\d+(?:,\d+)?)\s*%", re.I)
_PARAGRAPH_NUMBER = re.compile(r"^\d+\.\s+")
_CSV_COLUMNS = (
    "reuniao",
    "reuniao_anterior",
    "data_decisao",
    "corte_focus",
    "secao",
    "documento_comparado",
    "indicador",
    "horizonte",
    "janela_dias",
    "unidade",
    "valor_anterior",
    "valor_atual",
    "variacao",
    "unidade_variacao",
    "desvio_padrao_pp",
    "respondentes",
    "coleta",
    "publicacao",
    "situacao",
    "texto_anterior",
    "texto_atual",
    "fonte_anterior",
    "fonte_atual",
)


def _excerpt(words: list[str], start: int, end: int) -> str:
    """Quote the changed text with neighboring words and explicit omissions.

    Args:
        words: Words in one official passage.
        start: First changed word or insertion point.
        end: Exclusive end of the changed span.

    Returns:
        Bounded literal excerpt for the one-page PDF.
    """
    left = max(0, start - 4)
    right = min(len(words), max(end, start + 1) + 5, left + 24)
    result = " ".join(words[left:right])
    if left:
        result = "... " + result
    if right < len(words):
        result += " ..."
    return shorten(result, width=175, placeholder=" ...")


def _wording(
    topic: str, prior: tuple[str, ...], current: tuple[str, ...]
) -> TextChange:
    """Find a representative changed passage without interpreting its tone.

    Args:
        topic: Section title of the compared wording.
        prior: Literal passages from the preceding release.
        current: Literal passages from the selected release.

    Returns:
        Full passages and a bounded comparison suitable for PDF.
    """
    before = " ".join(_PARAGRAPH_NUMBER.sub("", part) for part in prior)
    after = " ".join(_PARAGRAPH_NUMBER.sub("", part) for part in current)
    left, right = before.split(), after.split()
    changed = left != right if left and right else None
    if not changed:
        return TextChange(
            topic,
            before,
            after,
            _excerpt(left, 0, 15),
            _excerpt(right, 0, 15),
            changed,
        )
    opcodes = SequenceMatcher(a=left, b=right, autojunk=False).get_opcodes()
    _, start, end, new_start, new_end = max(
        (item for item in opcodes if item[0] != "equal"),
        key=lambda item: item[2] - item[1] + item[4] - item[3],
    )
    return TextChange(
        topic,
        before,
        after,
        _excerpt(left, start, end),
        _excerpt(right, new_start, new_end),
        True,
    )


def _focus_readings(
    before: pd.DataFrame,
    annual: pd.DataFrame,
    windows: pd.DataFrame,
    cutoff: date,
) -> tuple[FocusReading, ...]:
    """Convert the dashboard's cut to dated export rows.

    Args:
        before: Latest pre-decision estimates for the two meeting targets.
        annual: Annual projections available in the selected pre-decision cut.
        windows: Data shown in the decision windows at the selected cut.
        cutoff: Last included BCB publication day.

    Returns:
        Verified Focus readings with units, dates and statistical context.
    """
    result = []
    for group, frame in (
        ("Focus por reunião", before),
        ("Focus anual", annual),
        ("Focus nas janelas", windows),
    ):
        for item in frame.to_dict("records"):
            publication = item.get("published_on")
            if (
                publication is None
                or pd.isna(publication)
                or publication.date() > cutoff
            ):
                continue
            indicator = str(item["indicator"])
            code = item.get("target_meeting")
            horizon = (
                str(code) if pd.notna(code) else str(int(item["target_year"]))
            )
            unit = "%"
            if indicator == "Selic":
                unit = "% a.a."
            elif indicator == "Câmbio":
                unit = "R$/US$"
            elif indicator.startswith(("Resultado ", "Dívida ")):
                unit = "% do PIB"
            result.append(
                FocusReading(
                    group,
                    indicator,
                    horizon,
                    float(item["median"]),
                    unit,
                    item["observation"].date(),
                    publication.date(),
                    float(item["stddev"])
                    if pd.notna(item.get("stddev"))
                    else None,
                    int(item["respondents"])
                    if pd.notna(item.get("respondents"))
                    else None,
                    float(item["revision"])
                    if pd.notna(item.get("revision"))
                    else None,
                    int(item["window"])
                    if pd.notna(item.get("window"))
                    else None,
                )
            )
    return tuple(result)


def build_note(
    meeting: Meeting,
    prior: Meeting | None,
    rates: tuple[float | None, float | None],
    kind: ReleaseKind | None,
    documents: tuple[Release | None, Release | None],
    projections: tuple[ProjectionChange, ...],
    focus_cutoff: date | None,
    focus_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    sources: tuple[NoteSource, ...],
) -> MeetingNote:
    """Pin all evidence used by the PDF and CSV for a single meeting.

    Args:
        meeting: Scheduled or published Copom meeting.
        prior: Preceding meeting from the official catalog, if available.
        rates: Official target and its change from the previous meeting.
        kind: Official document type selected for comparison.
        documents: Previous and current documents of that type.
        projections: Aligned inflation projections from the documents.
        focus_cutoff: Last included Focus publication day, when verified.
        focus_frames: Pre-decision, annual and window readings shown in Focus.
        sources: Official links used in the note.

    Returns:
        One portable snapshot used by both export formats.
    """
    original, current = documents
    rate, change = rates
    target = Decimal(str(round(rate, 4))) if rate is not None else None
    delta = Decimal(str(round(change, 4))) if change is not None else None
    if meeting.statement:
        decision = _MEETING_PREFIX.sub("", meeting.statement.title).strip()
        if target is None and (match := _SELIC.search(decision)):
            target = Decimal(match[1].replace(",", "."))
    elif target is not None:
        decision = "Meta Selic definida pelo Copom."
    else:
        decision = "Decisão oficial indisponível para esta reunião."
    previous = (
        target - delta if target is not None and delta is not None else None
    )
    if previous is None and prior and prior.statement:
        if match := _SELIC.search(prior.statement.title):
            previous = Decimal(match[1].replace(",", "."))
    if delta is None and target is not None and previous is not None:
        delta = target - previous
    topics = [
        ("Balanço de riscos", "risks"),
        ("Sinalização futura", "guidance"),
    ]
    if not any(item.change is not None for item in projections) and any(
        document and document.projection_notes for document in documents
    ):
        topics.insert(0, ("Projeções no texto oficial", "projection_notes"))
    wording = tuple(
        _wording(
            topic, getattr(original, field, ()), getattr(current, field, ())
        )
        for topic, field in topics
    )
    return MeetingNote(
        date.fromisoformat(meeting.decision_date),
        meeting.number,
        meeting.number - 1 if meeting.number and meeting.number > 1 else None,
        decision,
        target,
        previous,
        delta,
        kind,
        projections,
        wording,
        focus_cutoff,
        _focus_readings(*focus_frames, focus_cutoff) if focus_cutoff else (),
        sources,
    )


def _csv_text(value: str) -> str:
    """Keep a source passage as literal text in spreadsheet applications.

    Args:
        value: Text from an official publication.

    Returns:
        Original text, quoted as a literal if it resembles a formula.
    """
    return (
        "'" + value
        if value.lstrip().startswith(("=", "+", "-", "@"))
        else value
    )


def note_csv(note: MeetingNote) -> bytes:
    """Serialize the decision, evidence and dated observations as UTF-8 CSV.

    Args:
        note: Pinned meeting note with official sources.

    Returns:
        Comma-delimited CSV with ISO dates and an Excel-compatible UTF-8 BOM.
    """
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=_CSV_COLUMNS)
    writer.writeheader()
    common = {
        "reuniao": note.number,
        "reuniao_anterior": note.previous_number,
        "data_decisao": note.reference,
        "corte_focus": note.focus_cutoff,
    }
    urls = {source.role: source.url for source in note.sources}
    comparison = {
        "documento_comparado": note.comparison_kind,
        "fonte_anterior": urls.get("comparacao_anterior"),
        "fonte_atual": urls.get("comparacao_atual"),
    }
    writer.writerow(
        {
            **common,
            "secao": "Decisão",
            "indicador": "Meta Selic",
            "valor_anterior": note.previous_target,
            "valor_atual": note.target,
            "variacao": note.target_change,
            "unidade": "% a.a.",
            "unidade_variacao": "p.p.",
            "texto_atual": _csv_text(note.decision),
            "fonte_anterior": urls.get("decisao_anterior")
            or urls.get("selic"),
            "fonte_atual": urls.get("decisao") or urls.get("selic"),
        }
    )
    for item in note.projections:
        writer.writerow(
            {
                **common,
                **comparison,
                "secao": "Projeções do Copom",
                "indicador": item.index,
                "horizonte": item.horizon,
                "valor_anterior": item.before,
                "valor_atual": item.after,
                "variacao": item.change,
                "unidade": "%",
                "unidade_variacao": "p.p.",
            }
        )
    for wording in note.wording:
        status = (
            "Redação alterada"
            if wording.changed
            else "Redação mantida"
            if wording.changed is False
            else "Comparação indisponível"
        )
        writer.writerow(
            {
                **common,
                **comparison,
                "secao": "Comparação textual",
                "indicador": wording.topic,
                "situacao": status,
                "texto_anterior": _csv_text(wording.before),
                "texto_atual": _csv_text(wording.after),
            }
        )
    for reading in note.focus:
        writer.writerow(
            {
                **common,
                "secao": reading.group,
                "indicador": reading.indicator,
                "horizonte": reading.horizon,
                "valor_atual": reading.median,
                "unidade": reading.unit,
                "coleta": reading.observation,
                "publicacao": reading.publication,
                "variacao": reading.revision,
                "unidade_variacao": reading.unit
                if reading.unit == "R$/US$"
                else "p.p.",
                "desvio_padrao_pp": reading.deviation,
                "respondentes": reading.respondents,
                "janela_dias": reading.window,
                "fonte_atual": urls.get("focus"),
            }
        )
    if not note.focus:
        writer.writerow(
            {
                **common,
                "secao": "Focus",
                "situacao": "Sem dados no corte",
                "fonte_atual": urls.get("focus"),
            }
        )
    for source in note.sources:
        writer.writerow(
            {
                **common,
                "secao": "Fontes oficiais",
                "indicador": source.label,
                "fonte_atual": source.url,
            }
        )
    return output.getvalue().encode("utf-8-sig")
