"""Render the official Copom meeting page and same-document comparison."""

import re
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from difflib import SequenceMatcher
from html import escape
from zoneinfo import ZoneInfo

import streamlit as st

from lastro_ai.api.copom import Meeting, ProjectionChange, Release, ReleaseRef

_AGENDA = "https://www.bcb.gov.br/controleinflacao/copom#calendario"
_BRASILIA = ZoneInfo("America/Sao_Paulo")


def _date_label(iso: str) -> str:
    """Format an official date for the Portuguese-language dashboard.

    Args:
        iso: ISO calendar date.

    Returns:
        Day, month and year in Brazilian display order.
    """
    return f"{date.fromisoformat(iso):%d/%m/%Y}"


def _meeting_days(meeting: Meeting) -> str:
    """Format the published schedule for a meeting.

    Args:
        meeting: Official session range and decision date.

    Returns:
        One date or the official date range.
    """
    end = _date_label(meeting.decision_date)
    if meeting.first_day and meeting.first_day != meeting.decision_date:
        return f"{_date_label(meeting.first_day)} a {end}"
    return end


def _render_minutes_status(
    meeting: Meeting,
    now: datetime,
    analyzed: bool,
    official_url: Callable[[ReleaseRef], str],
) -> None:
    """Show the latest meeting's official publication and analysis status.

    Args:
        meeting: Latest completed meeting in the available catalog.
        now: Current date and time in Brasília.
        analyzed: Whether the language analysis is in the published corpus.
        official_url: Resolve the BCB link for a published document.
    """
    title = (
        f"Ata da {meeting.number}ª reunião"
        if meeting.number
        else "Ata da reunião"
    )
    period = f"Reunião de **{_meeting_days(meeting)}**."
    key = meeting.number or meeting.decision_date
    link = f"[Ver reunião](?reuniao={key})"
    heading = "**Última reunião do Copom**\n\n"
    if meeting.minutes:
        date_label = _date_label(meeting.minutes.published_on)
        analysis = (
            "O escore da ata está disponível na aba **Linguagem**."
            if analyzed
            else "O escore da ata ainda não está disponível no acervo."
        )
        url = official_url(meeting.minutes)
        st.success(
            heading + f"**{title} publicada**\n\n{period} "
            f"Publicação em **{date_label}**. {analysis}\n\n"
            f"[Ver ata no Banco Central]({url}) · {link}",
            icon=":material/check_circle:",
        )
        return

    status = "ainda indisponível no painel"
    detail = (
        "A agenda carregada está sem previsão de divulgação para esta ata."
    )
    if meeting.minutes_expected_at:
        expected = datetime.fromisoformat(meeting.minutes_expected_at)
        timing = f"**{expected:%d/%m/%Y às %H:%M}** (horário de Brasília)"
        if now < expected:
            status = "aguardando divulgação"
            detail = f"O Banco Central prevê a divulgação para {timing}."
        else:
            detail = (
                f"A agenda do Banco Central indicava {timing}. "
                "O documento ainda não consta no catálogo carregado."
            )
    st.warning(
        heading + f"**{title} {status}**\n\n{period} {detail} "
        f"O escore da ata fica disponível após a indexação."
        f"\n\n{link}",
        icon=":material/schedule:",
    )


def render_calendar(
    meetings: tuple[Meeting, ...],
    analyzed: frozenset[int],
    official_url: Callable[[ReleaseRef], str],
) -> None:
    """Show the last completed meeting's status and the upcoming schedule.

    Args:
        meetings: The normalized catalog and meeting agenda.
        analyzed: Meeting numbers with available language analysis.
        official_url: Resolve the BCB link for a published document.
    """
    now = datetime.now(_BRASILIA)
    today = now.date().isoformat()
    completed = max(
        (
            item
            for item in meetings
            if item.decision_date < today
            or (
                item.decision_date == today
                and (item.statement or item.minutes)
            )
        ),
        key=lambda item: item.decision_date,
        default=None,
    )
    scheduled = [
        item
        for item in meetings
        if item.first_day and item.decision_date >= today and item != completed
    ]
    if completed:
        _render_minutes_status(
            completed, now, completed.number in analyzed, official_url
        )
    if scheduled:
        with st.expander("Próximas reuniões"):
            for item in scheduled:
                days = _meeting_days(item)
                description = f"[{days}](?reuniao={item.decision_date})"
                if item.minutes_expected_at:
                    minute = datetime.fromisoformat(item.minutes_expected_at)
                    description += (
                        f" · Ata prevista para {minute:%d/%m/%Y às %H:%M}"
                    )
                st.markdown(description)
    else:
        st.caption("Sem próximas reuniões na agenda carregada.")
    st.markdown(f"[Consultar o calendário no Banco Central]({_AGENDA})")


def _value(value: Decimal, *, delta: bool = False) -> str:
    """Format a projection level or a change in percentage points.

    Args:
        value: Exact number from the official table or a calculated difference.
        delta: Whether to show a sign and use percentage points.

    Returns:
        Localized value with its unit.
    """
    display = f"{value:+f}" if delta and value else f"{value:f}"
    whole, _, fractional = display.partition(".")
    unit = " p.p." if delta else "%"
    return f"{whole},{fractional.rstrip('0') or '0'}{unit}"


def _projection_table(comparisons: tuple[ProjectionChange, ...]) -> None:
    """Compare projections only for the same price index and horizon.

    Args:
        comparisons: Official projections paired by their calendar horizons.
    """
    if not comparisons:
        st.caption(
            "Tabela de projeções indisponível nos documentos carregados."
        )
        return
    rows = []
    for item in comparisons:
        rows.append(
            {
                "Índice": item.index,
                "Horizonte": item.horizon,
                "Anterior": _value(item.before)
                if item.before is not None
                else "—",
                "Atual": _value(item.after) if item.after is not None else "—",
                "Variação": _value(item.change, delta=True)
                if item.change is not None
                else "—",
            }
        )
    st.table(rows, hide_index=True, width="stretch")


def _passages(older: tuple[str, ...], newer: tuple[str, ...]) -> None:
    """Present source wording side by side and emphasize changed words.

    Args:
        older: Official passages from the preceding meeting.
        newer: Official passages from the selected meeting.
    """
    passages = (older, newer)
    changed: tuple[set[int], set[int]] = (set(), set())
    if older and newer:
        words = [
            "\n".join(
                re.sub(r"^\d+\.\s+", "", excerpt) for excerpt in side
            ).split()
            for side in passages
        ]
        matcher = SequenceMatcher(a=words[0], b=words[1], autojunk=False)
        for tag, start, end, new_start, new_end in matcher.get_opcodes():
            if tag != "equal":
                changed[0].update(range(start, end))
                changed[1].update(range(new_start, new_end))
        st.caption(
            "Mesma redação nos trechos selecionados."
            if not any(changed)
            else "As mudanças de redação aparecem em negrito."
        )
    for label, excerpts, differences, column in zip(
        ("Anterior", "Atual"), passages, changed, st.columns(2), strict=True
    ):
        with column:
            st.caption(label)
            if not excerpts:
                st.caption("Trecho indisponível.")
            offset = 0
            for passage in excerpts:
                text = re.sub(r"^\d+\.\s+", "", passage)
                prefix = escape(passage[: len(passage) - len(text)])
                tokens = text.split()
                marked = " ".join(
                    f"<strong>{escape(word)}</strong>"
                    if index in differences
                    else escape(word)
                    for index, word in enumerate(tokens, start=offset)
                )
                st.html(f"<p>{prefix}{marked}</p>")
                offset += len(tokens)


def _source(ref: ReleaseRef | None, text: Release | None) -> None:
    """Show the official source associated with a comparison column.

    Args:
        ref: Published-edition identity in the catalog.
        text: Evidence and source URL supplied for the edition.
    """
    if ref and text:
        publication = _date_label(ref.published_on)
        label = f"{ref.number}ª reunião · publicação de {publication}"
        st.markdown(f"[{label}]({text.url})")
    elif ref:
        st.caption(
            f"Texto da {ref.number}ª reunião indisponível para comparação."
        )
    else:
        st.caption("Documento da reunião anterior indisponível.")


def render_meeting(
    meeting: Meeting,
    prior: Meeting | None,
    load: Callable[[ReleaseRef], Release | None],
    compare: Callable[
        [Release | None, Release | None], tuple[ProjectionChange, ...]
    ],
) -> None:
    """Show the publication status and compare like documents across meetings.

    Args:
        meeting: Selected scheduled or historical meeting.
        prior: Immediately preceding official meeting, if covered.
        load: Read one official publication with evidence and provenance.
        compare: Match the official projections from the two documents.
    """
    title = (
        f"{meeting.number}ª reunião do Copom"
        if meeting.number
        else "Reunião do Copom"
    )
    st.header(title)
    st.caption(_meeting_days(meeting))
    statement_column, minutes_column = st.columns(2)
    with statement_column:
        st.markdown("**Comunicado**")
        if meeting.statement:
            st.text(meeting.statement.title, width="stretch")
            st.caption(
                f"Publicado em {_date_label(meeting.statement.published_on)}."
            )
        else:
            st.caption("Comunicado indisponível no catálogo do Banco Central.")
    with minutes_column:
        st.markdown("**Ata**")
        if meeting.minutes:
            st.caption(
                f"Publicada em {_date_label(meeting.minutes.published_on)}."
            )
        elif meeting.minutes_expected_at:
            expected = datetime.fromisoformat(meeting.minutes_expected_at)
            st.caption(
                f"Prevista para {expected:%d/%m/%Y às %H:%M} (Brasília)."
            )
        else:
            st.caption(
                "Ata indisponível no catálogo e sem data na agenda carregada."
            )

    options = {}
    if meeting.statement:
        options["Comunicado"] = (
            meeting.statement,
            prior.statement if prior else None,
        )
    if meeting.minutes:
        options["Ata"] = (meeting.minutes, prior.minutes if prior else None)
    if options:
        with st.expander("Comparação com a reunião anterior"):
            _render_comparison(meeting, options, load, compare)


def _render_comparison(
    meeting: Meeting,
    options: dict[str, tuple[ReleaseRef, ReleaseRef | None]],
    load: Callable[[ReleaseRef], Release | None],
    compare: Callable[
        [Release | None, Release | None], tuple[ProjectionChange, ...]
    ],
) -> None:
    """Show the previous and current publications of the selected type.

    Args:
        meeting: Meeting selected in the dashboard.
        options: Document pairs by publication type.
        load: Accessor for official publication evidence.
        compare: Function that matches projections by horizon.
    """
    default = next(reversed(options))
    choice = default
    if len(options) > 1:
        tag = meeting.number or meeting.decision_date
        choice = (
            st.segmented_control(
                "Documento da comparação",
                list(options),
                default=default,
                required=True,
                key=f"copom_comparison_{tag}",
            )
            or default
        )
    else:
        st.caption(f"Documento da comparação · {choice}")
    current_ref, older_ref = options[choice]
    current = load(current_ref)
    older = load(older_ref) if older_ref else None
    for label, ref, text, column in zip(
        ("Reunião anterior", "Reunião atual"),
        (older_ref, current_ref),
        (older, current),
        st.columns(2),
        strict=True,
    ):
        with column:
            st.caption(label)
            _source(ref, text)
    if not current and not older:
        return
    with st.expander("Projeções de inflação", expanded=True):
        _projection_table(compare(older, current))
        if any(item and not item.projections for item in (older, current)):
            before = older.projection_notes if older else ()
            after = current.projection_notes if current else ()
            if before or after:
                st.markdown("**Projeções no texto oficial**")
                _passages(before, after)
    for label, field in (
        ("Balanço de riscos", "risks"),
        ("Sinalização futura", "guidance"),
    ):
        with st.expander(label):
            _passages(getattr(older, field, ()), getattr(current, field, ()))
