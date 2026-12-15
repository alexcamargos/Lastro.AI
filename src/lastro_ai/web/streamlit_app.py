"""Streamlit dashboard for Copom meetings and published evidence."""

from datetime import date, datetime, timedelta
from functools import partial
from textwrap import fill
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st
from loguru import logger

from lastro_ai import bootstrap
from lastro_ai import config as Cfg
from lastro_ai.api.copom import Meeting
from lastro_ai.core.copom_analytics import (
    load_copom_lexicon,
    vocabulary_summary,
)
from lastro_ai.core.copom_comparison import compare_projections
from lastro_ai.core.copom_feed import release_url
from lastro_ai.core.focus import (
    focus_windows,
    meeting_focus_codes,
    meeting_focus_readings,
)
from lastro_ai.web.copom_meeting import render_calendar, render_meeting
from lastro_ai.web.copom_reading import (
    render_guidance,
    render_reading,
    render_statement_tones,
    render_tone_help,
)
from lastro_ai.web.copom_vocabulary_comparison import (
    render_semester_comparison,
)
from lastro_ai.web.document_chat import open_chat, render_chat
from lastro_ai.web.focus_panel import render_focus

_SELIC_SOURCE = "https://www.bcb.gov.br/controleinflacao/historicotaxasjuros"
_CHART_METADATA = {"embedOptions": {"actions": False}}
_BRASILIA = ZoneInfo("America/Sao_Paulo")
_SECTIONS = {
    "leitura": "Leitura da ata",
    "focus": "Focus",
    "historico": "Histórico",
    "linguagem": "Linguagem",
    "vocabulario": "Vocabulário",
    "selic": "Conferência Selic",
}

st.set_page_config(page_title="Política monetária | Lastro.ai", layout="wide")
st.html(
    """
    <script>
    document.documentElement.lang = 'pt-BR';
    if (!document.documentElement.dataset.lastroWidgets) {
        document.documentElement.dataset.lastroWidgets = 'localized';
        const labels = {
            'Send message': 'Enviar pergunta', 'Close': 'Fechar',
            'Show data': 'Exibir dados', 'Fullscreen': 'Tela cheia',
            'Link to heading': 'Link para esta seção',
        };
        let queued = false;
        const update = () => {
            queued = false;
            for (const [original, translated] of Object.entries(labels)) {
                document.querySelectorAll(`[aria-label="${original}"]`)
                    .forEach(element => {
                        element.setAttribute('aria-label', translated);
                    });
            }
            const app = document.querySelector('[data-testid="stApp"]');
            if (app) {
                const color = getComputedStyle(app).backgroundColor;
                const red = Number(color.match(/\\d+/)?.[0]);
                app.dataset.lastroScheme = red < 128 ? 'dark' : 'light';
            }
        };
        const observer = new MutationObserver(() => {
            if (!queued) {
                queued = true;
                requestAnimationFrame(update);
            }
        });
        observer.observe(document.documentElement, {
            childList: true, subtree: true, attributes: true,
            attributeFilter: ['aria-label', 'class'],
        });
        update();
    }
    </script>
    <style>
    [data-lastro-scheme="dark"] .st-key-open_document_chat button {
        color: #211632;
    }
    [data-lastro-scheme="dark"] [data-testid="stChatInputSubmitButton"] {
        color: #211632;
    }
    @media (max-width: 640px) {
        .st-key-painel [role="tablist"] {
            flex-wrap: wrap;
            gap: 0 0.75rem;
        }
    }
    </style>
    """,
    unsafe_allow_javascript=True,
)


@st.cache_data(show_spinner="Lendo o acervo do Copom…", max_entries=8)
def _load_data(
    versions: tuple[str, str, bytes],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the published versions identified by the cache key.

    Args:
        versions: Corpus and official rate paths and lexicon bytes.

    Returns:
        Meeting, vocabulary and rate comparison tables.
    """
    meetings, vocabulary, audit = bootstrap.dashboard_data(versions)
    return (
        pd.DataFrame(meetings),
        pd.DataFrame(vocabulary),
        pd.DataFrame(audit),
    )


@st.cache_data(show_spinner=False, max_entries=4)
def _load_focus(version: str) -> pd.DataFrame:
    """Load the pinned Focus observations in chronological order.

    Args:
        version: Published Parquet path, or an empty string.

    Returns:
        Market expectations sorted by observation date.
    """
    data = bootstrap.dashboard_focus(version)
    if data.empty:
        return data
    data["observation"] = pd.to_datetime(data["observation"])
    if "published_on" in data:
        data["published_on"] = pd.to_datetime(data["published_on"])
    return data.sort_values("observation")


def _meeting_downloads(
    meeting: Meeting,
    prior: Meeting | None,
    row: pd.Series,
    as_of: date | None,
    readings: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Prepare both exports only when the meeting note section is opened.

    Args:
        meeting: Selected Copom meeting.
        prior: Published meeting immediately preceding it.
        row: Any official rate and indexed minutes reference in the dashboard.
        as_of: Publication cutoff selected in the Focus tab.
        readings: Pre-decision, annual and window data shown in the tab.
    """
    tag = str(meeting.number or meeting.decision_date)
    section = st.expander(
        "Exportar nota da reunião", key=f"nota_{tag}", on_change="rerun"
    )
    if not section.open:
        return
    rate, change, source = (
        row.get("selic"),
        row.get("selic_change"),
        row.get("source"),
    )
    rates = (
        float(rate) if rate is not None and pd.notna(rate) else None,
        float(change) if change is not None and pd.notna(change) else None,
    )
    pdf, csv = bootstrap.dashboard_note(
        meeting,
        prior,
        rates,
        source if isinstance(source, str) else None,
        as_of,
        readings,
    )
    basename = f"copom-{tag}" + (f"-focus-{as_of}" if as_of else "")
    with section, st.container(horizontal=True):
        st.download_button(
            "Baixar PDF",
            pdf,
            f"{basename}.pdf",
            "application/pdf",
            icon=":material/picture_as_pdf:",
            on_click="ignore",
        )
        st.download_button(
            "Baixar CSV",
            csv,
            f"{basename}.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
        )


def _set_focus_cutoff(key: str, value: date) -> None:
    """Apply the public comparison window to its bound date filter.

    Args:
        key: Date-input state for the selected meeting.
        value: Latest publication date included in the comparison.
    """
    st.session_state[f"{key}_requested"] = value


def _render_focus_tab(
    data: pd.DataFrame,
    row: pd.Series,
    meeting: Meeting,
    meetings: tuple[Meeting, ...],
) -> date | None:
    """Apply the publication cutoff before calculating Focus indicators.

    Args:
        data: Full published Focus generation for the meeting.
        row: Selected meeting and any available official decision data.
        meeting: Agenda and publication records for the selected meeting.
        meetings: Official catalog used to identify scheduled Focus targets.

    Returns:
        Selected publication cutoff, when published dates are available.
    """
    st.header("Focus antes e depois da decisão")
    cutoff = pd.Timestamp(row["reference_date"])
    scheduled = tuple(
        item.decision_date
        for item in meetings
        if item.first_day and item.decision_date.startswith(f"{cutoff.year}-")
    )
    codes = meeting_focus_codes(data, cutoff, scheduled)
    as_of = None
    comparison_cutoff = cutoff
    if not data.empty and "published_on" in data:
        today = datetime.now(_BRASILIA).date()
        default = min(today, cutoff.date() - timedelta(days=1))
        first_day = data["observation"].min().date()
        focus_key = f"focus_publicacao_{cutoff:%Y-%m-%d}"
        requested = st.session_state.pop(f"{focus_key}_requested", None)
        if requested is not None:
            st.session_state[focus_key] = requested
        as_of = (
            st.date_input(
                "Publicações do Focus até",
                value=default if requested is None else None,
                min_value=min(default, first_day),
                max_value=today,
                format="DD/MM/YYYY",
                key=focus_key,
                bind="query-params",
                help="Inclui as divulgações feitas até o fim do dia.",
            )
            or default
        )
        latest = data["published_on"].max()
        if as_of < cutoff.date():
            st.caption(
                "O corte atual mostra as expectativas anteriores à decisão. "
                "As janelas posteriores dependem das publicações do Focus."
            )
        if pd.notna(latest):
            through = min(
                today, latest.date(), cutoff.date() + timedelta(days=14)
            )
            if through > max(as_of, cutoff.date()):
                st.button(
                    "Incluir publicações após a decisão",
                    on_click=_set_focus_cutoff,
                    args=(focus_key, through),
                )
        selected = pd.Timestamp(as_of)
        data = data.loc[data["published_on"].le(selected)]
        comparison_cutoff = min(cutoff, selected + pd.Timedelta(days=1))
    elif not data.empty:
        st.caption(
            "Atualize o acervo com `uv run lastro refresh_focus` para "
            "filtrar pelas datas oficiais de publicação."
        )
    snapshots = focus_windows(data, cutoff, codes)
    comparison = bootstrap.compare_focus(data, comparison_cutoff)
    before = meeting_focus_readings(data, cutoff, codes)
    annual = comparison
    if not comparison.empty:
        annual = comparison.loc[
            comparison["target_year"].between(cutoff.year, cutoff.year + 3)
        ]
    _meeting_downloads(
        meeting,
        bootstrap.preceding_meeting(meeting, meetings),
        row,
        as_of,
        (before, annual, snapshots),
    )
    render_focus(
        data,
        row,
        snapshots,
        codes,
        comparison,
        before,
        as_of,
    )
    return as_of


def _focus_decision(meeting: Meeting) -> pd.Series:
    """Supply the Focus view with decision data before the minutes are indexed.

    Args:
        meeting: Selected Copom meeting from the official catalog.

    Returns:
        Decision date, official rate and publication date when available.
    """
    try:
        rate, change = bootstrap.dashboard_meeting_rate(meeting.number)
    except (OSError, ValueError, KeyError) as error:
        logger.warning("Falha ao abrir a meta Selic para o Focus: {}", error)
        rate, change = None, None
    return pd.Series(
        {
            "reference_date": meeting.decision_date,
            "selic": rate,
            "selic_change": change,
            "publication_date": (
                meeting.minutes.published_on if meeting.minutes else None
            ),
        }
    )


def _official_meetings() -> tuple[Meeting, ...]:
    """Read the official dashboard catalog independently of the search index.

    Returns:
        The official catalog or an empty collection if it is unavailable.
    """
    try:
        return bootstrap.dashboard_meetings()
    except (OSError, ValueError, KeyError, TypeError) as error:
        logger.warning(
            "Falha ao abrir o calendário e as publicações: {}", error
        )
        return ()


@st.fragment(run_every="30s")
def _meeting_overview(
    meetings: tuple[Meeting, ...],
    analyzed: frozenset[int],
) -> None:
    """Refresh the calendar after the background collector publishes data.

    Args:
        meetings: Catalog that produced the page's meeting options.
        analyzed: Meeting numbers with available language analysis.
    """
    latest = _official_meetings()
    if latest != meetings:
        st.rerun()
    with st.expander(
        "Calendário do Copom",
        icon=":material/event:",
        type="compact",
        width=380,
    ):
        render_calendar(latest, analyzed, release_url)


def _remember_meeting() -> None:
    """Put the selected meeting number or scheduled date in its URL."""
    st.query_params["reuniao"] = str(st.session_state["reuniao"])


def _select_meeting(options: dict[int | str, Meeting]) -> int | str:
    """Select a meeting while honoring existing links and agenda date links.

    Args:
        options: Meetings keyed by official number or scheduled decision date.

    Returns:
        The selected option key.
    """
    keys = sorted(
        options, key=lambda key: options[key].decision_date, reverse=True
    )
    labels = {}
    links: dict[str, int | str] = {}
    for key in keys:
        meeting = options[key]
        day = date.fromisoformat(meeting.decision_date)
        title = (
            f"{key}ª reunião" if isinstance(key, int) else "Reunião prevista"
        )
        labels[key] = f"{title} · {day:%d/%m/%Y}"
        links.update(
            {str(key): key, meeting.decision_date: key, labels[key]: key}
        )
    today = datetime.now(_BRASILIA).date().isoformat()
    default = next(
        (key for key in keys if options[key].decision_date <= today), keys[-1]
    )
    if st.session_state.get("reuniao") not in options:
        requested = links.get(st.query_params.get("reuniao", ""))
        st.session_state["reuniao"] = requested or default
    return (
        st.selectbox(
            "Reunião do Copom",
            keys,
            format_func=labels.__getitem__,
            filter_mode="contains",
            width=380,
            key="reuniao",
            on_change=_remember_meeting,
        )
        or default
    )


def _history_chart(
    meetings: pd.DataFrame, meeting: int | None, field: str, label: str
) -> alt.LayerChart:
    """Plot the published series and mark the active meeting.

    Args:
        meetings: Published meetings ordered by date.
        meeting: Selected meeting number when covered by the corpus.
        field: Metric column to plot.
        label: Axis and tooltip label.

    Returns:
        Theme-aware Altair chart for a historical series.
    """
    points = meetings[["reference_date", "meeting_number", field]].dropna()
    scale = (
        alt.Scale(domain=[-1, 1])
        if field == "sentiment_score"
        else alt.Scale()
    )
    series = alt.Chart(points).encode(
        x=alt.X(
            "reference_date:T",
            title="Ano da reunião",
            axis=alt.Axis(format="%Y", tickCount="year"),
        ),
        y=alt.Y(f"{field}:Q", title=label, scale=scale),
        tooltip=[
            alt.Tooltip("meeting_number:O", title="Reunião"),
            alt.Tooltip("reference_date:T", title="Data", format="%d/%m/%Y"),
            alt.Tooltip(f"{field}:Q", title=label, format=".2f"),
        ],
    )
    layers = [series.mark_line(strokeWidth=2.5, point=len(points) == 1)]
    description = f"Histórico de {label}."
    if meeting is not None:
        selected = series.transform_filter(alt.datum.meeting_number == meeting)
        layers.append(selected.mark_point(filled=True, size=125))
        description += " Ponto da reunião selecionada, quando há dado."
    return alt.LayerChart(
        layer=layers,
        height=275,
        description=description,
        usermeta=_CHART_METADATA,
    )


def _render_history(meetings: pd.DataFrame, meeting: int | None) -> None:
    """Show the longitudinal series and the coverage of the local corpus.

    Args:
        meetings: All available Copom minutes and matched official targets.
        meeting: Selected meeting number when covered by the corpus.
    """
    st.header("Histórico das reuniões")
    if meetings.empty:
        st.info("O acervo ainda não tem atas analisadas.")
        return
    first, last = meetings["meeting_number"].iloc[[0, -1]]
    coverage = (
        f"Atas no acervo: {len(meetings)}. "
        f"Cobertura da {first}ª à {last}ª reunião."
    )
    if meeting is not None:
        coverage += f" O ponto destaca a {meeting}ª reunião quando há dado."
    st.caption(coverage)
    rates, tone = st.columns(2, gap="large")
    with rates:
        st.subheader("Evolução da Selic")
        if meetings["selic"].notna().any():
            st.altair_chart(
                _history_chart(meetings, meeting, "selic", "Meta Selic (%)")
            )
        else:
            st.info("O histórico oficial de metas Selic está indisponível.")
    with tone:
        st.subheader("Tom das atas")
        st.altair_chart(
            _history_chart(
                meetings, meeting, "sentiment_score", "Escore de tom"
            )
        )
    with st.expander("Ver dados do histórico"):
        history = (
            meetings[
                [
                    "meeting_number",
                    "reference_date",
                    "selic",
                    "sentiment_score",
                ]
            ]
            .iloc[::-1]
            .copy()
        )
        history["reference_date"] = pd.to_datetime(
            history["reference_date"]
        ).dt.strftime("%d/%m/%Y")
        for column, precision in (("selic", 2), ("sentiment_score", 3)):
            history[column] = history[column].map(
                lambda value: (
                    f"{value:.{precision}f}".replace(".", ",")
                    if pd.notna(value)
                    else "—"
                )
            )
        history.columns = ["Reunião", "Data", "Meta Selic (%)", "Tom da ata"]
        st.table(history, hide_index=True, height=360, border="horizontal")


@st.fragment(run_every="30s")
def _statement_language(
    meeting: Meeting, previous: Meeting | None, lexicon_source: bytes | None
) -> None:
    """Refresh the statement scores while normalized prose becomes available.

    Args:
        meeting: Selected meeting from the official calendar.
        previous: Immediately preceding meeting, when known.
        lexicon_source: Lexicon version used by the dashboard.
    """
    st.subheader("Tom do comunicado")
    current = meeting.statement
    if current is None:
        st.caption("O comunicado desta reunião ainda não está no catálogo.")
        return
    prior = previous.statement if previous else None
    try:
        tones = bootstrap.dashboard_statement_tones(
            current, prior, lexicon_source
        )
    except (OSError, ValueError) as error:
        logger.warning("Falha ao calcular o escore do comunicado: {}", error)
        st.warning("O escore lexical do comunicado está indisponível.")
        return
    render_statement_tones(current, prior, tones, release_url)


def _minutes_language(row: pd.Series) -> None:
    """Explain the lexical score for the active meeting.

    Args:
        row: Analysis of the selected meeting.
    """
    st.subheader("Tom da ata")
    score, hawkish, dovish = st.columns(3)
    score.metric(
        "Escore lexical",
        f"{row['lexical_sentiment_score']:+.3f}".replace(".", ","),
        border=True,
    )
    hawkish.metric("Peso hawkish", int(row["hawkish_hits"]), border=True)
    dovish.metric("Peso dovish", int(row["dovish_hits"]), border=True)
    render_guidance(row)


def _vocabulary_chart(
    terms: pd.DataFrame, field: str, upper: int, color: str, label: str
) -> alt.LayerChart:
    """Plot up to eight terms with full labels and direct counts.

    Args:
        terms: Frequencies for a single vocabulary class.
        field: Count used for ranking and bar lengths.
        upper: Shared upper scale bound for comparable charts.
        color: Color of the bars for this class.
        label: Human-readable class name for the chart description.

    Returns:
        Horizontal bars with wrapped terms above and selected counts at the
        ends. Both counts are available in the tooltips.
    """
    ordered = terms.sort_values([field, "termo"], ascending=[False, True])
    ranked = ordered.head(8).assign(
        rotulo=lambda rows: rows["termo"].map(lambda term: fill(term, 34)),
        valor=lambda rows: rows[field].map(
            lambda count: f"{count:,}".replace(",", ".")
        ),
    )
    line_height = 15
    extra_lines = max(1, int(ranked["rotulo"].str.count("\n").max()))
    label_offset = extra_lines * 7
    bar_offset = label_offset + 9
    count_space = 12 + 8 * len(f"{upper:,}")
    rows = alt.Chart(ranked).encode(
        y=alt.Y("termo:N", sort=ranked["termo"].tolist(), axis=None),
        tooltip=[
            alt.Tooltip("termo:N", title="Termo"),
            alt.Tooltip("ocorrencias:Q", title="Ocorrências", format="d"),
            alt.Tooltip("atas:Q", title="Atas com o termo", format="d"),
        ],
    )
    x = alt.X(
        f"{field}:Q",
        title=None,
        scale=alt.Scale(
            domain=[0, upper],
            rangeMax=alt.ExprRef(expr=f"width - {count_space}"),
        ),
        axis=alt.Axis(
            format="d",
            tickCount=3,
            tickMinStep=1,
            ticks=False,
            grid=False,
            domain=True,
            domainColor="currentColor",
            domainOpacity=0.2,
            labelColor="currentColor",
            labelFontSize=10,
            labelOpacity=0.6,
        ),
    )
    bars = rows.mark_bar(
        color=color, size=10, yOffset=bar_offset, cornerRadiusEnd=3
    ).encode(x=x)
    labels = rows.mark_text(
        align="left",
        baseline="bottom",
        color="currentColor",
        dy=alt.ExprRef(
            expr=f"{label_offset} - {line_height} * "
            "(length(split(datum.rotulo, '\\n')) - 1)"
        ),
        fontSize=13,
        lineBreak="\n",
        lineHeight=line_height,
    ).encode(x=alt.value(0), text="rotulo:N")
    counts = rows.mark_text(
        align="left",
        baseline="middle",
        color="currentColor",
        dx=6,
        dy=bar_offset,
        fontSize=12,
        fontWeight=600,
        aria=False,
    ).encode(x=x, text="valor:N")
    return (bars + labels + counts).properties(
        height=alt.Step(36 + line_height * extra_lines),
        description=f"Ranking de termos da classe {label}.",
        usermeta=_CHART_METADATA,
    )


def _vocabulary_period(
    period: str, first: date, latest: date
) -> tuple[date, date] | None:
    """Select the inclusive meeting dates for the vocabulary rankings.

    Args:
        period: Period selected in the dashboard.
        first: Earliest meeting covered by the analyzed minutes.
        latest: Latest meeting covered by the analyzed minutes.

    Returns:
        Inclusive start and end dates, or None while selecting a custom range.
    """
    if period == "Personalizado":
        bounds = st.date_input(
            "Datas das reuniões",
            value=(first, latest),
            min_value=first,
            max_value=latest,
            format="DD/MM/YYYY",
            key="vocabulary_dates",
            bind="query-params",
            width=320,
        )
        return bounds if len(bounds) == 2 else None
    if period == "Todo o acervo":
        return first, latest

    months = 6 if period == "Últimos 6 meses" else 12
    start = (pd.Timestamp(latest) - pd.DateOffset(months=months)).date()
    return max(first, start), latest


def _render_vocabulary(
    meetings: pd.DataFrame,
    vocabulary: pd.DataFrame,
    lexicon_source: bytes | None,
) -> None:
    """Show class rankings and term counts for the selected meeting dates.

    Args:
        meetings: Analyzed minutes with dates and per-meeting term counts.
        vocabulary: Corpus-wide frequencies and classes from the cache.
        lexicon_source: Exact lexicon used to analyze the minutes.
    """
    st.header("Vocabulário monitorado")
    render_tone_help("vocabulary")
    if meetings.empty:
        st.info("O acervo ainda não tem atas analisadas.")
        return

    dates = pd.to_datetime(meetings["reference_date"]).dt.date
    period = st.selectbox(
        "Período das atas",
        [
            "Últimos 12 meses",
            "Últimos 6 meses",
            "Comparar semestres",
            "Todo o acervo",
            "Personalizado",
        ],
        key="vocabulary_period",
        bind="query-params",
        width=320,
        help="O recorte recente termina na última reunião com ata analisada.",
    )
    if period == "Comparar semestres":
        summarize = partial(
            vocabulary_summary, lexicon=load_copom_lexicon(lexicon_source)
        )
        render_semester_comparison(meetings, dates, summarize)
        return

    bounds = _vocabulary_period(
        period or "Últimos 12 meses", dates.min(), dates.max()
    )
    metrics = {"atas": "Atas com o termo", "ocorrencias": "Ocorrências"}
    field = st.radio(
        "Ordenar termos por",
        list(metrics),
        horizontal=True,
        format_func=metrics.__getitem__,
        key="vocabulary_metric",
        bind="query-params",
        help=(
            "Atas com o termo conta cada ata uma vez. "
            "Ocorrências inclui as repetições na mesma ata."
        ),
    )
    if bounds is None:
        st.info("Selecione a data inicial e a final.")
        return

    start, end = bounds
    selected = meetings.loc[dates.between(start, end)]
    if selected.empty:
        st.info("Não há atas analisadas no período selecionado.")
        return

    count = "1 ata" if len(selected) == 1 else f"{len(selected)} atas"
    st.caption(f"{count} no período de {start:%d/%m/%Y} a {end:%d/%m/%Y}.")
    if len(selected) < len(meetings):
        records = selected[["vocabulary"]].to_dict("records")
        vocabulary = pd.DataFrame(
            vocabulary_summary(records, load_copom_lexicon(lexicon_source))
        )
    if vocabulary.empty:
        st.info("Nenhum termo monitorado foi encontrado nas atas do período.")
        return

    st.caption("Até 8 termos por classe.")
    directional = vocabulary[vocabulary["classe"].isin(["hawkish", "dovish"])]
    if directional.empty:
        st.info("Nenhum termo hawkish ou dovish foi encontrado no período.")
    else:
        upper = int(directional[field].max())
        st.caption("Os gráficos hawkish e dovish usam a mesma escala.")
        hawkish, dovish = st.columns(2, gap="large")
        for column, name, color in (
            (hawkish, "Hawkish", "#D46A50"),
            (dovish, "Dovish", "#4A94CB"),
        ):
            terms = directional[directional["classe"] == name.lower()]
            with column:
                st.subheader(name)
                if terms.empty:
                    st.caption("Nenhum termo desta classe no período.")
                else:
                    st.altair_chart(
                        _vocabulary_chart(terms, field, upper, color, name)
                    )

    neutral = vocabulary[vocabulary["classe"] == "neutro"]
    if not neutral.empty and st.toggle(
        "Mostrar vocabulário neutro",
        value=directional.empty,
        key="show_neutral_vocabulary",
        bind="query-params",
    ):
        st.caption("Escala própria para termos sem peso no escore lexical.")
        neutral_upper = int(neutral[field].max())
        st.altair_chart(
            _vocabulary_chart(
                neutral, field, neutral_upper, "#8B7EB3", "Neutro"
            )
        )

    with st.expander("Tabela completa de termos"):
        table = vocabulary.sort_values(
            ["classe", field, "termo"], ascending=[True, False, True]
        )
        st.table(
            table.rename(
                columns={"termo": "Termo", "classe": "Classe", **metrics}
            ),
            hide_index=True,
            height=340,
            border="horizontal",
        )


def _render_audit(audit: pd.DataFrame) -> None:
    """Present the document-versus-official-rate audit.

    Args:
        audit: Comparison rows ordered by meeting number.
    """
    st.header("Conferência da meta Selic")
    st.caption(
        "O histórico oficial informa a meta e a decisão. A coluna da ata "
        "mostra a taxa identificada no PDF."
    )
    st.link_button("Histórico oficial do BCB", _SELIC_SOURCE)
    if audit.empty:
        st.info("Ainda não há taxas disponíveis para conferência.")
        return
    columns = [
        "Reunião",
        "Conferência",
        "Meta oficial (%)",
        "Extração da ata (%)",
        "Decisão oficial",
        "Referência",
    ]
    display = audit[columns].copy()
    for field in ("Meta oficial (%)", "Extração da ata (%)"):
        display[field] = display[field].map(
            lambda value: (
                "—" if pd.isna(value) else f"{value:.2f}".replace(".", ",")
            )
        )
    display["Referência"] = (
        pd.to_datetime(display["Referência"])
        .dt.strftime("%d/%m/%Y")
        .fillna("—")
    )
    with st.container(key="selic-audit"):
        st.table(display, hide_index=True, height=390, border="horizontal")
        st.html(
            """
            <style>
            @media (max-width: 640px) {
                .st-key-selic-audit [data-testid="stTable"] > div {
                    max-height: 32rem;
                }
                .st-key-selic-audit table,
                .st-key-selic-audit tbody { display: block; }
                .st-key-selic-audit thead {
                    position: absolute;
                    inline-size: 1px;
                    block-size: 1px;
                    clip-path: inset(50%);
                    overflow: hidden;
                }
                .st-key-selic-audit tr {
                    display: grid;
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                    gap: 0.35rem 0.75rem;
                    padding: 0.75rem 0;
                    border-block-end: 1px solid currentColor;
                }
                .st-key-selic-audit td {
                    display: grid;
                    padding: 0.15rem 0;
                    border: 0;
                    text-align: start;
                    overflow-wrap: anywhere;
                }
                .st-key-selic-audit td::before {
                    font-size: 0.8rem;
                    font-weight: 600;
                }
                .st-key-selic-audit td:nth-child(1)::before {
                    content: 'Reunião';
                }
                .st-key-selic-audit td:nth-child(2)::before {
                    content: 'Conferência';
                }
                .st-key-selic-audit td:nth-child(3)::before {
                    content: 'Meta oficial (%)';
                }
                .st-key-selic-audit td:nth-child(4)::before {
                    content: 'Taxa na ata (%)';
                }
                .st-key-selic-audit td:nth-child(5)::before {
                    content: 'Decisão oficial';
                }
                .st-key-selic-audit td:nth-child(6)::before {
                    content: 'Data';
                }
            }
            </style>
            """
        )


def _remember_section() -> None:
    """Write the current tab slug into the shareable dashboard URL."""
    label = st.session_state["painel"]
    st.query_params["aba"] = next(
        slug for slug, title in _SECTIONS.items() if title == label
    )


st.caption("Lastro.ai")
with st.container(
    horizontal=True,
    horizontal_alignment="distribute",
    vertical_alignment="center",
):
    st.title("Política monetária", width="content")
    with st.container(horizontal=True, width="content"):
        if st.button("Recarregar acervo", icon=":material/refresh:"):
            _load_data.clear()
            _load_focus.clear()
        st.button(
            "Consultar documentos",
            key="open_document_chat",
            icon=":material/forum:",
            on_click=open_chat,
            type="primary",
        )

st.caption("Acompanhe as decisões do Copom e as expectativas do Focus.")
render_chat(
    bootstrap.dashboard_question,
    ("groq", "ollama") if Cfg.GROQ_API_KEY else ("ollama",),
    Cfg.LLM_PROVIDER,
)

official = _official_meetings()
lexicon_source: bytes | None = None
try:
    versions = bootstrap.dashboard_versions()
    lexicon_source = versions[2]
    df, vocab_df, audit_df = _load_data(versions)
except (OSError, ValueError, KeyError) as error:
    logger.warning("Falha ao abrir o acervo do painel: {}", error)
    st.warning("O acervo de busca está indisponível.")
    df, vocab_df, audit_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

options: dict[int | str, Meeting] = {
    item.number or item.decision_date: item for item in official
}
if not df.empty:
    df = df.sort_values("meeting_number")
    for number, reference in zip(
        df["meeting_number"], df["reference_date"], strict=True
    ):
        meeting_number = int(number)
        options.setdefault(
            meeting_number, Meeting(str(reference), meeting_number)
        )
if not options:
    _meeting_overview(official, frozenset())
    st.info("Aguardando a primeira coleta do calendário e das publicações.")
    st.stop()

analyzed = (
    frozenset(int(number) for number in df["meeting_number"])
    if not df.empty
    else frozenset()
)
selected = _select_meeting(options)
_meeting_overview(official, analyzed)
meeting = options[selected]
focus_version: str | None = None
try:
    published_focus = bootstrap.dashboard_focus_version()
    focus_data = _load_focus(published_focus)
    focus_version = published_focus
except (OSError, ValueError, KeyError) as error:
    logger.warning("Falha ao abrir o histórico Focus: {}", error)
    focus_data = pd.DataFrame()

indexed = df if df.empty else df.loc[df["meeting_number"] == meeting.number]
row = None if indexed.empty else indexed.iloc[0]

initial_section = st.session_state.setdefault(
    "initial_section",
    _SECTIONS.get(
        st.query_params.get("aba", ""),
        "Focus" if row is None else "Leitura da ata",
    ),
)

tab_reading, tab_focus, tab_history, tab_language, tab_vocab, tab_audit = (
    st.tabs(
        list(_SECTIONS.values()),
        default=initial_section,
        key="painel",
        on_change=_remember_section,
    )
)

with tab_focus:
    if focus_version is None:
        st.error(
            "O histórico Focus está indisponível. Tente recarregar a página."
        )
    focus_row = _focus_decision(meeting) if row is None else row
    focus_as_of = _render_focus_tab(focus_data, focus_row, meeting, official)

with tab_reading:
    if meeting in official:
        render_meeting(
            meeting,
            bootstrap.preceding_meeting(meeting, official),
            bootstrap.dashboard_release,
            compare_projections,
        )
    if row is None:
        st.info("A ata desta reunião ainda não está no acervo analisado.")
    else:
        number = int(row["meeting_number"])
        preceding = df.loc[df["meeting_number"] == number - 1]
        prior = None if preceding.empty else preceding.iloc[0]
        render_reading(
            row,
            prior,
            versions[0],
            bootstrap.dashboard_summary,
            (focus_version, focus_as_of.isoformat() if focus_as_of else None),
            partial(
                bootstrap.dashboard_macro_analysis,
                focus=focus_data,
                minutes_ref=meeting.minutes,
                as_of=focus_as_of,
            ),
            partial(open_chat, number, versions[0]),
        )

with tab_history:
    _render_history(df, meeting.number if row is not None else None)

with tab_language:
    _statement_language(
        meeting, bootstrap.preceding_meeting(meeting, official), lexicon_source
    )
    render_tone_help("language")
    if row is None:
        st.info(
            "O escore da ata fica disponível quando ela entra no acervo. "
            "Em Histórico, você pode consultar o tom das atas já analisadas."
        )
    else:
        _minutes_language(row)

with tab_vocab:
    _render_vocabulary(df, vocab_df, lexicon_source)

with tab_audit:
    _render_audit(audit_df)
