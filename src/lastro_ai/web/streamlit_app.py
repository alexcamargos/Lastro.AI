"""Streamlit dashboard for the published Copom minutes."""

from functools import partial
from urllib.parse import urlsplit

import altair as alt
import pandas as pd
import streamlit as st
from loguru import logger

from lastro_ai import bootstrap
from lastro_ai import config as Cfg
from lastro_ai.web.copom_reading import (
    render_focus,
    render_reading,
    render_tone_help,
)

_SELIC_SOURCE = "https://www.bcb.gov.br/controleinflacao/historicotaxasjuros"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_CHART_METADATA = {"embedOptions": {"actions": False}}

st.set_page_config(page_title="Atas do Copom | Lastro.ai", layout="wide")
st.html(
    "<script>document.documentElement.lang = 'pt-BR';</script>",
    unsafe_allow_javascript=True,
)


@st.cache_data(show_spinner="Lendo o acervo do Copom…", max_entries=8)
def _load_data(versions: tuple[str, str, bytes]) -> tuple[pd.DataFrame, ...]:
    """Load the published versions identified by the cache key.

    Args:
        versions: Corpus and official rate paths and lexicon bytes.

    Returns:
        Meeting, vocabulary and rate comparison tables.
    """
    return tuple(
        pd.DataFrame(table) for table in bootstrap.dashboard_data(versions)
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
    return data.sort_values("observation")


def _chat_address(url: str, request_host: str) -> str | None:
    """Resolve a chat link usable from the dashboard's current host.

    Args:
        url: Configured chat URL.
        request_host: Dashboard Host header including its optional port.

    Returns:
        A navigable chat URL for this visitor, if configured.
    """
    try:
        chat = urlsplit(url)
        host = urlsplit(f"//{request_host}").hostname
    except ValueError as error:
        logger.warning("Endereço do painel ou chat inválido: {}", error)
        return None
    if chat.scheme not in {"http", "https"} or chat.hostname is None:
        return None
    if chat.hostname in _LOCAL_HOSTS and host not in _LOCAL_HOSTS:
        return None
    return url


def _history_chart(
    meetings: pd.DataFrame, meeting: int, field: str, label: str
) -> alt.LayerChart:
    """Plot the published series and mark the active meeting.

    Args:
        meetings: Published meetings ordered by date.
        meeting: Selected meeting number.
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
    selected = series.transform_filter(alt.datum.meeting_number == meeting)
    return (
        series.mark_line(strokeWidth=2.5, point=len(points) == 1)
        + selected.mark_point(filled=True, size=125)
    ).properties(
        height=275,
        description=f"Histórico de {label}. Ponto da reunião selecionada.",
        usermeta=_CHART_METADATA,
    )


def _render_history(meetings: pd.DataFrame, row: pd.Series) -> None:
    """Show the longitudinal series and the coverage of the local corpus.

    Args:
        meetings: All available Copom minutes and matched official targets.
        row: Analysis of the selected meeting.
    """
    st.header("Histórico das reuniões")
    first, last = meetings["meeting_number"].iloc[[0, -1]]
    st.caption(
        f"{len(meetings)} atas no acervo, da {first}ª à {last}ª reunião. "
        f"O ponto destaca a {row['meeting_number']}ª reunião quando há dado."
    )
    meeting = int(row["meeting_number"])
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
        st.subheader("Tom lexical das atas")
        st.altair_chart(
            _history_chart(
                meetings, meeting, "sentiment_score", "Escore lexical"
            )
        )


def _render_language(row: pd.Series) -> None:
    """Explain the lexical score for the active meeting.

    Args:
        row: Analysis of the selected meeting.
    """
    st.header(f"Linguagem da {row['meeting_number']}ª reunião")
    score, hawkish, dovish = st.columns(3)
    score.metric(
        "Escore lexical",
        f"{row['sentiment_score']:+.3f}".replace(".", ","),
        border=True,
    )
    hawkish.metric("Peso hawkish", int(row["hawkish_hits"]), border=True)
    dovish.metric("Peso dovish", int(row["dovish_hits"]), border=True)
    render_tone_help("language")


def _render_vocabulary(vocabulary: pd.DataFrame) -> None:
    """Show monitored words with a readable ranking and class filter.

    Args:
        vocabulary: Term frequencies and classes across the corpus.
    """
    st.header("Vocabulário monitorado")
    st.caption("Ocorrências dos termos monitorados no conjunto das atas.")
    render_tone_help("vocabulary")
    if vocabulary.empty:
        st.info("O acervo ainda não tem termos monitorados.")
        return

    classes = ["hawkish", "dovish", "neutro"]
    st.caption("Filtrar classes")
    with st.container(horizontal=True):
        selected = [
            name for name in classes if st.checkbox(name.title(), value=True)
        ]
    filtered = vocabulary[vocabulary["classe"].isin(selected)]
    if filtered.empty:
        st.info("Selecione uma classe com termos no acervo.")
        return

    chart = (
        alt.Chart(filtered.nlargest(12, "ocorrencias"))
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("ocorrencias:Q", title="Ocorrências"),
            y=alt.Y("termo:N", title=None, sort="-x"),
            color=alt.Color("classe:N", title="Classe", sort=classes),
            tooltip=[
                alt.Tooltip("termo:N", title="Termo"),
                alt.Tooltip("classe:N", title="Classe"),
                alt.Tooltip("ocorrencias:Q", title="Ocorrências", format="d"),
            ],
        )
        .properties(
            height=alt.Step(26),
            description="Ranking dos termos monitorados mais frequentes.",
            usermeta=_CHART_METADATA,
        )
    )
    st.altair_chart(chart)
    st.table(
        filtered.rename(
            columns={
                "termo": "Termo",
                "classe": "Classe",
                "ocorrencias": "Ocorrências",
                "atas": "Atas",
            }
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
    st.table(display, hide_index=True, height=390, border="horizontal")


st.caption("Lastro.ai · Política monetária")
with st.container(
    horizontal=True,
    horizontal_alignment="distribute",
    vertical_alignment="center",
):
    st.title("Atas do Copom", width="content")
    if st.button("Recarregar acervo", icon=":material/refresh:"):
        _load_data.clear()
        _load_focus.clear()

st.caption("Leia a ata e veja o que o mercado esperava antes da decisão.")

try:
    versions = bootstrap.dashboard_versions()
    df, vocab_df, audit_df = _load_data(versions)
except (OSError, ValueError, KeyError) as error:
    logger.warning("Falha ao abrir o acervo do painel: {}", error)
    st.error("O acervo está indisponível. Tente recarregar a página.")
    st.stop()

if df.empty:
    st.info(
        "Nenhuma ata está disponível. Para preparar o acervo local, execute "
        "`uv run lastro process_copom_minutes 2020`."
    )
    st.stop()

df = df.sort_values("meeting_number")
dates = {
    int(number): pd.Timestamp(reference).strftime("%d/%m/%Y")
    for number, reference in zip(
        df["meeting_number"], df["reference_date"], strict=True
    )
}
meeting_numbers = sorted(dates, reverse=True)
selected = (
    st.selectbox(
        "Reunião do Copom",
        meeting_numbers,
        format_func=lambda number: f"{number}ª reunião · {dates[number]}",
        width=380,
        key="reuniao",
        bind="query-params",
    )
    or meeting_numbers[0]
)
row = df[df["meeting_number"] == selected].iloc[0]
preceding = df[df["meeting_number"] == selected - 1]
prior = None if preceding.empty else preceding.iloc[0]

focus_version: str | None = None
try:
    published_focus = bootstrap.dashboard_focus_version()
    focus_data = _load_focus(published_focus)
    focus_comparison = bootstrap.compare_focus(
        focus_data, pd.Timestamp(row["reference_date"])
    )
    focus_version = published_focus
except (OSError, ValueError, KeyError) as error:
    logger.warning("Falha ao abrir o histórico Focus: {}", error)
    focus_data = pd.DataFrame()

tab_reading, tab_focus, tab_history, tab_language, tab_vocab, tab_audit = (
    st.tabs(
        [
            "Leitura da ata",
            "Focus",
            "Histórico",
            "Linguagem",
            "Vocabulário",
            "Conferência Selic",
        ]
    )
)

with tab_reading:
    chat_url = _chat_address(Cfg.CHAT_URL, st.context.headers.get("Host", ""))
    render_reading(
        row,
        prior,
        chat_url,
        versions[0],
        bootstrap.dashboard_summary,
        focus_version,
        partial(bootstrap.dashboard_macro_analysis, focus=focus_data),
    )

with tab_focus:
    if focus_version is None:
        st.error(
            "O histórico Focus está indisponível. Tente recarregar a página."
        )
    else:
        render_focus(focus_data, row["reference_date"], focus_comparison)

with tab_history:
    _render_history(df, row)

with tab_language:
    _render_language(row)

with tab_vocab:
    _render_vocabulary(vocab_df)

with tab_audit:
    _render_audit(audit_df)
