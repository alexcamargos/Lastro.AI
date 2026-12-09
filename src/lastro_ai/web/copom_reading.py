"""Render the meeting briefing, questions and pre-decision market context."""

from collections.abc import Callable
from functools import partial

import altair as alt
import pandas as pd
import streamlit as st
from groq import APIError
from httpx import HTTPError
from loguru import logger
from ollama import ResponseError

from lastro_ai import config as Cfg

_FOCUS_LABELS = {
    "IPCA": "IPCA",
    "Selic": "Selic",
    "PIB Total": "PIB",
    "Câmbio": "Câmbio",
    "IGP-M": "IGP-M",
}


@st.dialog("Hawkish e dovish nas atas do Copom")
def _tone_dialog() -> None:
    """Explain monetary policy tone and link to introductory reading."""
    st.markdown(
        "**Hawkish** descreve um tom mais inclinado ao aperto monetário. "
        "O texto dá mais peso ao risco de inflação persistente e pode "
        "sinalizar juros mais altos ou restritivos por mais tempo.\n\n"
        "**Dovish** descreve um tom mais inclinado à flexibilização. "
        "O texto aponta espaço para reduzir a restrição, por exemplo "
        "quando a inflação perde força ou a atividade e o emprego "
        "enfraquecem.\n\n"
        "Uma decisão de manter a Selic pode vir acompanhada de qualquer um "
        "dos dois tons. O que muda são os riscos destacados e as condições "
        "que poderiam levar o Copom a alterar a taxa."
    )

    st.subheader("Como o Lastro lê o tom das atas")
    st.markdown(
        "Na análise de sentimento do painel, o foco é a linguagem sobre "
        "política monetária. Expressões como **inflação acima da meta** "
        "e **ciclo de aperto** puxam o escore para o lado hawkish. "
        "**Queda da inflação** e **ciclo de flexibilização** puxam para "
        "o lado dovish. Palavras genéricas como **inflação** aparecem "
        "no vocabulário com peso zero.\n\n"
        "O escore vai de **−1** (predomínio dovish) a **+1** (predomínio "
        "hawkish). Valores próximos de **0** indicam pouca diferença entre "
        "os pesos. Sem expressões direcionais, o escore também é zero.\n\n"
        "Leia o contexto antes de interpretar o número. Uma ata pode "
        "mencionar alta da inflação ao descrever um cenário hipotético. "
        "Use o escore como ponto de partida para ler a ata e "
        "confira a decisão da Selic no painel."
    )

    with st.expander("Bibliografia para continuar"):
        st.markdown(
            "- Banco Central do Brasil. Introdução à Selic e ao regime "
            "de metas. [Política monetária]"
            "(https://www.bcb.gov.br/controleinflacao)\n"
            "- Kahn e Oksol (2018). Uma introdução aos termos com exemplos "
            "do Fed. [Understanding Hawks and Doves]"
            "(https://www.kansascityfed.org/research/economic-bulletin/"
            "understanding-hawks-and-doves-2018/)\n"
            "- Apel e Blix Grimaldi (2012). Uma aplicação de dicionários "
            "para medir o tom de atas. [The Information Content of Central "
            "Bank Minutes](https://archive.riksbank.se/Documents/Rapporter/"
            "Working_papers/2012/rap_wp261_120426.pdf)\n"
            "- Fasolo, Graminho e Bastos (2021). Análise computacional de "
            "atas e comunicados do Copom. [Seeing the Forest for the Trees]"
            "(https://www.bcb.gov.br/pec/wps/ingl/wps555.pdf#page=5)"
        )


def render_tone_help(location: str) -> None:
    """Offer the same glossary in each tab that uses the policy labels.

    Args:
        location: Tab identifier used to distinguish the help buttons.
    """
    if st.button(
        "Entenda hawkish e dovish",
        key=f"copom_tone_help_{location}",
        icon=":material/help_outline:",
        type="tertiary",
    ):
        _tone_dialog()


def _excerpts(source: str, excerpts: list[tuple[str, int]]) -> None:
    """Show documentary excerpts with a link to each physical PDF page.

    Args:
        source: Official PDF URL.
        excerpts: Text and page number pairs.
    """
    for excerpt, page in excerpts:
        st.markdown(excerpt)
        st.markdown(f"[Página {page} da ata]({source}#page={page})")


def _compare(row: pd.Series, prior: pd.Series) -> None:
    """Compare the decision, lexical score and documentary signals.

    Args:
        row: Analysis of the selected meeting.
        prior: Analysis of the immediately preceding meeting.
    """
    with st.expander("Comparar com a reunião anterior"):
        for column, item in zip(st.columns(2), (prior, row), strict=True):
            with column:
                st.markdown(f"### {item['meeting_number']}ª reunião")
                st.write(item["decision"])
                st.metric(
                    "Escore lexical",
                    f"{item['sentiment_score']:+.3f}".replace(".", ","),
                )
                st.link_button(
                    f"Abrir ata da {item['meeting_number']}ª reunião",
                    item["source"],
                )
                signals = {
                    brief["topic"]: brief["excerpts"]
                    for brief in item["briefs"]
                }
                for topic in (
                    "Riscos para a inflação",
                    "Orientação para os próximos passos",
                ):
                    st.markdown(f"**{topic}**")
                    if topic in signals:
                        _excerpts(item["source"], signals[topic])
                    else:
                        st.caption("Trecho não identificado na ata.")


def _generated_report(
    state_key: str,
    source_key: tuple[str | int | None, ...],
    label: str,
    pending: str,
    enabled: bool,
    generate: Callable[[], str],
) -> None:
    """Run a report and retain it with the evidence versions.

    Args:
        state_key: Session entry and widget key suffix.
        source_key: Published versions and meeting for this report.
        label: Visible action label.
        pending: Message displayed while the provider works.
        enabled: Whether the published minutes can be read.
        generate: Provider call to execute only on request.
    """
    if st.button(label, key=f"generate_{state_key}", disabled=not enabled):
        try:
            with st.spinner(pending):
                report = generate()
        except (APIError, HTTPError, ResponseError, ConnectionError) as error:
            logger.warning("Falha em {}: {}", state_key, type(error).__name__)
            st.warning("Não foi possível consultar o provedor de IA.")
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            logger.warning("Falha em {}: {}", state_key, type(error).__name__)
            st.warning("Verifique o acervo local e a configuração da IA.")
        else:
            st.session_state[state_key] = (source_key, report)
    stored = st.session_state.get(state_key)
    if stored is not None and stored[0] == source_key:
        st.markdown(stored[1])


def render_reading(
    row: pd.Series,
    prior: pd.Series | None,
    chat_url: str | None,
    corpus_version: str,
    summarize: Callable[[str, int], str],
    focus_version: str | None,
    analyze: Callable[[str, int], str],
) -> None:
    """Show the selected minutes and turn detected topics into questions.

    Args:
        row: Selected meeting and its excerpts.
        prior: Immediately preceding meeting, if present in the corpus.
        chat_url: Address of the chat when reachable by the visitor.
        corpus_version: Published corpus generation shown by the dashboard.
        summarize: On-demand summary of a meeting in that generation.
        focus_version: Published Focus version, if readable.
        analyze: On-demand analysis with the selected Focus data.
    """
    meeting = int(row["meeting_number"])
    official = row["selic"]
    rate = f"{official:.2f}%".replace(".", ",") if pd.notna(official) else "—"
    rate_col, tone_col = st.columns(2)
    with rate_col.container(border=True, gap=None):
        st.metric("Meta Selic oficial", rate)
        st.write(row["decision"])
    with tone_col.container(border=True, gap=None):
        st.metric(
            "Tom lexical da ata",
            f"{row['sentiment_score']:+.3f}".replace(".", ","),
        )
        st.write(row["sentiment_label"].title())
        render_tone_help("reading")

    with st.container(border=True):
        st.header("Análise macroeconômica integrada")
        st.caption(
            "Relacione a decisão da Selic ao cenário e aos riscos da ata. "
            "Quando houver cobertura, a análise usa também as expectativas "
            "do Focus anteriores à decisão."
        )
        _generated_report(
            "copom_macro",
            (corpus_version, meeting, focus_version),
            "Gerar análise integrada",
            "Relacionando a ata e as expectativas disponíveis…",
            row["reading_ready"],
            partial(analyze, corpus_version, meeting),
        )

    briefing, followup = st.columns([1.65, 1], gap="large")
    with briefing:
        st.header("O que o Copom discutiu")
        st.link_button(
            "Abrir ata oficial", row["source"], icon=":material/open_in_new:"
        )
        if not row["reading_ready"]:
            st.info(
                "Consulte o PDF oficial para ler esta ata. "
                "A extração em duas colunas precisa ser atualizada."
            )
        elif not row["briefs"]:
            st.caption("Nenhum trecho temático foi identificado nesta ata.")
        for index, brief in enumerate(row["briefs"]):
            with st.expander(brief["topic"], expanded=index == 0):
                _excerpts(row["source"], brief["excerpts"])

    with followup:
        st.header("Explore no chat")
        topics = [brief["topic"] for brief in row["briefs"]] or ["Destaques"]
        questions = dict(zip(topics, row["questions"], strict=True))
        if (
            prior is not None
            and row["reading_ready"]
            and prior["reading_ready"]
        ):
            questions["Comparação com a reunião anterior"] = (
                f"Compare a ata da {meeting}ª reunião do Copom com a ata da "
                f"{meeting - 1}ª reunião do Copom. O que mudou no balanço de "
                "riscos e na sinalização sobre a Selic? Cite as duas atas."
            )
        topic = st.selectbox("Tema da pergunta", list(questions))
        st.code(questions[topic], language=None, wrap_lines=True)
        st.caption("Copie a pergunta e cole no chat para consultar as fontes.")
        if chat_url:
            st.link_button(
                "Abrir chat", chat_url, icon=":material/arrow_outward:"
            )
        else:
            st.caption("O chat está indisponível neste endereço.")

        st.header("Síntese por IA")
        st.caption(
            "Gere uma leitura da ata com links para as páginas citadas."
        )
        _generated_report(
            "copom_summary",
            (corpus_version, meeting),
            "Gerar síntese",
            "Lendo as páginas da ata…",
            row["reading_ready"],
            partial(summarize, corpus_version, meeting),
        )

    if prior is not None:
        _compare(row, prior)
    else:
        st.caption(f"A ata da {meeting - 1}ª reunião está ausente no acervo.")
    if row["vocabulary"]:
        with st.expander("Termos monitorados nesta ata"):
            terms = [
                {"Termo": term, "Ocorrências": count}
                for term, count in sorted(
                    row["vocabulary"].items(),
                    key=lambda item: (-item[1], item[0]),
                )
            ]
            st.table(terms, hide_index=True, height=340, border="horizontal")


def render_focus(
    data: pd.DataFrame, reference_date: str, comparison: pd.DataFrame
) -> None:
    """Show market expectations as of the selected decision date.

    Args:
        data: Official daily annual Focus expectations.
        reference_date: ISO date of the selected Copom decision.
        comparison: Published pre-decision medians and four-week revisions.
    """
    st.header("Expectativas do mercado antes da decisão")
    st.caption(
        "Medianas anuais da pesquisa Focus. A tabela usa a última coleta "
        "disponível antes da decisão e mostra a revisão em quatro semanas."
    )
    st.link_button("Fonte · Banco Central do Brasil", Cfg.FOCUS_CATALOG_URL)
    if data.empty:
        st.info("Publique o histórico com `uv run lastro refresh_focus`.")
        return

    cutoff = pd.Timestamp(reference_date)
    if comparison.empty:
        st.info("O histórico Focus publicado não cobre esta reunião.")
        return
    years = sorted(comparison["target_year"].unique().tolist())
    selected_year = st.selectbox(
        "Ano projetado",
        years,
        index=years.index(cutoff.year) if cutoff.year in years else 0,
    )
    paired = comparison[comparison["target_year"] == selected_year]
    order = {name: index for index, name in enumerate(_FOCUS_LABELS)}
    paired = paired.sort_values(
        "indicator", key=lambda names: names.map(order)
    )
    table = []
    for item in paired.itertuples(index=False):
        is_exchange = item.indicator == "Câmbio"
        revision = item.revision
        table.append(
            {
                "Indicador": _FOCUS_LABELS[item.indicator],
                "Mediana": f"{item.median:.2f}".replace(".", ",")
                + ("" if is_exchange else "%"),
                "Revisão (4 sem.)": (
                    "—"
                    if pd.isna(revision)
                    else f"{revision:+.2f}".replace(".", ",")
                    + ("" if is_exchange else " p.p.")
                ),
                "Coleta": item.observation.strftime("%d/%m/%Y"),
            }
        )
    st.table(table, hide_index=True, border="horizontal")
    st.caption(
        "Câmbio em reais por dólar. — indica ausência de base comparável."
    )
    st.subheader("Evolução antes da decisão")
    st.caption("Até 90 dias de coletas para o indicador e o ano escolhidos.")
    indicator = st.selectbox(
        "Série para acompanhar",
        paired["indicator"].tolist(),
        format_func=_FOCUS_LABELS.__getitem__,
    )
    unit = "R$/US$" if indicator == "Câmbio" else "%"
    recent = data.loc[
        (data["indicator"] == indicator)
        & (data["target_year"] == selected_year)
        & data["observation"].between(
            cutoff - pd.Timedelta(days=90), cutoff, inclusive="left"
        ),
        ["observation", "median"],
    ]
    chart = (
        alt.Chart(recent)
        .mark_line(strokeWidth=2.5, point=len(recent) < 2)
        .encode(
            x=alt.X(
                "observation:T",
                title="Data da coleta",
                axis=alt.Axis(format="%d/%m", tickCount=5),
            ),
            y=alt.Y(
                "median:Q",
                title=f"Mediana ({unit})",
                scale=alt.Scale(zero=False),
            ),
            tooltip=[
                alt.Tooltip(
                    "observation:T", title="Coleta", format="%d/%m/%Y"
                ),
                alt.Tooltip("median:Q", title="Mediana", format=".2f"),
            ],
        )
        .properties(
            height=260,
            description="Histórico das medianas da pesquisa Focus.",
            usermeta={"embedOptions": {"actions": False}},
        )
    )
    st.altair_chart(chart)
