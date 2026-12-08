#!/usr/bin/env python

"""Dashboard Streamlit para análise das atas do Copom."""

from __future__ import annotations

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from lastro_ai import bootstrap

COLORS = {
    "text": "#111827",
    "muted": "#6b7280",
    "border": "#d7d2c9",
    "surface": "#fffdfa",
    "surface_soft": "#f6f3ee",
    "hawkish": "#dc2626",
    "dovish": "#2563eb",
    "neutral": "#e8e3da",
    "prediction": "#111827",
    "positive": "#0f8a42",
}


st.set_page_config(
    page_title="Lastro.AI | Atas do Copom",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
)


@st.cache_data(show_spinner="Analisando atas do Copom...", max_entries=8)
def _load_data(versions: tuple[str, str]) -> tuple[pd.DataFrame, ...]:
    """Load exactly the published versions identified by the cache key.

    Args:
        versions: Corpus and official rates version paths.

    Returns:
        Meeting, vocabulary and rate-conference tables.
    """
    return tuple(
        pd.DataFrame(table) for table in bootstrap.dashboard_data(versions)
    )


def _format_percent(value: float | int | None) -> str:
    """Display a numeric rate or a missing-value marker.

    Args:
        value: Rate in percent.

    Returns:
        Localized value for the dashboard.
    """
    if value is None or pd.isna(value):
        return "-"
    return f"{value:.2f}%".replace(".", ",")


def _latest(df: pd.DataFrame) -> pd.Series | None:
    """Find the latest indexed Copom meeting.

    Args:
        df: Meeting analysis rows.

    Returns:
        The row with the highest meeting number, if any.
    """
    if df.empty:
        return None
    return df.sort_values("meeting_number").iloc[-1]


def _render_global_styles() -> None:
    """Apply dashboard-wide typography and card styles."""
    st.markdown(
        f"""
        <style>
          :root {{
            --lastro-text: {COLORS["text"]};
            --lastro-muted: {COLORS["muted"]};
            --lastro-border: {COLORS["border"]};
            --lastro-surface: {COLORS["surface"]};
            --lastro-surface-soft: {COLORS["surface_soft"]};
            --lastro-hawkish: {COLORS["hawkish"]};
            --lastro-dovish: {COLORS["dovish"]};
            --lastro-neutral: {COLORS["neutral"]};
            --lastro-prediction: {COLORS["prediction"]};
          }}
          .stApp {{
            color: var(--lastro-text);
          }}
          section[data-testid="stSidebar"] {{
            background: #eef1f5;
            border-right: 1px solid #e5e7eb;
          }}
          .block-container {{
            max-width: 1180px;
            padding-top: 6.5rem;
            padding-bottom: 4rem;
          }}
          h1 {{
            letter-spacing: 0;
            line-height: 1.05;
          }}
          h2, h3 {{
            letter-spacing: 0;
          }}
          div[data-testid="stTabs"] button p {{
            font-size: 0.92rem;
          }}
          div[data-testid="stTabs"] button[aria-selected="true"] p {{
            color: var(--lastro-hawkish);
            font-weight: 700;
          }}
          div[data-testid="stDataFrame"] {{
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            overflow: hidden;
          }}
          .lastro-metric-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 16px;
            margin: 24px 0 28px;
          }}
          .lastro-card {{
            border: 1px solid #e5e1d8;
            border-radius: 8px;
            background: var(--lastro-surface);
            padding: 16px 18px;
            box-shadow: 0 8px 22px rgba(17, 24, 39, 0.05);
          }}
          .lastro-card-label {{
            color: var(--lastro-muted);
            font-size: 0.82rem;
            font-weight: 700;
            margin-bottom: 8px;
          }}
          .lastro-card-value {{
            color: var(--lastro-text);
            font-size: 2rem;
            line-height: 1.05;
            font-weight: 500;
          }}
          .lastro-card-delta {{
            display: inline-flex;
            margin-top: 10px;
            padding: 3px 8px;
            border-radius: 999px;
            background: #dcfce7;
            color: {COLORS["positive"]};
            font-size: 0.8rem;
            font-weight: 700;
          }}
          .lastro-panel {{
            border: 1px solid #e5e1d8;
            border-radius: 8px;
            background: var(--lastro-surface);
            padding: 20px 22px;
            box-shadow: 0 8px 22px rgba(17, 24, 39, 0.05);
            margin-bottom: 18px;
          }}
          .lastro-panel-title {{
            margin: 0 0 6px;
            font-size: 1rem;
            font-weight: 800;
          }}
          .lastro-panel-caption {{
            margin: 0;
            color: var(--lastro-muted);
            font-size: 0.9rem;
          }}
          @media (max-width: 760px) {{
            .block-container {{
              padding-top: 4.5rem;
            }}
            .lastro-metric-grid {{
              grid-template-columns: 1fr;
            }}
            .lastro-card-value {{
              font-size: 1.8rem;
            }}
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _metric_cards_html(metrics: list[dict[str, str]]) -> str:
    """Render escaped summary cards.

    Args:
        metrics: Labels, values and optional details for the cards.

    Returns:
        HTML markup for the dashboard summary.
    """
    cards = []
    for metric in metrics:
        delta = metric.get("delta")
        delta_html = (
            f'<div class="lastro-card-delta">{escape(delta)}</div>'
            if delta
            else ""
        )
        cards.append(
            '<div class="lastro-card">'
            f'<div class="lastro-card-label">{escape(metric["label"])}</div>'
            f'<div class="lastro-card-value">{escape(metric["value"])}</div>'
            f"{delta_html}"
            "</div>"
        )
    return f'<div class="lastro-metric-grid">{"".join(cards)}</div>'


def _keyword_cloud_html(vocab_df: pd.DataFrame, limit: int = 40) -> str:
    """Build a word cloud from monitored term frequencies.

    Args:
        vocab_df: Vocabulary counts by class.
        limit: Maximum number of rendered terms.

    Returns:
        HTML markup for the word cloud.
    """
    colors = {
        "hawkish": {"background": COLORS["hawkish"], "color": "#ffffff"},
        "dovish": {"background": COLORS["dovish"], "color": "#ffffff"},
        "neutro": {"background": COLORS["neutral"], "color": COLORS["text"]},
    }
    chips = []
    for item in vocab_df.head(limit).to_dict(orient="records"):
        classe = str(item["classe"])
        style = colors.get(classe, colors["neutro"])
        chips.append(
            '<span class="keyword-chip" '
            f'title="{escape(classe)}" '
            f'style="background:{style["background"]};color:{style["color"]};">'
            f"{escape(str(item['termo']))} ({int(item['ocorrencias'])})"
            "</span>"
        )

    return f"""
    <style>
      .keyword-cloud {{
        border: 1px solid #d7d2c9;
        border-radius: 8px;
        padding: 22px 24px;
        background: var(--lastro-surface);
        box-shadow: 0 8px 22px rgba(17, 24, 39, 0.05);
      }}
      .keyword-cloud h3 {{
        margin: 0 0 14px 0;
        font-size: 17px;
        font-weight: 700;
        color: var(--lastro-text);
      }}
      .keyword-chip-wrap {{
        display: flex;
        flex-wrap: wrap;
        gap: 9px 10px;
        align-items: center;
      }}
      .keyword-chip {{
        display: inline-flex;
        align-items: center;
        min-height: 28px;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 700;
        line-height: 1;
        white-space: nowrap;
      }}
      .keyword-legend {{
        display: flex;
        gap: 14px;
        margin-top: 16px;
        color: var(--lastro-muted);
        font-size: 12px;
      }}
      .keyword-legend span::before {{
        content: "";
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 999px;
        margin-right: 5px;
      }}
      .keyword-legend .hawkish::before {{ background: var(--lastro-hawkish); }}
      .keyword-legend .dovish::before {{ background: var(--lastro-dovish); }}
      .keyword-legend .neutro::before {{
        background: var(--lastro-neutral);
        border: 1px solid var(--lastro-border);
      }}
    </style>
    <div class="keyword-cloud">
      <h3>Palavras-Chave Identificadas</h3>
      <div class="keyword-chip-wrap">
        {"".join(chips)}
      </div>
      <div class="keyword-legend">
        <span class="hawkish">Hawkish</span>
        <span class="dovish">Dovish</span>
        <span class="neutro">Neutro</span>
      </div>
    </div>
    """


with st.sidebar:
    st.title("Lastro.AI")
    st.caption("Análise estruturada das atas do Copom")
    force_refresh = st.button("Recalcular análises")

if force_refresh:
    _load_data.clear()
try:
    df, vocab_df, audit_df = _load_data(bootstrap.dashboard_versions())
except (OSError, ValueError, KeyError) as error:
    st.error(f"Falha ao abrir a geração publicada: {error}")
    st.stop()
_render_global_styles()

st.title("Atas do Copom")
st.caption("Linguagem das atas, vocabulário e decisões do histórico oficial.")

if df.empty:
    st.warning(
        "Nenhuma ata publicada no acervo local. Execute "
        "`uv run lastro process_copom_minutes 2020`."
    )
    st.stop()

df = df.sort_values("meeting_number")
df["reference_date_dt"] = pd.to_datetime(df["reference_date"], errors="coerce")
latest = _latest(df)
if latest is None:
    st.stop()

st.markdown(
    _metric_cards_html(
        [
            {"label": "Atas analisadas", "value": f"{len(df)}"},
            {
                "label": "SELIC mais recente",
                "value": _format_percent(latest["selic"]),
            },
            {
                "label": "Sentimento recente",
                "value": str(latest["sentiment_label"]).title(),
                "delta": f"{latest['sentiment_score']:+.3f}",
            },
            {"label": "Decisão oficial", "value": latest["decision"]},
        ]
    ),
    unsafe_allow_html=True,
)

tab_overview, tab_meetings, tab_language, tab_vocab, tab_audit = st.tabs(
    [
        "Visão geral",
        "Reuniões",
        "Linguagem",
        "Vocabulário",
        "Conferência Selic",
    ]
)

with tab_overview:
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Evolução da SELIC")
        if df["selic"].isna().all():
            st.info("Atualize o histórico oficial com lastro refresh_selic.")
        selic_chart = df[["reference_date_dt", "selic"]].dropna()
        latest_selic = selic_chart.tail(1)
        selic_line = (
            alt.Chart(selic_chart)
            .mark_line(color=COLORS["dovish"], strokeWidth=2.5)
            .encode(
                x=alt.X("reference_date_dt:T", title="Data"),
                y=alt.Y("selic:Q", title="SELIC (%)"),
                tooltip=[
                    alt.Tooltip(
                        "reference_date_dt:T", title="Data", format="%d/%m/%Y"
                    ),
                    alt.Tooltip("selic:Q", title="SELIC (%)", format=".2f"),
                ],
            )
        )
        selic_point = (
            alt.Chart(latest_selic)
            .mark_point(color=COLORS["prediction"], filled=True, size=80)
            .encode(x="reference_date_dt:T", y="selic:Q")
        )
        st.altair_chart(
            (selic_line + selic_point).properties(height=300), width="stretch"
        )

    with right:
        st.subheader("Sentimento das atas")
        sentiment_chart = df[["reference_date_dt", "sentiment_score"]].dropna()
        latest_sentiment = sentiment_chart.tail(1)
        sentiment_line = (
            alt.Chart(sentiment_chart)
            .mark_line(color=COLORS["hawkish"], strokeWidth=2.5)
            .encode(
                x=alt.X("reference_date_dt:T", title="Data"),
                y=alt.Y(
                    "sentiment_score:Q",
                    title="Sentimento",
                    scale=alt.Scale(domain=[-1, 1]),
                ),
                tooltip=[
                    alt.Tooltip(
                        "reference_date_dt:T", title="Data", format="%d/%m/%Y"
                    ),
                    alt.Tooltip(
                        "sentiment_score:Q", title="Sentimento", format=".3f"
                    ),
                ],
            )
        )
        sentiment_rule = (
            alt.Chart(pd.DataFrame({"y": [0]}))
            .mark_rule(color="#9ca3af")
            .encode(y="y:Q")
        )
        sentiment_point = (
            alt.Chart(latest_sentiment)
            .mark_point(color=COLORS["prediction"], filled=True, size=80)
            .encode(x="reference_date_dt:T", y="sentiment_score:Q")
        )
        st.altair_chart(
            (sentiment_rule + sentiment_line + sentiment_point).properties(
                height=300
            ),
            width="stretch",
        )

    st.subheader("Última reunião")
    info_cols = st.columns([1, 1, 2])
    info_cols[0].write(f"**Reunião:** {int(latest['meeting_number'])}")
    info_cols[0].write(f"**Data:** {latest['reference_date']}")
    info_cols[1].write(f"**Decisão:** {latest['decision']}")
    info_cols[1].write(f"**Páginas:** {int(latest['pages'])}")
    info_cols[2].write("**Forward guidance**")
    info_cols[2].write(latest["forward_guidance"])

with tab_meetings:
    selected = st.selectbox(
        "Selecione uma reunião",
        df["meeting_number"].sort_values(ascending=False).tolist(),
        format_func=lambda item: f"{int(item)}ª reunião",
    )
    row = df[df["meeting_number"] == selected].iloc[0]

    detail_cols = st.columns(4)
    detail_cols[0].metric("Data", row["reference_date"])
    detail_cols[1].metric("SELIC", _format_percent(row["selic"]))
    detail_cols[2].metric(
        "Sentimento",
        str(row["sentiment_label"]).title(),
        f"{row['sentiment_score']:+.3f}",
    )
    detail_cols[3].metric("Decisão", row["decision"])

    st.subheader("Sinalização")
    st.write(row["forward_guidance"])
    st.subheader("Balanço de riscos")
    st.write(row["risk_balance"])
    st.link_button("Abrir ata oficial", row["source"])

    meeting_vocab = pd.DataFrame(
        [
            {"termo": term, "ocorrencias": count}
            for term, count in (row["vocabulary"] or {}).items()
        ]
    )
    if not meeting_vocab.empty:
        st.subheader("Termos monitorados nesta ata")
        st.dataframe(meeting_vocab, width="stretch", hide_index=True)

with tab_language:
    st.subheader("Linguagem da ata mais recente")
    left, center, right = st.columns(3)
    left.metric("Escore lexical", f"{latest['sentiment_score']:+.3f}")
    center.metric("Peso hawkish", int(latest["hawkish_hits"]))
    right.metric("Peso dovish", int(latest["dovish_hits"]))
    st.caption(
        "O escore vai de −1 a +1 e resume os termos monitorados no texto. "
        "Cautela com a inflação recebe peso hawkish. Expressões de "
        "desaceleração e flexibilização recebem peso dovish."
    )

with tab_vocab:
    st.subheader("Vocabulário monitorado")
    class_filter = st.multiselect(
        "Classe",
        ["hawkish", "dovish", "neutro"],
        default=["hawkish", "dovish", "neutro"],
    )
    filtered_vocab = (
        vocab_df[vocab_df["classe"].isin(class_filter)]
        if not vocab_df.empty
        else vocab_df
    )
    if not filtered_vocab.empty:
        st.markdown(
            _keyword_cloud_html(filtered_vocab), unsafe_allow_html=True
        )
        st.write("")
    st.dataframe(filtered_vocab, width="stretch", hide_index=True)

with tab_audit:
    st.subheader("Meta Selic na ata e no histórico oficial")
    st.caption(
        "A decisão exibida usa o histórico oficial. A extração da ata "
        "aparece como conferência documental."
    )
    st.dataframe(audit_df, width="stretch", hide_index=True)
    st.link_button(
        "Abrir histórico oficial",
        "https://www.bcb.gov.br/controleinflacao/historicotaxasjuros",
    )
