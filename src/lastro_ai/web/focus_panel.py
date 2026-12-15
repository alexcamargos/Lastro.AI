"""Display Focus expectations and revisions for the selected Copom meeting."""

from datetime import date
from typing import cast

import altair as alt
import pandas as pd
import streamlit as st

from lastro_ai import config as Cfg

_SERIES = {
    "IPCA": ("IPCA", "%"),
    "Selic": ("Selic no fim do ano", "% a.a."),
    "PIB Total": ("Crescimento do PIB", "%"),
    "Câmbio": ("Câmbio", "R$/US$"),
    "IGP-M": ("IGP-M", "%"),
    "Resultado primário": ("Resultado primário", "% do PIB"),
    "Resultado nominal": ("Resultado nominal", "% do PIB"),
    "Dívida líquida do setor público": (
        "Dívida líquida do setor público",
        "% do PIB",
    ),
}
_WINDOWS = {
    -14: "−2 semanas",
    -7: "−1 semana",
    -1: "Pré-decisão",
    7: "+1 semana",
    14: "+2 semanas",
}


def _number(value: float | None, unit: str, signed: bool = False) -> str:
    """Format a published level or revision with up to four decimals.

    Args:
        value: Median or revision, including a missing value.
        unit: Visible measurement unit.
        signed: Show the direction of nonzero revisions.

    Returns:
        Localized figure or a marker for missing data.
    """
    if pd.isna(value):
        return "—"
    spec = "+.4f" if signed and value != 0 else ".4f"
    whole, fraction = format(value, spec).split(".")
    number = f"{whole},{fraction.rstrip('0').ljust(2, '0')}"
    space = "" if unit == "%" else " "
    return f"{number}{space}{unit}"


def _meeting_expectations(
    row: pd.Series,
    before: pd.DataFrame,
    snapshots: pd.DataFrame,
    codes: tuple[str | None, str | None],
    as_of: date | None,
) -> None:
    """Compare the official decision and expectations for the next meeting.

    Args:
        row: Selected minutes with official rate and policy tone.
        before: Latest pre-decision readings available for the two targets.
        snapshots: Dated Focus medians around the selected decision.
        codes: Survey targets for the selected and following meetings.
        as_of: Last included publication day, if dates are available.
    """
    current, following = codes
    cutoff = pd.Timestamp(row["reference_date"])
    show_result = as_of is None or as_of >= cutoff.date()
    st.subheader(
        "O mercado antecipou a decisão?"
        if show_result
        else "Expectativas antes da decisão"
    )
    quotes = before.iloc[:0]
    if current is not None and not before.empty:
        quotes = before.loc[before["target_meeting"].eq(current)]
    expected = (
        float("nan") if quotes.empty else float(quotes.iloc[0]["median"])
    )
    official = row.get("selic", float("nan"))
    with st.container(horizontal=True):
        if show_result:
            st.metric(
                "Meta Selic decidida", _number(official, "% a.a."), border=True
            )
        st.metric(
            "Selic esperada para a reunião",
            _number(expected, "% a.a."),
            border=True,
        )
        if show_result and pd.notna(expected) and pd.notna(official):
            surprise = round(official - expected, 4)
            label = "Em linha com a mediana"
            if surprise > 0:
                label = "Acima da mediana"
            elif surprise < 0:
                label = "Abaixo da mediana"
            st.metric(
                label, _number(surprise, "p.p.", signed=True), border=True
            )

    if pd.isna(expected):
        st.caption("Sem mediana pré-decisão identificada para esta reunião.")
    elif show_result and pd.isna(official):
        st.caption("A meta oficial da reunião está ausente do acervo.")
    elif show_result and pd.notna(change := row.get("selic_change")):
        previous = round(official - change, 4)
        expected_change = round(expected - previous, 4)
        st.caption(
            f"Meta anterior {_number(previous, '% a.a.')} · "
            f"Ajuste esperado {_number(expected_change, 'p.p.', signed=True)}"
            f" · Ajuste decidido {_number(change, 'p.p.', signed=True)}"
        )

    has_stats = {"respondents", "stddev"}.issubset(before.columns)
    if has_stats and not before.empty:
        stats = []
        for code, label in (
            (current, "Reunião selecionada"),
            (following, "Reunião seguinte"),
        ):
            if code is None:
                continue
            records = before.loc[before["target_meeting"] == code]
            if records.empty:
                continue
            item = records.iloc[0]
            record = {
                "Selic por reunião": f"{label} ({code})",
                "Mediana": _number(item["median"], "% a.a."),
                "Desvio-padrão": _number(item["stddev"], "p.p."),
                "Respondentes": str(int(item["respondents"]))
                if pd.notna(item["respondents"])
                else "—",
                "Coleta": f"{item['observation']:%d/%m/%Y}",
            }
            if as_of is not None:
                record["Publicação"] = f"{item['published_on']:%d/%m/%Y}"
            stats.append(record)
        if stats:
            st.markdown("**Estatísticas da última leitura pré-decisão**")
            st.table(stats, hide_index=True)

    if snapshots.empty:
        return
    table = []
    for code, label in (
        (current, "Reunião selecionada"),
        (following, "Reunião seguinte"),
    ):
        if code is None:
            continue
        series = snapshots[snapshots["target_meeting"] == code]
        record = {"Selic por reunião": f"{label} ({code})"}
        for window, name in _WINDOWS.items():
            window_rows = series[series["window"] == window]
            cell = "—"
            if not window_rows.empty:
                quote = window_rows.iloc[0]
                day = (
                    quote["published_on"]
                    if as_of is not None
                    else quote["observation"]
                )
                cell = f"{_number(quote['median'], '% a.a.')} · {day:%d/%m}"
                if window > 0:
                    revision = _number(quote["revision"], "p.p.", signed=True)
                    cell += f" ({revision})"
            record[name] = cell
        table.append(record)
    if table:
        st.dataframe(table, hide_index=True)
        st.caption(
            "A coleta para a reunião selecionada termina na decisão. "
            "Na reunião seguinte, os valores entre parênteses mostram a "
            "revisão frente à leitura pré-decisão."
        )


def _history_chart(
    data: pd.DataFrame,
    snapshots: pd.DataFrame,
    cutoff: pd.Timestamp,
    publication: pd.Timestamp | None,
    unit: str,
) -> None:
    """Plot daily readings and mark the decision and minutes publication.

    Args:
        data: Historical medians for the selected indicator and target year.
        snapshots: Observations selected for the comparison windows.
        cutoff: Date of the Copom decision.
        publication: Official publication date of the minutes, if available.
        unit: Visible unit of the selected series.
    """
    start = cutoff - pd.Timedelta(days=90)
    end = cutoff + pd.Timedelta(days=14)
    date_field = "published_on" if "published_on" in data else "observation"
    history = data.loc[
        data[date_field].between(start, end) & data[date_field].ne(cutoff)
    ].copy()
    history = history.sort_values("observation").drop_duplicates(
        date_field, keep="last"
    )
    history["dia"] = history[date_field]
    history["período"] = (
        history["dia"].lt(cutoff).map({True: "Antes", False: "Depois"})
    )
    history["valor"] = history["median"].map(
        lambda value: _number(value, unit)
    )
    history["recorte"] = history["dia"].isin(snapshots[date_field])
    x = alt.X(
        "dia:T",
        title="Data de publicação"
        if date_field == "published_on"
        else "Data da coleta",
        axis=alt.Axis(format="%d/%m", tickCount=7),
    )
    series = alt.Chart(history).encode(
        x=x,
        y=alt.Y(
            "median:Q",
            title=f"Mediana ({unit})",
            scale=alt.Scale(zero=False),
        ),
        tooltip=[
            alt.Tooltip("observation:T", title="Coleta", format="%d/%m/%Y"),
            alt.Tooltip("valor:N", title="Mediana"),
            *(
                [alt.Tooltip("dia:T", title="Publicação", format="%d/%m/%Y")]
                if date_field == "published_on"
                else []
            ),
        ],
    )
    lines = series.mark_line(strokeWidth=2).encode(detail="período:N")
    points = series.mark_circle(size=65).transform_filter(alt.datum.recorte)
    events = [{"dia": cutoff, "evento": "Decisão do Copom"}]
    if publication is not None and cutoff < publication <= end:
        events.append({"dia": publication, "evento": "Publicação da ata"})
    rules = (
        alt.Chart(pd.DataFrame(events))
        .mark_rule(strokeWidth=2, color="currentColor")
        .encode(
            x=x,
            strokeDash=alt.StrokeDash(
                "evento:N", title=None, legend=alt.Legend(orient="top")
            ),
            tooltip=[
                alt.Tooltip("evento:N", title="Evento"),
                alt.Tooltip("dia:T", title="Data", format="%d/%m/%Y"),
            ],
        )
    )
    st.altair_chart(
        (lines + points + rules)
        .properties(
            height=285,
            description="Medianas do Focus, decisão e divulgação da ata.",
            usermeta={"embedOptions": {"actions": False}},
        )
        .configure_legend(symbolStrokeColor="currentColor")
    )


def _annual_expectations(
    data: pd.DataFrame,
    annual: pd.DataFrame,
    cutoff: pd.Timestamp,
    publication: pd.Timestamp | None,
) -> None:
    """Show annual market revisions and the exact dates of a chosen series.

    Args:
        data: Full published daily data for the historical chart.
        annual: Annual snapshots in the decision windows.
        cutoff: Date of the Copom decision.
        publication: Official publication date of the minutes, if available.
    """
    if annual.empty:
        st.info("As projeções anuais publicadas não cobrem estas janelas.")
        return
    st.subheader("Evolução das projeções anuais")
    years = sorted(annual["target_year"].dropna().astype(int).unique())
    year = st.selectbox(
        "Ano projetado", years, width=220, key="ano_focus", bind="query-params"
    )
    selected = annual[annual["target_year"] == year]
    indicators = [
        name for name in _SERIES if name in set(selected["indicator"])
    ]
    table = []
    for indicator in indicators:
        label, unit = _SERIES[indicator]
        revision_unit = unit if unit == "R$/US$" else "p.p."
        quotes = selected[selected["indicator"] == indicator].set_index(
            "window"
        )
        record = {"Indicador": label}
        for window, name in _WINDOWS.items():
            value = quotes["median"].get(window, float("nan"))
            record[name] = _number(value, unit)
        for window in (7, 14):
            revision = quotes["revision"].get(window, float("nan"))
            record[f"Δ {_WINDOWS[window]}"] = _number(
                revision, revision_unit, signed=True
            )
        table.append(record)
    st.dataframe(
        table,
        hide_index=True,
        column_config={"Indicador": st.column_config.TextColumn(pinned=True)},
    )
    st.caption(
        "Δ mede a revisão frente à mediana pré-decisão. "
        "— indica ausência de coleta ou de uma base comparável."
    )

    indicator = st.selectbox(
        "Indicador no gráfico",
        indicators,
        format_func=lambda name: _SERIES[name][0],
        key="indicador_focus",
        bind="query-params",
    )
    unit = _SERIES[indicator][1]
    quotes = selected[selected["indicator"] == indicator]
    series = data[
        (data["indicator"] == indicator) & (data["target_year"] == year)
    ]
    _history_chart(series, quotes, cutoff, publication, unit)
    with st.expander("Datas das coletas no gráfico"):
        collections = []
        for item in quotes.itertuples(index=False):
            observed = cast(pd.Timestamp, item.observation)
            record = {
                "Janela": _WINDOWS[int(item.window)],
                "Coleta": f"{observed:%d/%m/%Y}",
                "Mediana": _number(item.median, unit),
            }
            reported = cast(
                pd.Timestamp, getattr(item, "published_on", observed)
            )
            if hasattr(item, "published_on"):
                record["Publicação"] = f"{reported:%d/%m/%Y}"
            if publication is not None:
                if reported < publication:
                    record["Em relação à ata"] = "Antes da divulgação"
                elif reported == publication:
                    record["Em relação à ata"] = "No dia da divulgação"
                else:
                    record["Em relação à ata"] = "Depois da divulgação"
            collections.append(record)
        st.table(collections, hide_index=True)


def render_focus(
    data: pd.DataFrame,
    row: pd.Series,
    snapshots: pd.DataFrame,
    codes: tuple[str | None, str | None],
    comparison: pd.DataFrame,
    before: pd.DataFrame,
    as_of: date | None = None,
) -> None:
    """Show the decision and market expectations in the same meeting context.

    Args:
        data: Official daily Focus observations.
        row: Current Copom decision and minutes analysis.
        snapshots: Medians selected for the five decision windows.
        codes: Survey targets for the current and following meetings.
        comparison: Pre-decision medians and four-week revisions.
        before: Latest dated pre-decision readings for the two targets.
        as_of: Last included day when publication dates are verified.
    """
    if data.empty:
        if as_of is not None:
            st.info(
                "Sem expectativas com publicação verificada até essa data."
            )
        else:
            st.info("Publique o histórico com `uv run lastro refresh_focus`.")
        return
    cutoff = pd.Timestamp(row["reference_date"])
    published = row.get("publication_date")
    publication = (
        cast(pd.Timestamp, pd.Timestamp(str(published)))
        if pd.notna(published)
        else None
    )
    if (
        as_of is not None
        and publication is not None
        and publication.date() > as_of
    ):
        publication = None
    label = f"Reunião em {cutoff:%d/%m/%Y}"
    if publication is not None:
        label += f" · ata divulgada em {publication:%d/%m/%Y}"
    st.caption(f"{label}.")
    if (as_of is None or publication is not None) and row.get(
        "sentiment_label"
    ):
        st.markdown(
            f"**Tom da ata** {row['sentiment_label'].capitalize()} "
            f"· **Orientação para a Selic** {row['guidance_label']}"
        )
        st.markdown(f"[Abrir ata oficial]({row['source']})")
    st.markdown(f"[Séries Focus do Banco Central]({Cfg.FOCUS_CATALOG_URL})")
    if as_of is not None or not snapshots.empty:
        _meeting_expectations(row, before, snapshots, codes, as_of)
    if snapshots.empty:
        st.info("O histórico Focus publicado não cobre esta reunião.")
    else:
        _annual_expectations(
            data,
            snapshots[snapshots["target_year"].notna()],
            cutoff,
            publication,
        )
    with st.expander("Como ler os recortes"):
        basis = "publicação" if as_of is not None else "coleta"
        st.markdown(
            f"Cada coluna usa a última {basis} dentro de sua janela, em dias "
            "corridos em relação à decisão. **−2 semanas** cobre de −20 a "
            "−14, **−1 semana** de −13 a −7 e **pré-decisão** de −6 a −1. "
            "**+1 semana** cobre de +1 a +7 e **+2 semanas** de +8 a +14."
            "\n\nO painel usa as séries diárias que alimentam o boletim "
            "semanal. As medianas resumem as projeções das instituições "
            "consultadas. As revisões mostram quanto as projeções mudaram "
            "no período, que pode incluir outras notícias além da ata."
        )
        latest = data["observation"].max()
        st.caption(f"O acervo Focus tem coletas até {latest:%d/%m/%Y}.")
        if "target_meeting" not in data:
            st.caption(
                "Atualize o acervo com `uv run lastro refresh_focus` "
                "para incluir Selic por reunião e indicadores fiscais."
            )
    if not comparison.empty:
        annual_years = comparison["target_year"].between(
            cutoff.year, cutoff.year + 3
        )
        with st.expander(
            "Expectativas pré-decisão · revisão em quatro semanas"
        ):
            table = []
            for item in comparison.loc[annual_years].to_dict("records"):
                label, unit = _SERIES[item["indicator"]]
                revision_unit = unit if unit == "R$/US$" else "p.p."
                record = {
                    "Indicador": label,
                    "Ano": int(item["target_year"]),
                    "Mediana": _number(item["median"], unit),
                    "Revisão (4 sem.)": _number(
                        item["revision"], revision_unit, signed=True
                    ),
                    "Coleta": f"{item['observation']:%d/%m/%Y}",
                }
                if as_of is not None:
                    record["Publicação"] = f"{item['published_on']:%d/%m/%Y}"
                table.append(record)
            st.table(table, hide_index=True, border="horizontal")
