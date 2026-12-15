"""Compare the vocabulary of the Copom minutes across two semesters."""

from collections.abc import Callable
from datetime import timedelta
from textwrap import fill

import altair as alt
import pandas as pd
import streamlit as st

_PREVIOUS = "6 meses anteriores"
_RECENT = "Últimos 6 meses"
_COUNTS = ["termo", "classe", "atas", "ocorrencias"]


def _format_value(value: float) -> str:
    """Format a rate with up to two decimal places in Brazilian Portuguese.

    Args:
        value: Rate or rate difference to display.

    Returns:
        Number with a decimal comma and no trailing zeros.
    """
    return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def _comparison_chart(
    terms: pd.DataFrame, upper: float, unit: str, change_unit: str, name: str
) -> alt.LayerChart:
    """Draw paired bars and the largest increases and decreases in a class.

    Args:
        terms: Both semester rates and their differences for each term.
        upper: Common upper bound for the two directional charts.
        unit: Unit shown at the end of each bar.
        change_unit: Unit shown for the difference between bars.
        name: Vocabulary class name used in the chart description.

    Returns:
        Readable paired bars, including zero values for absent terms.
    """
    ordered = terms.sort_values(
        ["magnitude", "termo"], ascending=[False, True]
    )
    changed = ordered[ordered["variacao"] != 0]
    highlights = changed.groupby(changed["variacao"].gt(0)).head(4)
    remainder = ordered.drop(highlights.index).head(8 - len(highlights))
    ranked = pd.concat([highlights, remainder]).sort_values(
        ["variacao", "termo"], ascending=[False, True], ignore_index=True
    )
    changes = ranked["variacao"].map(
        lambda value: ("+" if value > 0 else "") + _format_value(value)
    )
    ranked = ranked.assign(
        rotulo=ranked["termo"].map(lambda term: fill(term, 34))
        + "\n"
        + changes
        + f" {change_unit}"
    )
    line_height = 15
    label_height = line_height * (1 + ranked["rotulo"].str.count("\n"))
    text_height = int(label_height.max())
    step = text_height + 48
    height = len(ranked) * step
    ranked["linha"] = ranked.index * step + 2
    y = alt.Y(
        "linha:Q",
        scale=alt.Scale(domain=[0, height], reverse=True, nice=False),
        axis=None,
    )
    bars_data = pd.concat(
        [
            ranked.assign(
                periodo=period,
                linha=ranked["linha"] + text_height + 14 + offset,
                frequencia=ranked[window],
                atas=ranked[f"atas_{window}"],
                ocorrencias=ranked[f"ocorrencias_{window}"],
                valor=ranked[window].map(_format_value) + unit,
            )
            for period, window, offset in (
                (_PREVIOUS, "anterior", 0),
                (_RECENT, "recente", 15),
            )
        ],
        ignore_index=True,
    )
    x = alt.X(
        "frequencia:Q",
        scale=alt.Scale(
            domain=[0, upper],
            rangeMax=alt.ExprRef(expr="width - 56"),
            nice=False,
        ),
        axis=None,
    )
    series = alt.Chart(bars_data).encode(
        x=x,
        y=y,
        tooltip=[
            alt.Tooltip("termo:N", title="Termo"),
            alt.Tooltip("periodo:N", title="Período"),
            alt.Tooltip("valor:N", title="Frequência"),
            alt.Tooltip("atas:Q", title="Atas com o termo", format="d"),
            alt.Tooltip("ocorrencias:Q", title="Ocorrências", format="d"),
        ],
    )
    color = alt.Color(
        "periodo:N",
        title=None,
        scale=alt.Scale(
            domain=[_PREVIOUS, _RECENT], range=["#8B829F", "#4A94CB"]
        ),
        legend=alt.Legend(orient="top", direction="horizontal"),
    )
    bars = series.mark_bar(
        orient="horizontal", size=9, cornerRadiusEnd=3
    ).encode(color=color)
    values = series.mark_text(
        align="left",
        baseline="middle",
        color="currentColor",
        dx=5,
        fontSize=12,
        fontWeight=600,
        aria=False,
    ).encode(text="valor:N")
    label_data = ranked.assign(
        linha=ranked["linha"] + text_height - label_height
    )
    labels = (
        alt.Chart(label_data)
        .mark_text(
            align="left",
            baseline="top",
            color="currentColor",
            fontSize=13,
            lineBreak="\n",
            lineHeight=line_height,
        )
        .encode(y=y, x=alt.value(0), text="rotulo:N")
    )
    return alt.LayerChart(
        layer=[bars, labels, values],
        height=height,
        description=f"Frequência de termos {name} nos dois semestres.",
        usermeta={"embedOptions": {"actions": False}},
    )


def render_semester_comparison(
    meetings: pd.DataFrame,
    dates: pd.Series,
    summarize: Callable[[list[dict]], list[dict]],
) -> None:
    """Compare disjoint recent semesters using counts normalized by minutes.

    Args:
        meetings: Published minutes and per-meeting vocabulary counts.
        dates: Meeting dates aligned with the minutes table.
        summarize: Lexicon-aware aggregation for a subset of minutes.
    """
    latest = pd.Timestamp(dates.max())
    start = (latest - pd.DateOffset(months=12)).date()
    cutoff = (latest - pd.DateOffset(months=6)).date()
    previous = meetings.loc[(dates >= start) & (dates < cutoff)]
    recent = meetings.loc[dates >= cutoff]
    previous_end = cutoff - timedelta(days=1)
    previous_unit = "ata" if len(previous) == 1 else "atas"
    recent_unit = "ata" if len(recent) == 1 else "atas"
    st.caption(
        f"**{_PREVIOUS}** · {start:%d/%m/%Y} a {previous_end:%d/%m/%Y} "
        f"({len(previous)} {previous_unit})  \n"
        f"**{_RECENT}** · {cutoff:%d/%m/%Y} a {latest:%d/%m/%Y} "
        f"({len(recent)} {recent_unit})"
    )
    if previous.empty or recent.empty:
        st.info("A comparação requer atas analisadas nos dois períodos.")
        return

    metrics = {
        "atas": "% de atas com o termo",
        "ocorrencias": "Ocorrências por ata",
    }
    field = st.radio(
        "Comparar por",
        list(metrics),
        horizontal=True,
        format_func=metrics.__getitem__,
        key="vocabulary_comparison_metric",
        bind="query-params",
        help=(
            "A proporção conta cada ata com o termo uma vez. "
            "A média divide o total de menções pelo número de atas."
        ),
    )
    proportion = field == "atas"
    factor = 100 if proportion else 1
    unit = "%" if proportion else ""
    change_unit = "p.p." if proportion else "por ata"
    first, last = [
        pd.DataFrame(
            summarize(window[["vocabulary"]].to_dict("records")),
            columns=_COUNTS,
        )
        for window in (previous, recent)
    ]
    terms = first.merge(
        last,
        on=["termo", "classe"],
        how="outer",
        suffixes=("_anterior", "_recente"),
    )
    terms = terms[terms["classe"].isin(["hawkish", "dovish"])].copy()
    if terms.empty:
        st.info(
            "Nenhum termo hawkish ou dovish foi encontrado nesses períodos."
        )
        return

    for window, count in (
        ("anterior", len(previous)),
        ("recente", len(recent)),
    ):
        for count_field in metrics:
            count_column = f"{count_field}_{window}"
            terms[count_column] = terms[count_column].fillna(0).astype(int)
        terms[window] = terms[f"{field}_{window}"] * factor / count
    terms["variacao"] = (terms["recente"] - terms["anterior"]).round(10)
    terms["magnitude"] = terms["variacao"].abs()
    upper = (
        100.0
        if proportion
        else float(terms[["anterior", "recente"]].max().max())
    )
    st.caption("Até 8 termos por classe, com as maiores altas e quedas.")
    for column, name in zip(
        st.columns(2, gap="large"), ("Hawkish", "Dovish"), strict=True
    ):
        subset = terms[terms["classe"] == name.lower()]
        with column:
            st.subheader(name)
            if subset.empty:
                st.caption("Nenhum termo desta classe nos dois períodos.")
            else:
                st.altair_chart(
                    _comparison_chart(subset, upper, unit, change_unit, name)
                )

    with st.expander("Tabela completa da comparação"):
        columns = ["termo", "classe", "anterior", "recente", "variacao"]
        table = terms.sort_values(
            ["magnitude", "termo"], ascending=[False, True]
        )
        st.dataframe(
            table[columns]
            .round(2)
            .rename(
                columns={
                    "termo": "Termo",
                    "classe": "Classe",
                    "anterior": _PREVIOUS,
                    "recente": _RECENT,
                    "variacao": f"Variação ({change_unit})",
                }
            ),
            hide_index=True,
        )
