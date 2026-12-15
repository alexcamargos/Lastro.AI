"""Regression tests for Streamlit's generation-aware cache."""

import json
from datetime import date

import pandas as pd
import pytest
from httpx import HTTPError
from langchain_core.documents import Document
from pytest_mock import MockerFixture
from streamlit.testing.v1 import AppTest

from lastro_ai import bootstrap
from lastro_ai import config as Cfg
from lastro_ai.agent.tools.retrieval import resolve_scope
from lastro_ai.api.copom import Meeting, Projection, Release, ReleaseRef
from lastro_ai.api.qa import Scope
from lastro_ai.core.copom_analytics import (
    build_copom_analyses,
    copom_lexicon_source,
    vocabulary_summary,
)
from lastro_ai.core.prompts import load_system_prompt, load_task_prompt


@pytest.fixture(autouse=True)
def _without_local_catalog(mocker: MockerFixture) -> None:
    """Keep indexed-dashboard tests independent of the local BCB catalog.

    Args:
        mocker: Replacement for the independent catalog reader.
    """
    mocker.patch.object(bootstrap, "dashboard_meetings", return_value=())


def test_dashboard_refresh_and_publication_are_visible(mocker):
    """Read new corpus and lexicon versions and honor manual reloads.

    Args:
        mocker: Patches for the dashboard data adapters.
    """
    versions = mocker.patch.object(
        bootstrap, "dashboard_versions", return_value=("one", "rates", b"v1")
    )
    load = mocker.patch.object(
        bootstrap, "dashboard_data", return_value=([], [], [])
    )
    app = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    app.run()
    versions.return_value = ("two", "rates", b"v1")
    app.run()
    app.run()
    versions.return_value = ("two", "rates", b"v2")
    app.run()
    app.button[0].click().run()
    app.button[0].click().run()
    assert not app.exception
    assert [call.args[0] for call in load.call_args_list] == [
        ("one", "rates", b"v1"),
        ("two", "rates", b"v1"),
        ("two", "rates", b"v2"),
        ("two", "rates", b"v2"),
        ("two", "rates", b"v2"),
    ]


def test_tone_tabs_remain_accessible_before_minutes_are_indexed(
    mocker: MockerFixture,
) -> None:
    """Show historical tone while awaiting minutes for the active meeting.

    Args:
        mocker: Replacements for the official catalog and published corpus.
    """
    page = Document(
        page_content="O Copom destacou a persistência da inflação.",
        metadata={
            "document_type": "ata_copom",
            "meeting_number": 282,
            "page": 1,
            "reference_date": "2026-11-04",
            "source": "https://www.bcb.gov.br/282.pdf",
        },
    )
    rows = build_copom_analyses([page], [])
    mocker.patch.object(
        bootstrap,
        "dashboard_meetings",
        return_value=(Meeting("2026-11-04", 282), Meeting("2026-12-09", 283)),
    )
    mocker.patch.object(
        bootstrap, "dashboard_versions", return_value=("tone", "", b"v1")
    )
    mocker.patch.object(
        bootstrap,
        "dashboard_data",
        return_value=(rows, vocabulary_summary(rows), []),
    )
    mocker.patch.object(
        bootstrap, "dashboard_focus_version", return_value="empty-for-tone"
    )
    mocker.patch.object(
        bootstrap, "dashboard_focus", return_value=pd.DataFrame()
    )
    mocker.patch.object(
        bootstrap, "dashboard_meeting_rate", return_value=(None, None)
    )

    app = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    app.query_params["reuniao"] = ["283"]
    app.run()

    assert not app.exception
    tabs = {tab.label: tab for tab in app.tabs}
    assert "Focus" in tabs
    assert tabs["Histórico"].get("vega_lite_chart")
    assert tabs["Vocabulário"].table
    assert "O escore da ata fica disponível" in tabs["Linguagem"].info[0].value
    assert not tabs["Linguagem"].metric

    app.selectbox(key="reuniao").select(282).run()

    assert not app.exception
    tabs = {tab.label: tab for tab in app.tabs}
    assert [metric.label for metric in tabs["Linguagem"].metric] == [
        "Escore lexical",
        "Peso hawkish",
        "Peso dovish",
    ]


def test_vocabulary_compares_directional_terms_on_a_shared_scale(
    mocker: MockerFixture,
) -> None:
    """Recompute the term rankings for the selected dates and count.

    Args:
        mocker: Replacements for calendar and published dashboard data.
    """
    long_term = "política monetária restritiva por período prolongado"
    samples = [
        (266, "2024-11-06", {"aperto monetário": 120}),
        (
            279,
            "2026-04-29",
            {"risco de baixa": 20, long_term: 15, "inflação": 18},
        ),
        (281, "2026-07-29", {long_term: 20, "inflação": 13}),
        (282, "2026-11-04", {"risco de alta": 50, "inflação": 10}),
    ]
    rows = build_copom_analyses(
        [
            Document(
                page_content="".join(
                    f"{term}. " * n for term, n in counts.items()
                ),
                metadata={
                    "document_type": "ata_copom",
                    "meeting_number": number,
                    "page": 1,
                    "reference_date": reference,
                    "source": f"https://www.bcb.gov.br/{number}.pdf",
                },
            )
            for number, reference, counts in samples
        ],
        [],
    )
    mocker.patch.object(
        bootstrap,
        "dashboard_versions",
        return_value=("vocabulary", "", copom_lexicon_source()),
    )
    mocker.patch.object(
        bootstrap,
        "dashboard_data",
        return_value=(rows, vocabulary_summary(rows), []),
    )
    mocker.patch.object(bootstrap, "dashboard_focus_version", return_value="")
    mocker.patch.object(
        bootstrap, "dashboard_meeting_rate", return_value=(None, None)
    )

    app = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    app.run()

    assert not app.exception
    tab = next(tab for tab in app.tabs if tab.label == "Vocabulário")
    hawkish, dovish = [
        json.loads(chart.proto.spec) for chart in tab.get("vega_lite_chart")
    ]
    hawkish_axis = hawkish["layer"][0]["encoding"]
    assert hawkish_axis["y"]["sort"] == [long_term, "risco de alta"]
    assert hawkish_axis["x"]["field"] == "atas"
    assert hawkish_axis["x"]["scale"]["domain"] == [0, 2]
    assert hawkish["layer"][2]["encoding"]["x"] == hawkish_axis["x"]
    assert dovish["layer"][0]["encoding"]["x"]["scale"]["domain"] == [0, 2]

    tab.toggle(key="show_neutral_vocabulary").set_value(True).run()

    assert not app.exception
    tab = next(tab for tab in app.tabs if tab.label == "Vocabulário")
    neutral = json.loads(tab.get("vega_lite_chart")[2].proto.spec)
    assert neutral["layer"][0]["encoding"]["x"]["scale"]["domain"] == [0, 3]

    tab.radio(key="vocabulary_metric").set_value("ocorrencias").run()

    assert not app.exception
    tab = next(tab for tab in app.tabs if tab.label == "Vocabulário")
    hawkish = json.loads(tab.get("vega_lite_chart")[0].proto.spec)
    hawkish_axis = hawkish["layer"][0]["encoding"]
    assert hawkish_axis["x"]["field"] == "ocorrencias"
    assert hawkish_axis["y"]["sort"] == ["risco de alta", long_term]
    assert hawkish["layer"][2]["encoding"]["x"] == hawkish_axis["x"]

    app.selectbox(key="vocabulary_period").select("Todo o acervo").run()

    tab = next(tab for tab in app.tabs if tab.label == "Vocabulário")
    hawkish = json.loads(tab.get("vega_lite_chart")[0].proto.spec)
    assert (
        hawkish["layer"][0]["encoding"]["y"]["sort"][0] == "aperto monetário"
    )

    app.selectbox(key="vocabulary_period").select("Personalizado").run()
    app.date_input(key="vocabulary_dates").set_value(
        (date(2026, 4, 29), date(2026, 7, 29))
    ).run()

    assert not app.exception
    tab = next(tab for tab in app.tabs if tab.label == "Vocabulário")
    hawkish, dovish, neutral = [
        json.loads(chart.proto.spec) for chart in tab.get("vega_lite_chart")
    ]
    assert hawkish["layer"][0]["encoding"]["x"]["scale"]["domain"] == [0, 35]
    assert dovish["layer"][0]["encoding"]["y"]["sort"] == ["risco de baixa"]
    assert neutral["layer"][0]["encoding"]["x"]["scale"]["domain"] == [0, 35]
    assert "2 atas no período" in tab.caption[0].value

    app.date_input(key="vocabulary_dates").set_value(
        (date(2026, 5, 1), date(2026, 5, 31))
    ).run()

    tab = next(tab for tab in app.tabs if tab.label == "Vocabulário")
    assert "Não há atas analisadas no período" in tab.info[0].value
    assert not tab.get("vega_lite_chart")

    app.selectbox(key="vocabulary_period").select("Comparar semestres").run()

    assert not app.exception
    tab = next(tab for tab in app.tabs if tab.label == "Vocabulário")
    assert len(tab.get("vega_lite_chart")) == 2
    comparison = tab.dataframe[0].value.set_index("Termo")
    assert comparison.loc[long_term, "Variação (p.p.)"] == -50
    assert comparison.loc["risco de alta", "6 meses anteriores"] == 0
    assert comparison.loc["risco de alta", "Variação (p.p.)"] == 50
    assert comparison.loc["risco de baixa", "Últimos 6 meses"] == 0
    assert comparison.loc["risco de baixa", "Variação (p.p.)"] == -100
    assert "aperto monetário" not in comparison.index

    app.radio(key="vocabulary_comparison_metric").set_value(
        "ocorrencias"
    ).run()

    assert not app.exception
    tab = next(tab for tab in app.tabs if tab.label == "Vocabulário")
    comparison = tab.dataframe[0].value.set_index("Termo")
    assert comparison.loc[long_term, "Variação (por ata)"] == -5


def test_dashboard_scopes_questions_and_focus_to_selected_meeting(mocker):
    """Use the same meeting in excerpts, questions and the Focus cutoff.

    Args:
        mocker: Patches for the corpus and Focus snapshot readers.
    """
    pages = [
        Document(
            page_content="O Copom decidiu manter a taxa Selic em 15,00% a.a.",
            metadata={
                "document_type": "ata_copom",
                "meeting_number": meeting,
                "page": 5,
                "reference_date": date,
                "source": f"https://www.bcb.gov.br/{meeting}.pdf",
            },
        )
        for meeting, date in [(281, "2026-09-16"), (282, "2026-11-04")]
    ]
    rows = build_copom_analyses(
        pages,
        [
            {
                "meeting_number": 282,
                "reference_date": "2026-11-04",
                "publication_date": "2026-11-10",
                "selic": 15.0,
            },
        ],
    )
    mocker.patch.object(
        bootstrap,
        "dashboard_versions",
        return_value=("meetings", "rates", b"v1"),
    )
    mocker.patch.object(
        bootstrap, "dashboard_data", return_value=(rows, [], [])
    )
    focus_version = mocker.patch.object(
        bootstrap, "dashboard_focus_version", return_value="a"
    )
    focus = pd.DataFrame(
        [
            ("IPCA", "2026-09-15", 2026, None, 4.0),
            ("IPCA", "2026-10-06", 2026, None, 4.2),
            ("IPCA", "2026-11-03", 2026, None, 4.5),
            ("IPCA", "2026-11-04", 2026, None, 5.0),
            ("IPCA", "2026-11-12", 2026, None, 4.4),
            ("Selic", "2026-11-03", None, "R7/2026", 14.75),
            ("Selic", "2026-11-04", None, "R7/2026", 14.75),
            ("Selic", "2026-11-03", None, "R8/2026", 14.50),
            ("Selic", "2026-11-11", None, "R8/2026", 14.75),
        ],
        columns=[
            "indicator",
            "observation",
            "target_year",
            "target_meeting",
            "median",
        ],
    )
    mocker.patch.object(bootstrap, "dashboard_focus", return_value=focus)
    summary = mocker.patch.object(
        bootstrap, "dashboard_summary", return_value="Síntese da 282ª reunião."
    )
    macro = mocker.patch.object(
        bootstrap,
        "dashboard_macro_analysis",
        return_value="Análise integrada da 282ª reunião.",
    )

    app = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    app.run()
    assert not app.exception
    assert rows[1]["questions"][0] in [item.value for item in app.markdown]
    assert any("282.pdf#page=5" in item.value for item in app.markdown)
    table = app.tabs[1].table[-1].value
    assert table.iloc[0]["Mediana"] == "4,50%"
    assert table.iloc[0]["Revisão (4 sem.)"] == "+0,30 p.p."
    expectations, annual = app.tabs[1].dataframe
    assert expectations.value.iloc[1]["+1 semana"] == (
        "14,75 % a.a. · 11/11 (+0,25 p.p.)"
    )
    assert annual.value.iloc[0]["Δ +2 semanas"] == "-0,10 p.p."
    assert annual.value.iloc[0]["+1 semana"] == "—"
    metrics = {metric.label: metric.value for metric in app.tabs[1].metric}
    assert metrics["Acima da mediana"] == "+0,25 p.p."
    assert any(
        "ata divulgada em 10/11/2026" in item.value
        for item in app.tabs[1].caption
    )
    summary.assert_not_called()
    macro.assert_not_called()

    app.selectbox[1].select("Comparação com a reunião anterior").run()
    ask = mocker.patch.object(
        bootstrap,
        "dashboard_question",
        return_value=("[Ata](https://www.bcb.gov.br/282.pdf#page=5)", Scope()),
    )
    app.button(key="open_copom_question").click().run()
    prefilled = app.chat_input[0].proto.value
    comparison = resolve_scope(prefilled)
    assert [part.meetings for part in comparison.parts] == [(282,), (281,)]
    ask.assert_not_called()
    app.chat_input[0].set_value(prefilled).run()
    assert ask.call_args.args[2:] == (Scope(), 282, "meetings")
    assert "282.pdf#page=5" in app.chat_message[1].markdown[0].value

    app.button(key="generate_copom_summary").click().run()
    summary.assert_called_once_with("meetings", 282)

    app.button(key="generate_copom_macro").click().run()
    assert macro.call_args.args == ("meetings", 282)
    assert any(
        "Análise integrada da 282ª reunião" in item.value
        for item in app.markdown
    )
    focus_version.return_value = "b"
    app.run()
    assert all(
        "Análise integrada da 282ª reunião" not in item.value
        for item in app.markdown
    )
    macro.assert_called_once()

    app.selectbox(key="reuniao").select(281).run()
    assert not app.exception
    assert rows[0]["questions"][0] in [item.value for item in app.markdown]
    assert "Comparação com a reunião anterior" not in next(
        widget.options
        for widget in app.selectbox
        if widget.label == "Tema da pergunta"
    )
    assert app.tabs[1].table[-1].value.iloc[0]["Mediana"] == "4,00%"
    assert all(
        "Síntese da 282ª reunião" not in item.value for item in app.markdown
    )

    linked = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    linked.query_params["reuniao"] = ["281ª reunião · 16/09/2026"]
    linked.run()
    assert not linked.exception
    assert linked.selectbox[0].value == 281


def test_document_chat_is_lazy_and_keeps_state_in_its_browser_session(mocker):
    """Ask about reports even without minutes and keep successful turns.

    Args:
        mocker: Patches for the dashboard data and conversation backend.
    """
    mocker.patch.object(Cfg, "GROQ_API_KEY", "configured")
    mocker.patch.object(Cfg, "LLM_PROVIDER", "groq")
    mocker.patch.object(
        bootstrap, "dashboard_versions", return_value=("reports", "", b"v1")
    )
    mocker.patch.object(bootstrap, "dashboard_data", return_value=([], [], []))
    scope = Scope(kinds=("rpm",), periods=("2025-06",))
    ask = mocker.patch.object(
        bootstrap,
        "dashboard_question",
        side_effect=[("Resposta à primeira pergunta", scope), HTTPError("AI")],
    )
    app = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    app.run()
    assert not app.chat_input
    app.button(key="open_document_chat").click().run()
    ask.assert_not_called()
    app.chat_input[0].set_value("O que diz o RPM de junho de 2025?").run()
    assert ask.call_args.args[1:] == ("groq", Scope(), None, None)
    assert len(app.chat_message) == 2
    assert not next(
        button for button in app.button if button.label == "Nova conversa"
    ).proto.disabled

    app.selectbox(key="document_chat_provider_select").select("ollama").run()
    app.chat_input[0].set_value("E quais riscos foram apresentados?").run()
    assert ask.call_args.args[1:] == ("ollama", scope, None, None)
    assert "provedor está indisponível" in app.warning[0].value
    app.run()
    assert len(app.chat_message) == 2
    assert not app.exception

    another = AppTest.from_file(
        str(Cfg.STREAMLIT_APP_PATH), default_timeout=25
    )
    another.run().button(key="open_document_chat").click().run()
    assert not another.chat_message
    assert (
        another.selectbox(key="document_chat_provider_select").value == "groq"
    )

    next(
        button for button in app.button if button.label == "Nova conversa"
    ).click().run()
    assert not app.chat_message
    next(
        button
        for button in app.button
        if button.label == "Desfazer nova conversa"
    ).click().run()
    assert len(app.chat_message) == 2
    next(
        button for button in app.button if button.label == "Nova conversa"
    ).click().run()
    assert not app.chat_message
    ask.side_effect = None
    ask.return_value = ("Nova resposta", Scope())
    app.chat_input[0].set_value("Quais edições estão no acervo?").run()
    assert ask.call_args.args[1:] == ("ollama", Scope(), None, None)


def test_dashboard_summary_cites_only_selected_minutes(mocker):
    """Give the summary model only excerpts from the pinned meeting.

    Args:
        mocker: Patches for published pages and model generation.
    """
    pages = [
        Document(
            page_content=f"O Copom decidiu manter a Selic em {rate}% a.a.",
            metadata={
                "document_id": f"copom-{number}",
                "document_type": "ata_copom",
                "meeting_number": number,
                "page": page,
                "reference_date": "2026-11-04",
                "source": f"https://www.bcb.gov.br/{number}.pdf",
            },
        )
        for number, page, rate in [(281, 3, "14,00"), (282, 5, "13,75")]
    ]
    load = mocker.patch.object(bootstrap, "read_pages", return_value=pages)
    generate = mocker.Mock(
        return_value=json.dumps(
            {
                "claims": [
                    {"text": "O Copom manteve a taxa.", "evidence": ["E1"]}
                ]
            }
        )
    )
    mocker.patch.object(bootstrap, "_create_generator", return_value=generate)

    result = bootstrap.dashboard_summary("generation", 282)

    assert load.call_args.args[0].name == "generation"
    payload = json.loads(generate.call_args.args[0][1][1])
    assert [item["edition"] for item in payload["evidence"]] == ["copom-282"]
    assert "282.pdf#page=5" in result
    assert "281.pdf" not in result


@pytest.mark.parametrize(
    "coverage", ["joint", "separate", "no_focus", "different_horizons"]
)
def test_macro_analysis_pins_coverage_and_links(coverage, mocker):
    """Check that integrated claims cite both evidence sources when available.

    Args:
        coverage: Case for joint citations, separate mentions or absent Focus.
        mocker: Patches for the published corpus and language model.
    """
    page = Document(
        page_content="O Copom decidiu manter a taxa Selic em 13,75% a.a.",
        metadata={
            "document_id": "copom-282",
            "document_type": "ata_copom",
            "meeting_number": 282,
            "page": 5,
            "reference_date": "2026-11-04",
            "source": "https://www.bcb.gov.br/282.pdf",
        },
    )
    mocker.patch.object(bootstrap, "read_pages", return_value=[page])
    focus = pd.DataFrame(
        {
            "indicator": ["IPCA"] * 4,
            "observation": pd.to_datetime(
                ["2026-10-06", "2026-11-03", "2026-11-04", "2026-11-05"]
            ),
            "target_year": [2026] * 4,
            "median": [4.2, 4.5, 5.9, 6.0],
        }
    )
    claims: list[dict] = [
        {"text": "O Copom manteve a Selic.", "evidence": ["E1"]}
    ]
    minutes_ref = None
    if coverage == "different_horizons":
        minutes_ref = ReleaseRef("ata", 282, "2026-11-04", "2026-11-10", "Ata")
        mocker.patch.object(
            bootstrap,
            "dashboard_release",
            return_value=Release(
                "https://www.bcb.gov.br/282.pdf",
                (
                    Projection("IPCA", 2026, None, "5.6"),
                    Projection("IPCA", 2028, 2, "3.5"),
                ),
            ),
        )
        focus.loc[4] = ("IPCA", pd.Timestamp("2026-11-03"), 2028, 4.0)
    if coverage in {"joint", "different_horizons"}:
        claims[0]["evidence"].append("E2")
    elif coverage == "separate":
        claims.append({"text": "A mediana subiu.", "evidence": ["E2"]})
    else:
        focus = focus.iloc[2:]
    generate = mocker.Mock(return_value=json.dumps({"claims": claims}))
    mocker.patch.object(bootstrap, "_create_generator", return_value=generate)

    result = bootstrap.dashboard_macro_analysis(
        "generation", 282, focus, minutes_ref=minutes_ref
    )

    payload = json.loads(generate.call_args.args[0][1][1])
    assert payload["scope"]["meetings"] == [282]
    if coverage == "no_focus":
        assert len(payload["evidence"]) == 1
        assert "O acervo do Focus está sem dados" in result
        assert "282.pdf#page=5" in result
        return

    focus_evidence = payload["evidence"][1]
    assert focus_evidence["date"] == "2026-11-03"
    assert "4,50 %" in focus_evidence["text"]
    assert "+0,30 p.p." in focus_evidence["text"]
    assert "5,90" not in focus_evidence["text"]
    assert "6,00" not in focus_evidence["text"]
    if coverage in {"joint", "different_horizons"}:
        assert "282.pdf#page=5" in result
        assert f"]({Cfg.FOCUS_CATALOG_URL})" in result
    else:
        assert "não conseguiu relacionar a ata e o Focus" in result
    if coverage == "different_horizons":
        assert len(payload["evidence"]) == 2
        assert "| Ano de 2026 | 5,60% | 4,50% | +1,10 p.p. |" in result
        assert "| Ano de 2028 | — | 4,00% | — |" in result
        assert "| 4 trimestres até o 2º tri 2028 | 3,50% | — | — |" in result


def test_system_prompt_places_contract_before_profile():
    """Keep the response contract and citation rules ahead of profile style."""
    prompt = load_system_prompt("slm")
    assert prompt.startswith("Você é o Lastro.ai")
    assert "Nunca escreva marcadores de citação (como [E1])" in prompt
    assert prompt.index("Exemplo de formato:") < prompt.index(
        "Explique os termos técnicos"
    )


def test_task_prompts_load_and_validate_parameters():
    """Format packaged Copom task prompts and reject missing tasks or keys."""
    summary = load_task_prompt("copom_summary", meeting=282)
    assert "282ª reunião do Copom" in summary
    assert "claims" in summary

    coverage = load_task_prompt("copom_macro_with_focus")
    macro = load_task_prompt(
        "copom_macro_analysis", meeting=282, coverage=coverage
    )
    assert "282ª reunião do Copom" in macro
    assert "inclua na lista evidence ao menos um ID da ata" in macro
    assert "Cite a página da ata" not in macro

    with pytest.raises(ValueError, match="tarefa"):
        load_task_prompt("unknown_task")
    with pytest.raises(ValueError, match="formatar"):
        load_task_prompt("copom_summary", wrong_key=282)
