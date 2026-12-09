"""Regression tests for Streamlit's generation-aware cache."""

import json

import pandas as pd
import pytest
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from lastro_ai import bootstrap
from lastro_ai import config as Cfg
from lastro_ai.agent.tools.retrieval import resolve_scope
from lastro_ai.core.copom_analytics import build_copom_analyses
from lastro_ai.core.prompts import load_system_prompt, load_task_prompt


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
    rows = build_copom_analyses(pages, [])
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
        {
            "indicator": ["IPCA"] * 4,
            "observation": [
                "2026-09-15",
                "2026-10-06",
                "2026-11-03",
                "2026-11-04",
            ],
            "target_year": [2026] * 4,
            "median": [4.0, 4.2, 4.5, 5.0],
        }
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
    assert resolve_scope(app.code[0].value).meetings == (282,)
    assert any("282.pdf#page=5" in item.value for item in app.markdown)
    table = app.tabs[1].table[0].value
    assert table.iloc[0]["Mediana"] == "4,50%"
    assert table.iloc[0]["Revisão (4 sem.)"] == "+0,30 p.p."
    summary.assert_not_called()
    macro.assert_not_called()

    app.selectbox[1].select("Comparação com a reunião anterior").run()
    comparison = resolve_scope(app.code[0].value)
    assert [part.meetings for part in comparison.parts] == [(282,), (281,)]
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

    app.selectbox[0].select(281).run()
    assert not app.exception
    assert resolve_scope(app.code[0].value).meetings == (281,)
    assert "Comparação com a reunião anterior" not in app.selectbox[1].options
    assert app.tabs[1].table[0].value.iloc[0]["Mediana"] == "4,00%"
    assert all(
        "Síntese da 282ª reunião" not in item.value for item in app.markdown
    )

    linked = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    linked.query_params["reuniao"] = ["281ª reunião · 16/09/2026"]
    linked.run()
    assert not linked.exception
    assert linked.selectbox[0].value == 281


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


@pytest.mark.parametrize("coverage", ["joint", "separate", "no_focus"])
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
    if coverage == "joint":
        claims[0]["evidence"].append("E2")
    elif coverage == "separate":
        claims.append({"text": "A mediana subiu.", "evidence": ["E2"]})
    else:
        focus = focus.iloc[2:]
    generate = mocker.Mock(return_value=json.dumps({"claims": claims}))
    mocker.patch.object(bootstrap, "_create_generator", return_value=generate)

    result = bootstrap.dashboard_macro_analysis("generation", 282, focus)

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
    if coverage == "joint":
        assert "282.pdf#page=5" in result
        assert f"]({Cfg.FOCUS_CATALOG_URL})" in result
    else:
        assert "não conseguiu relacionar a ata e o Focus" in result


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
