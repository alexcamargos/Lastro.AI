"""Regression tests for the independent Copom agenda and meeting view."""

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import requests
from pytest_mock import MockerFixture
from streamlit.testing.v1 import AppTest

from lastro_ai import bootstrap
from lastro_ai import config as Cfg
from lastro_ai.api.copom import Meeting, Projection, Release, ReleaseRef
from lastro_ai.core.copom_comparison import extract_release
from lastro_ai.core.copom_feed import CopomFeed


def test_official_feed_keeps_its_copy_and_updates_each_source(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    """Retain a communiqué when its feed fails while publishing a new ata.

    Args:
        tmp_path: Isolated raw, interim and processed layers.
        mocker: Mocked official responses.
    """
    statement = {
        "nro_reuniao": 283,
        "dataReferencia": "2026-12-09",
        "titulo": "Copom mantém a taxa Selic",
        "textoComunicado": (
            "<p>Há <strong>inflação persistente</strong><sup>1</sup>.</p>"
            "<table><tr><td>Uma tabela</td></tr></table>"
        ),
    }
    minutes = {
        "nroReuniao": 283,
        "dataReferencia": "2026-12-09",
        "dataPublicacao": "2026-12-15",
        "titulo": "283ª Reunião",
        "textoAta": "<p>Texto da ata.</p>",
    }
    offline = False

    def get(url: str, *, params: dict, timeout: tuple) -> object:
        """Serve the BCB endpoint shapes used in the collection.

        Args:
            url: Endpoint called by the feed.
            params: Official service arguments supplied by the feed.
            timeout: Connection and read timeouts.

        Returns:
            Mocked context manager for an official API response.

        Raises:
            requests.ConnectionError: The communiqué provider is offline.
        """
        endpoint = url.split("/")[-1]
        data: list[dict[str, object]]
        if endpoint == "ultimas":
            data = [
                {
                    "Subtitulo": "283ª reunião",
                    "DataReferencia": "09/12/2026 21:44:17",
                    "LinkPagina": "/controleinflacao/comunicadoscopom/21352",
                }
            ]
        elif endpoint.startswith("comunicados"):
            if offline:
                raise requests.ConnectionError("source offline")
            data = [statement]
        elif endpoint.startswith("atas"):
            data = (
                [minutes]
                if offline
                else [
                    {
                        **minutes,
                        "nroReuniao": 282,
                        "dataReferencia": "2026-11-04",
                        "dataPublicacao": "2026-11-10",
                    }
                ]
            )
        elif params["lista"] == "Reuniões do Copom":
            data = [
                {
                    "evento": "Reunião do Copom",
                    "dataEvento": timestamp,
                    "fimEvento": None,
                }
                for timestamp in (
                    "2026-12-08T03:00:00Z",
                    "2026-12-09T03:00:00Z",
                    "2027-10-26T03:00:00Z",
                    "2027-10-27T03:00:00Z",
                )
            ]
        else:
            data = [
                {"evento": "Ata da Reunião do Copom", "dataEvento": day}
                for day in ("2026-12-15T11:00:00Z", "2027-11-03T11:00:00Z")
            ]
        result = mocker.MagicMock()
        result.__enter__.return_value = result
        result.content = json.dumps({"conteudo": data}).encode()
        result.url = url
        return result

    mocker.patch("lastro_ai.core.copom_feed.requests.get", side_effect=get)
    raw, interim, processed = (
        tmp_path / name for name in ("raw", "interim", "processed")
    )
    feed = CopomFeed(raw, interim, processed, extract_release)
    assert feed.refresh()
    meetings = {item.decision_date: item for item in feed.meetings()}
    december = meetings["2026-12-09"]
    assert december.number == 283
    assert december.first_day == "2026-12-08"
    assert december.minutes is None
    assert december.statement is not None
    assert december.minutes_expected_at == "2026-12-15T08:00:00-03:00"
    assert meetings["2027-10-27"].number is None
    assert (
        meetings["2027-10-27"].minutes_expected_at
        == "2027-11-03T08:00:00-03:00"
    )
    statement_copy = feed.document(december.statement)
    assert statement_copy is not None
    assert statement_copy.statement_text == "Há inflação persistente."
    assert statement_copy.url == (
        "https://www.bcb.gov.br/controleinflacao/comunicadoscopom/21352"
    )
    document_path = (
        processed / "comunicados" / "2026" / "283-2026-12-09-2026-12-09.json"
    )
    legacy = json.loads(document_path.read_bytes())
    legacy.pop("statement_text")
    document_path.write_text(json.dumps(legacy), encoding="utf-8")
    assert feed.document(december.statement) == statement_copy
    assert json.loads(document_path.read_bytes())["statement_text"] == (
        "Há inflação persistente."
    )

    offline = True
    assert not feed.refresh()
    updated = next(item for item in feed.meetings() if item.number == 283)
    assert updated.statement == december.statement
    assert feed.document(december.statement, refresh=True) == statement_copy
    assert updated.minutes is not None
    assert updated.minutes.published_on == "2026-12-15"
    assert feed.document(updated.minutes) is not None
    assert any(raw.rglob("source.json"))
    assert any(interim.rglob("comunicados.json"))


def test_parser_uses_official_periods_and_policy_sections() -> None:
    """Read inflation projections and guidance from their official sections."""
    html = """
        <h3>A) Cenário</h3><p>1. Revisão para a próxima reunião externa.</p>
        <p>2. Entre os riscos de alta, destaca-se o câmbio.</p>
        <h3>D) Decisão de política monetária</h3>
        <p>3. O Comitê seguirá acompanhando os indicadores.</p>
        <table><tr><th>Índice de preços</th><th>2027</th>
        <th>2º trimestre de 2028</th></tr>
        <tr><td>IPCA</td><td>4,2</td><td>3,6</td></tr></table>
    """
    release = extract_release("ata", html, "https://www.bcb.gov.br/")
    assert release.projections == (
        Projection("IPCA", 2027, None, "4.2"),
        Projection("IPCA", 2028, 2, "3.6"),
    )
    assert release.risks == (
        "2. Entre os riscos de alta, destaca-se o câmbio.",
    )
    assert release.guidance == (
        "3. O Comitê seguirá acompanhando os indicadores.",
    )


def test_meeting_link_survives_the_publication_of_the_statement(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    """Keep a date link valid and compare only matching document horizons.

    Args:
        tmp_path: An empty published corpus, independent of the official feed.
        mocker: Published catalog and document adapters.
    """
    mocker.patch.object(Cfg, "VECTOR_STORE_DIR", tmp_path / "documents")
    mocker.patch.object(Cfg, "SELIC_HISTORY_DIR", tmp_path / "selic")
    clock = mocker.patch(
        "lastro_ai.web.copom_meeting.datetime", wraps=datetime
    )
    clock.now.return_value = datetime.fromisoformat(
        "2026-12-14T10:00:00-03:00"
    )
    prev_ref = ReleaseRef(
        "comunicado", 282, "2026-11-04", "2026-11-04", "Copom"
    )
    current_ref = ReleaseRef(
        "comunicado", 283, "2026-12-09", "2026-12-09", "Copom"
    )
    previous = Meeting("2026-11-04", 282, statement=prev_ref)
    scheduled = Meeting(
        "2026-12-09",
        first_day="2026-12-08",
        minutes_expected_at="2026-12-15T08:00:00-03:00",
    )
    catalog = mocker.patch.object(
        bootstrap, "dashboard_meetings", return_value=(previous, scheduled)
    )
    read = mocker.patch.object(bootstrap, "dashboard_release")
    app = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    app.query_params["reuniao"] = [scheduled.decision_date]
    app.run()
    assert not app.exception
    assert app.selectbox(key="reuniao").value == "2026-12-09"
    assert any("15/12/2026 às 08:00" in item.value for item in app.caption)
    read.assert_not_called()

    catalog.return_value = (
        previous,
        replace(scheduled, number=283, statement=current_ref),
    )
    documents: dict[ReleaseRef, Release | None] = {
        current_ref: Release(
            "https://www.bcb.gov.br/",
            (
                Projection("IPCA", 2028, 2, "3.6"),
                Projection("IPCA", 2028, 3, "3.4"),
            ),
            risks=("1. Riscos de alta incluem câmbio.",),
            statement_text="Inflação persistente e arrefecimento da demanda.",
        ),
        prev_ref: Release(
            "https://www.bcb.gov.br/",
            (
                Projection("IPCA", 2028, 2, "3.5"),
                Projection("IPCA", 2028, None, "3.8"),
            ),
            risks=("9. Riscos de alta incluem petróleo.",),
            statement_text="Há queda da inflação.",
        ),
    }
    read.side_effect = documents.__getitem__
    app.run()
    assert not app.exception
    assert app.selectbox(key="reuniao").value == 283
    assert app.query_params["reuniao"] == ["2026-12-09"]
    warning = app.warning[0].value
    assert "Ata da 283ª reunião aguardando divulgação" in warning
    assert "08/12/2026 a 09/12/2026" in warning
    assert "15/12/2026 às 08:00" in warning
    assert {call.args[0] for call in read.call_args_list} == {
        current_ref,
        prev_ref,
    }
    language = next(tab for tab in app.tabs if tab.label == "Linguagem")
    current_tone, previous_tone = language.metric
    assert current_tone.value == "+0,333"
    assert any(
        "+1,333** em relação ao comunicado anterior" in item.value
        for item in language.markdown
    )
    assert previous_tone.value == "-1,000"
    assert any("Hawkish" in item.value for item in language.markdown)
    assert any("Dovish" in item.value for item in language.markdown)
    delta = app.table[0].value.set_index("Horizonte")["Variação"]
    assert delta.to_dict() == {
        "2º tri 2028": "+0,1 p.p.",
        "3º tri 2028": "—",
        "2028": "—",
    }
    html = [item.proto.body for item in app.get("html")]
    assert (
        "<p>9. Riscos de alta incluem <strong>petróleo.</strong></p>" in html
    )
    assert "<p>1. Riscos de alta incluem <strong>câmbio.</strong></p>" in html

    documents[prev_ref] = None
    app.run()
    assert not app.exception
    language = next(tab for tab in app.tabs if tab.label == "Linguagem")
    assert language.metric[0].value == "+0,333"
    assert not language.metric[0].delta
    documents[prev_ref] = Release("https://www.bcb.gov.br/")

    app.selectbox(key="reuniao").select(282).run()
    assert not app.exception
    assert app.selectbox(key="reuniao").value == 282
    assert app.query_params["reuniao"] == ["282"]

    clock.now.return_value = datetime.fromisoformat(
        "2026-12-15T08:01:00-03:00"
    )
    app.run()
    assert "ainda não consta no catálogo" in app.warning[0].value

    minutes = ReleaseRef("ata", 283, "2026-12-09", "2026-12-15", "Ata")
    catalog.return_value = (
        previous,
        replace(scheduled, number=283, statement=current_ref, minutes=minutes),
    )
    app.run()
    assert not app.exception
    assert not app.warning
    status = app.success[0].value
    assert "Ata da 283ª reunião publicada" in status
    assert "escore da ata ainda não está disponível" in status
    assert "www.bcb.gov.br/publicacoes/atascopom/09122026" in status
