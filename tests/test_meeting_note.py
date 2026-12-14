"""Verify the PDF and CSV exports against one pinned meeting snapshot."""

import csv
from datetime import date
from io import BytesIO, StringIO

import pandas as pd
import pdfplumber
from pytest_mock import MockerFixture

from lastro_ai import bootstrap
from lastro_ai.api.copom import Meeting, Projection, Release, ReleaseRef


def test_notes_share_cutoff_comparison_and_official_urls(
    mocker: MockerFixture,
) -> None:
    """Export one page, matching horizons and only Focus already published.

    Args:
        mocker: Official publication reader for the selected test editions.
    """
    prior_ref = ReleaseRef(
        "comunicado",
        282,
        "2026-11-04",
        "2026-11-04",
        "Copom mantém a taxa Selic em 13,75% a.a.",
    )
    current_ref = ReleaseRef(
        "comunicado",
        283,
        "2026-12-09",
        "2026-12-09",
        "Copom mantém a taxa Selic em 13,75% a.a.",
    )
    prior = Meeting(
        prior_ref.decision_date, prior_ref.number, statement=prior_ref
    )
    current = Meeting(
        current_ref.decision_date, current_ref.number, statement=current_ref
    )
    base = (
        "https://www.bcb.gov.br/api/servico/sitebcb/copom/comunicados_detalhes"
    )
    older = Release(
        f"{base}?nro_reuniao=282",
        (Projection("IPCA", 2028, 2, "3.5"),),
        ("Entre os riscos de alta, destacou-se o petróleo.",),
        ("O Comitê seguirá acompanhando os indicadores.",),
    )
    newest = Release(
        f"{base}?nro_reuniao=283",
        (
            Projection("IPCA", 2028, 2, "3.6"),
            Projection("IPCA", 2028, 3, "3.2"),
        ),
        ("Entre os riscos de alta, destacou-se o câmbio.",),
        older.guidance,
    )
    mocker.patch.object(
        bootstrap,
        "dashboard_release",
        side_effect={
            prior_ref: older,
            current_ref: newest,
        }.__getitem__,
    )
    before = pd.DataFrame(
        [
            (
                "Selic",
                "R8/2026",
                13.75,
                0.0209,
                142,
                "2026-12-04",
                "2026-12-07",
            ),
            ("Selic", "R1/2027", 77.0, 1.0, 99, "2026-12-09", "2026-12-14"),
        ],
        columns=[
            "indicator",
            "target_meeting",
            "median",
            "stddev",
            "respondents",
            "observation",
            "published_on",
        ],
    )
    before["observation"] = pd.to_datetime(before["observation"])
    before["published_on"] = pd.to_datetime(before["published_on"])
    pdf, table = bootstrap.dashboard_note(
        current,
        prior,
        (None, None),
        None,
        date(2026, 12, 8),
        (before, pd.DataFrame(), pd.DataFrame()),
    )

    rows = list(csv.DictReader(StringIO(table.decode("utf-8-sig"))))
    assert {row["corte_focus"] for row in rows} == {"2026-12-08"}
    decision = next(row for row in rows if row["secao"] == "Decisão")
    assert decision["valor_anterior"] == decision["valor_atual"] == "13.75"
    revisions = {
        row["horizonte"]: row["variacao"]
        for row in rows
        if row["secao"] == "Projeções do Copom"
    }
    assert revisions == {"2º tri 2028": "0.1", "3º tri 2028": ""}
    focus_rows = [row for row in rows if row["secao"] == "Focus por reunião"]
    assert [row["respondentes"] for row in focus_rows] == ["142"]
    assert focus_rows[0]["publicacao"] == "2026-12-07"
    changed = next(
        row for row in rows if row["indicador"] == "Balanço de riscos"
    )
    assert changed["fonte_anterior"] == older.url
    assert changed["fonte_atual"] == newest.url
    assert "câmbio" in changed["texto_atual"]

    with pdfplumber.open(BytesIO(pdf)) as file:
        assert len(file.pages) == 1
        page = file.pages[0]
        text = page.extract_text()
        assert "Nota da 283ª reunião do Copom" in text
        assert "Publicações até 08/12/2026" in text
        assert "0,0209" in text and "142" in text and "77,00" not in text
        assert "2º tri 2028" in text and "+0,1" in text
        assert "petróleo" in text and "câmbio" in text
        assert {older.url, newest.url} <= {
            link["uri"] for link in page.hyperlinks
        }


def test_scheduled_meeting_exports_with_explicit_gaps() -> None:
    """Produce usable files when the decision and Focus are unavailable."""
    meeting = Meeting("2027-01-27", first_day="2027-01-26")
    empty = pd.DataFrame()
    pdf, table = bootstrap.dashboard_note(
        meeting, None, (None, None), None, None, (empty, empty, empty)
    )
    with pdfplumber.open(BytesIO(pdf)) as file:
        assert len(file.pages) == 1
        text = file.pages[0].extract_text()
        assert "Decisão oficial indisponível" in text
        assert "Datas de divulgação indisponíveis" in text
    assert "Calendário oficial do Copom" in table.decode("utf-8-sig")
