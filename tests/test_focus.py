"""Verify Focus's archival and atomic publication of official responses."""

import hashlib
import json
from datetime import date

import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from lastro_ai import bootstrap
from lastro_ai import config as Cfg
from lastro_ai.api.copom import Meeting
from lastro_ai.core import focus
from lastro_ai.core.ingestion import known_sources


def test_refresh_focus_preserves_published_version_on_failure(
    tmp_path, mocker
):
    """Keep the last complete version when a later year fails to load.

    Args:
        tmp_path: Isolated data root.
        mocker: Replacement for the Focus HTTP request.
    """
    raw = tmp_path / "raw"
    interim = tmp_path / "interim"
    processed = tmp_path / "processed"
    payload = {
        "value": [
            {
                "Indicador": "Câmbio",
                "Data": "2025-11-04",
                "DataReferencia": "2026",
                "Mediana": 5.25,
            }
        ]
    }
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(payload).encode("utf-8")
    meeting_response = requests.Response()
    meeting_response.status_code = 200
    meeting_response._content = json.dumps(
        {
            "value": [
                {
                    "Indicador": "Selic",
                    "Data": "2025-11-04",
                    "Reuniao": "R8/2025",
                    "Mediana": 15.0,
                    "DesvioPadrao": 0.2351,
                    "numeroRespondentes": 109,
                }
            ]
        }
    ).encode("utf-8")
    edition = {"DataReferencia": "2025-11-07T03:00:00Z"}
    archive_index = requests.Response()
    archive_index.status_code = 200
    archive_index._content = json.dumps({"conteudo": [edition]}).encode()
    archive_release = requests.Response()
    archive_release.status_code = 200
    archive_release._content = json.dumps(
        {"conteudo": [{**edition, "data": "2025-11-10T11:25:00Z"}]}
    ).encode()
    http = mocker.patch.object(
        focus.requests,
        "get",
        side_effect=[
            response,
            meeting_response,
            archive_index,
            archive_release,
        ],
    )

    assert focus.refresh_focus(raw, interim, processed, 2025, 2025) == 2
    original = focus.focus_path(processed)
    archive = raw / "bcb" / "focus" / "ExpectativasMercadoAnuais" / "2025"
    digest = hashlib.sha256(response.content).hexdigest()
    assert (
        archive / digest / "response.json"
    ).read_bytes() == response.content
    assert "%20" in http.call_args_list[0].args[0]
    assert "ExpectativasMercadoSelic" in http.call_args_list[1].args[0]
    assert original is not None
    data = focus.read_focus(original)
    assert data.loc[data["target_year"] == 2026, "median"].item() == 5.25
    selected = data.loc[data["target_meeting"] == "R8/2025"].iloc[0]
    assert selected["median"] == 15
    assert selected["stddev"] == 0.2351
    assert selected["respondents"] == 109
    assert selected["published_on"] == pd.Timestamp("2025-11-10")
    assert "DesvioPadrao" in http.call_args_list[1].args[0]
    assert "numeroRespondentes" in http.call_args_list[1].args[0]
    assert "IdentificadorUrl" in http.call_args_list[3].args[0]
    assert known_sources(raw) == []

    http.side_effect = [response, requests.Timeout("Focus indisponível")]
    with pytest.raises(requests.Timeout):
        focus.refresh_focus(raw, interim, processed, 2025, 2025)
    assert focus.focus_path(processed) == original


def test_focus_windows_exclude_decision_day_and_keep_missing_revisions():
    """Use at most one collection per window and keep target years distinct."""
    cutoff = pd.Timestamp("2026-12-09")
    data = pd.DataFrame(
        [
            ("IPCA", -21, 2027, None, 4.9),
            ("IPCA", -15, 2027, None, 4.0),
            ("IPCA", -14, 2027, None, 4.1),
            ("IPCA", -1, 2027, None, 4.2),
            ("IPCA", 0, 2027, None, 10.0),
            ("IPCA", 4, 2027, None, 4.3),
            ("IPCA", 8, 2027, None, 4.4),
            ("IPCA", 15, 2027, None, 4.5),
            ("IPCA", 1, 2028, None, 3.8),
            ("Selic", -8, None, "R8/2026", 13.75),
            ("Selic", 0, None, "R8/2026", 13.75),
            ("Selic", -1, None, "R1/2027", 13.50),
            ("Selic", 6, None, "R1/2027", 13.75),
            ("Selic", 6, None, "R2/2027", 13.25),
        ],
        columns=[
            "indicator",
            "day",
            "target_year",
            "target_meeting",
            "median",
        ],
    )
    data["observation"] = cutoff + pd.to_timedelta(data["day"], unit="D")

    codes = focus.meeting_focus_codes(data, cutoff)
    assert codes == ("R8/2026", "R1/2027")
    windows = focus.focus_windows(data, cutoff, codes)
    ipca = windows.loc[windows["target_year"] == 2027].set_index("window")
    assert ipca["day"].to_dict() == {-14: -14, -1: -1, 7: 4, 14: 8}
    assert ipca.loc[14, "revision"] == 0.2
    assert windows.loc[windows["target_year"] == 2028, "revision"].isna().all()
    following = windows.loc[windows["target_meeting"] == "R1/2027"]
    assert following.loc[following["window"] == 7, "revision"].item() == 0.25
    assert "R2/2027" not in windows["target_meeting"].to_list()
    assert focus.meeting_focus_codes(data[data["day"] <= 0], cutoff) == (
        None,
        None,
    )


def test_focus_uses_publication_even_when_the_collection_precedes_decision():
    """Keep reports published after the decision out of its baseline."""
    data = pd.DataFrame(
        [
            ("Selic", "2025-10-31", "2025-11-03", None, "R7/2025", 14.75),
            ("Selic", "2025-11-04", "2025-11-10", None, "R7/2025", 20.0),
            ("IPCA", "2025-10-31", "2025-11-03", 2026, None, 4.25),
            ("IPCA", "2025-11-04", "2025-11-10", 2026, None, 10.0),
        ],
        columns=[
            "indicator",
            "observation",
            "published_on",
            "target_year",
            "target_meeting",
            "median",
        ],
    )
    data["observation"] = pd.to_datetime(data["observation"])
    data["published_on"] = pd.to_datetime(data["published_on"])
    cutoff = pd.Timestamp("2025-11-05")
    observed = focus.focus_windows(data, cutoff, ("R7/2025", None))
    before = observed.loc[observed["window"] == -1].set_index("indicator")
    assert before["median"].to_dict() == {"IPCA": 4.25, "Selic": 14.75}
    assert set(observed.loc[observed["window"] == 7, "median"]) == {10.0, 20.0}
    assert focus.compare_focus(data, cutoff)["median"].item() == 4.25


def test_focus_tab_reconstructs_the_expected_selic_without_indexed_minutes(
    mocker,
):
    """Filter dated meeting statistics before the official minutes arrive.

    Args:
        mocker: Replacements for the publications and corpus adapters.
    """
    days = (
        "2025-01-29",
        "2025-03-19",
        "2025-05-07",
        "2025-06-18",
        "2025-07-30",
        "2025-09-17",
        "2025-11-05",
        "2025-12-10",
    )
    meetings = tuple(Meeting(day, first_day=day) for day in days)
    data = pd.DataFrame(
        [
            (
                "Selic",
                "2025-10-24",
                "2025-10-27",
                None,
                "R7/2025",
                14.5,
                0.25,
                91,
            ),
            (
                "Selic",
                "2025-10-31",
                "2025-11-03",
                None,
                "R7/2025",
                14.75,
                0.2351,
                109,
            ),
            (
                "Selic",
                "2025-11-04",
                "2025-11-10",
                None,
                "R7/2025",
                20.0,
                1.0,
                120,
            ),
            (
                "Selic",
                "2025-10-31",
                "2025-11-03",
                None,
                "R8/2025",
                14.0,
                0.36,
                100,
            ),
            (
                "Selic",
                "2025-11-06",
                "2025-11-10",
                None,
                "R8/2025",
                13.75,
                0.4,
                99,
            ),
        ],
        columns=[
            "indicator",
            "observation",
            "published_on",
            "target_year",
            "target_meeting",
            "median",
            "stddev",
            "respondents",
        ],
    )
    mocker.patch.object(bootstrap, "dashboard_meetings", return_value=meetings)
    mocker.patch.object(
        bootstrap, "dashboard_versions", return_value=("", "", b"")
    )
    mocker.patch.object(bootstrap, "dashboard_data", return_value=([], [], []))
    mocker.patch.object(
        bootstrap, "dashboard_focus_version", return_value="focus"
    )
    mocker.patch.object(bootstrap, "dashboard_focus", return_value=data)
    mocker.patch.object(
        bootstrap, "dashboard_meeting_rate", return_value=(15.0, 0.0)
    )
    app = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    app.query_params["reuniao"] = ["2025-11-05"]
    app.run()
    assert not app.exception
    assert app.date_input[0].value == date(2025, 11, 4)
    assert app.tabs[1].label == "Focus"
    stats = app.tabs[1].table[0].value.iloc[0]
    assert stats["Mediana"] == "14,75 % a.a."
    assert stats["Desvio-padrão"] == "0,2351 p.p."
    assert stats["Respondentes"] == "109"
    assert stats["Publicação"] == "03/11/2025"
    assert not any(item.label == "Meta Selic decidida" for item in app.metric)

    app.date_input[0].set_value(date(2025, 11, 1)).run()
    assert not app.exception
    assert app.tabs[1].table[0].value.iloc[0]["Respondentes"] == "91"

    app.date_input[0].set_value(date(2025, 11, 10)).run()
    assert not app.exception
    assert app.tabs[1].table[0].value.iloc[0]["Mediana"] == "14,75 % a.a."
    assert any(item.label == "Meta Selic decidida" for item in app.metric)
    assert (
        "13,75 % a.a. · 10/11"
        in app.tabs[1].dataframe[0].value.iloc[1]["+1 semana"]
    )
