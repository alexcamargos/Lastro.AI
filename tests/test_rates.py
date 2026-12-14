"""Check publication dates in the official Copom rate history."""

import hashlib
import json

import requests

from lastro_ai.core import rates


def test_refresh_history_keeps_official_minutes_dates_on_catalog_failure(
    tmp_path, mocker
):
    """Associate dates with the exact decision and preserve archived metadata.

    Args:
        tmp_path: Isolated data directories.
        mocker: Replacement for both official endpoints.
    """
    raw = tmp_path / "raw"
    interim = tmp_path / "interim"
    processed = tmp_path / "processed"
    history = requests.Response()
    history.status_code = 200
    history._content = json.dumps(
        {
            "conteudo": [
                {
                    "NumeroReuniaoCopom": 282,
                    "DataReuniaoCopom": "2026-11-04T03:00:00Z",
                    "MetaSelic": 13.75,
                },
                {
                    "NumeroReuniaoCopom": 283,
                    "DataReuniaoCopom": "2026-12-09T03:00:00Z",
                    "MetaSelic": 13.75,
                },
            ]
        }
    ).encode("utf-8")
    catalog = requests.Response()
    catalog.status_code = 200
    catalog._content = json.dumps(
        {
            "conteudo": [
                {
                    "nroReuniao": "282",
                    "dataReferencia": "2026-11-04",
                    "dataPublicacao": "2026-11-10",
                },
                {
                    "nroReuniao": "283",
                    "dataReferencia": "2026-12-08",
                    "dataPublicacao": "2026-12-15",
                },
            ]
        }
    ).encode("utf-8")
    get = mocker.patch.object(
        rates.requests, "get", side_effect=[history, catalog]
    )

    assert rates.refresh_history(raw, interim, processed) == 2
    version = rates.history_path(processed)
    assert version is not None
    entries = rates.read_history(version)
    assert entries[0]["publication_date"] == "2026-11-10"
    assert "publication_date" not in entries[1]
    digest = hashlib.sha256(catalog.content).hexdigest()
    archive = raw / "bcb" / "copom" / "atas" / digest
    assert (archive / "response.json").read_bytes() == catalog.content

    get.side_effect = [history, requests.Timeout("Catálogo indisponível")]
    assert rates.refresh_history(raw, interim, processed) == 2
    assert rates.history_path(processed) == version
