"""Verify Focus's archival and atomic publication of official responses."""

import hashlib
import json

import pytest
import requests

from lastro_ai.core import focus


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
    http = mocker.patch.object(focus.requests, "get", return_value=response)

    assert focus.refresh_focus(raw, interim, processed, 2025, 2025) == 1
    original = focus.focus_path(processed)
    archive = raw / "bcb" / "focus" / "2025"
    digest = hashlib.sha256(response.content).hexdigest()
    assert (
        archive / digest / "response.json"
    ).read_bytes() == response.content
    assert "%20" in http.call_args.args[0]
    assert original is not None
    assert focus.read_focus(original).iloc[0]["median"] == 5.25

    http.side_effect = [response, requests.Timeout("Focus indisponível")]
    with pytest.raises(requests.Timeout):
        focus.refresh_focus(raw, interim, processed, 2025, 2026)
    assert focus.focus_path(processed) == original
