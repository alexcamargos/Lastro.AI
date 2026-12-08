"""Regression tests for Streamlit's generation-aware cache."""

from streamlit.testing.v1 import AppTest

from lastro_ai import bootstrap
from lastro_ai import config as Cfg


def test_dashboard_refresh_and_publication_are_visible(mocker):
    """Read a new published version and honor repeated reloads.

    Args:
        mocker: Patches for the dashboard data adapters.
    """
    versions = mocker.patch.object(
        bootstrap, "dashboard_versions", return_value=("one", "rates")
    )
    load = mocker.patch.object(
        bootstrap, "dashboard_data", return_value=([], [], [])
    )
    app = AppTest.from_file(str(Cfg.STREAMLIT_APP_PATH), default_timeout=25)
    app.run()
    versions.return_value = ("two", "rates")
    app.run()
    app.button[0].click().run()
    app.button[0].click().run()
    assert not app.exception
    assert [call.args[0] for call in load.call_args_list] == [
        ("one", "rates"),
        ("two", "rates"),
        ("two", "rates"),
        ("two", "rates"),
    ]
