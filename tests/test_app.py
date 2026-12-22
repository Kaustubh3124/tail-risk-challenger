from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_dashboard_runs_and_reacts():
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
    assert not at.exception
    t0 = at.metric[0].value
    at.selectbox[1].set_value("GJR-FHS").run()
    assert not at.exception and at.metric[0].value != t0
