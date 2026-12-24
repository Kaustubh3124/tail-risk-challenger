"""The hosted app starts and shows the page."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_app_shows_the_page():
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not at.exception
    frame = at.get("iframe")
    assert len(frame) == 1 and "Prove the bank" in frame[0].proto.srcdoc
