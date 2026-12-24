"""The paper says what the results say."""
import re
import shutil
import subprocess

import numpy as np
import pytest

from tailrisk import bets, paper
from tailrisk.pipeline import root

DOC = root() / "docs" / "paper"


def test_numbers_are_up_to_date():
    assert (DOC / "numbers.tex").read_text() == paper.commands(), "run `tailrisk paper`"


def test_every_number_is_used_and_none_is_missing():
    text = (DOC / "paper.tex").read_text()
    given = set(re.findall(r"^\\newcommand\{\\(\w+)\}", paper.commands(), re.M))
    used = {k for k in given if re.search(rf"\\{k}(?![A-Za-z])", text)}
    assert used == given


def test_the_pdf_was_built_from_these_numbers():
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed")
    text = subprocess.run(["pdftotext", str(DOC / "paper.pdf"), "-"], capture_output=True, text=True).stdout
    text = re.sub(r"\s+", " ", text)
    n = paper.world_numbers() | paper.room_numbers()
    for say in (f"wrong {n['HsAiProofs']} times", f"zone needs {n['HsRed']}", f"{n['RoomProofs']} proofs instead of",
                f"once every {n['RoomAi']} market-years"):
        assert say in text, say


def test_the_best_one_year_test_obeys_the_speed_limit():
    """Proposition 2 with n = 250: days times evidence is at least kl(chance of being caught, 5%)."""
    for q in np.linspace(.011, .05, 40):
        caught = paper.best_chance(q)
        assert paper.red_zone(q) < caught < 1
        assert 250 * bets.kl(q) >= bets.kl(caught, .05)


def test_best_one_year_test_has_the_right_level():
    assert abs(paper.best_chance(.01) - .05) < 1e-9
