"""The README says what the results say."""
import re

from tailrisk import paper, race, web
from tailrisk.pipeline import root

TEXT = (root() / "README.md").read_text(encoding="utf-8")
FLAT = re.sub(r"\s+", " ", TEXT)


def test_table_of_proofs():
    s, rows = web.summary(), [line for line in TEXT.splitlines() if line.startswith("|")]
    for model, name in web.NAMES.items():
        row = next(r for r in rows if r.strip("| *").startswith(name))
        assert [int(v) for v in row.split("|")[2:6]] == [int(s.proofs[who, model]) for who in web.INSPECTORS], name


def test_numbers_in_the_text():
    n = {k: str(v).replace("\\", "") for k, v in (paper.limit_numbers() | paper.lab_numbers() | paper.world_numbers()
                                                 | paper.room_numbers() | paper.india_numbers()).items()}
    for say in (f"at least {n['CountTwo']} years on average", f"has a {n['RedTwo']} chance of noticing",
                f"gather {n['LabHs']} of all the evidence", f"{n['Markets']} markets, 1990 to 2026, {n['MarketYears']}",
                f"wrong once every {n['HsAi']} market-years. The red zone needs {n['HsRed']}",
                f"needs {n['RoomAi']} market-years, against the best conventional model {n['GjrAi']}",
                f"limit averages {n['RoomLimit']}, against {n['GjrLimit']}. Raised to the same average",
                f"wrong {n['RaisedProofs']} times by the AI and {n['RaisedVolProofs']} times by the inspector",
                f"For the room it is {n['RoomProofs']} and {n['RoomVolProofs']} times",
                f"conventional model: {n['FourProofs']} proofs instead of {n['RoomProofs']}",
                f"wrong on {n['IndiaCaught']} of 8", f"they were {n['Shrink']} times as large",
                f"expected {n['GjrExpected']} nats of evidence a year and got {n['GjrGot']}"):
        assert say in FLAT, say
    assert float(n["RightProofs"]) < 2 and web.second("verdicts.csv")["supported"].all()


def test_checks_added_after_the_test():
    """They use the same days as the test, and the protocol shows the same numbers."""
    t, s = web.second("afterwards.csv").set_index("model"), web.summary()
    for m in ("GJR-FHS", "Exchange"):
        assert [t[who][m] for who in race.INSPECTORS] == [s.proofs[who, m] for who in race.INSPECTORS]
    assert abs(t.var99["GJR-FHS raised"] / t.var99["Exchange"] - 1) < 1e-9
    protocol = (root() / "docs" / "protocol_2.md").read_text(encoding="utf-8")
    for r in t.itertuples():
        assert f"| {r.AI} | {r.volatility} | {r.var99:.2%} | −{-r.fz:.3f} |" in protocol, r.Index


def test_every_file_it_mentions_exists():
    for name in re.findall(r"`([a-z_]+\.py)`", TEXT):
        assert list(root().glob(f"src/tailrisk/{name}")) or (root() / "tests" / name).exists(), name
    for link in re.findall(r"\]\((docs/[^)]+)\)", TEXT):
        assert (root() / link).exists(), link


def test_the_room_has_five_members():
    assert len(race.MEMBERS) == 5
