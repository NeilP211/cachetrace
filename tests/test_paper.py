"""The paper skeleton: notes name real claims, inputs exist, and there is no prose in it."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SECTIONS = sorted((PAPER / "sections").glob("*.tex"))


def test_claim_ids_in_the_notes_exist():
    ids = {c["id"] for c in yaml.safe_load((PAPER / "claims.yaml").read_text())["claims"]}
    named = set()
    for p in SECTIONS:
        named |= set(re.findall(r"\bH[1-5][a-c]?\.[A-Za-z0-9_.-]*[A-Za-z0-9]", p.read_text()))
    assert len(named) > 30
    assert named <= ids, sorted(named - ids)


def test_every_figure_and_table_is_included_and_exists():
    text = "\n".join(p.read_text() for p in SECTIONS)
    figs = set(re.findall(r"\\fig(?:\[[^\]]*\])?\{(\w+)\}", text))
    tabs = set(re.findall(r"\\tab\{(\w+)\}", text))
    assert figs == {p.stem for p in (ROOT / "results/main/fig").glob("*.pdf")}
    assert tabs == {p.stem for p in (PAPER / "tables").glob("*.tex")}


def test_follow_ups_have_their_own_section_and_no_other_uses_their_numbers():
    for p in SECTIONS:
        used = set(re.findall(r"\bH\d\.followup\.", p.read_text()))
        assert used == ({"H1.followup.", "H5.followup."} if p.stem == "followups" else set()), p
    text = (PAPER / "sections/followups.tex").read_text()
    assert len(re.findall(r"^\\prose\{", text, flags=re.M)) == 4


def test_sections_hold_only_commands_and_notes():
    for p in SECTIONS:
        for line in p.read_text().splitlines():
            assert not line or line[0] in "%\\", f"{p.name}: {line}"
    main = (PAPER / "main.tex").read_text()
    assert set(re.findall(r"\\input\{sections/(\w+)\}", main)) == {p.stem for p in SECTIONS}
