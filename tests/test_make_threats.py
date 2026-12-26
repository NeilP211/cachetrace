import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_threats", ROOT / "tools" / "make_threats.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


def test_committed_threats_are_current():
    text = (ROOT / "paper" / "threats.md").read_text()
    assert text == mt.render(ROOT)
    assert "{" not in text
    for i in range(1, 19):
        assert f"- **V{i}. " in text


def test_census_r_is_percent_of_prompt_tokens_reused():
    cell = {"prompt_tokens": 200, "grid": {"best": {"0": [{"B": 16, "U": 90}, {"B": 1, "U": 50}]}}}
    assert mt.census_r(cell) == 75.0
