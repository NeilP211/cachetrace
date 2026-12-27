import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_threats", ROOT / "tools" / "make_threats.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


def test_committed_threats_are_current():
    text = (ROOT / "paper" / "threats.md").read_text()
    assert text == mt.render(ROOT)
    assert "{" not in text
    for i in range(1, 21):
        assert f"- **V{i}. " in text


def test_follow_up_threats_come_last_and_take_their_numbers_from_the_result_files():
    registered, follow = (ROOT / "paper" / "threats.md").read_text().split("\n## Follow-ups\n")
    assert "- **V18. " in registered and "- **V19. " not in registered
    follow = " ".join(follow.split())
    main = ROOT / "results" / "main"
    timing = json.loads((main / "e7_followup_timing.json").read_text())
    runs = [r["history"][-1]["machine"] for r in timing["runs"]]
    n = mt.numbers(ROOT)
    assert n["fu_runs"] == len(runs) == 12
    assert n["fu_runs_with_input"] == sum(m["input_during_run"] for m in runs)
    for e in ("mlx", "slipstream"):
        x = timing["engines"][e]
        old, new = x["registered"]["spread_median"], x["timing"]["spread"]
        for c in ("on", "off"):
            assert new[f"cache_{c}"]["median"] > old[f"cache_{c}"]  # what V20 says
        assert f"{old['cache_on']:.4f} to {new['cache_on']['median']:.4f}" in follow
    h1 = json.loads((main / "followup_h1.json").read_text())
    assert n["fu_coverage_min"] == min(v for c in h1["cells"] for v in c["coverage"].values())


def test_census_r_is_percent_of_prompt_tokens_reused():
    cell = {"prompt_tokens": 200, "grid": {"best": {"0": [{"B": 16, "U": 90}, {"B": 1, "U": 50}]}}}
    assert mt.census_r(cell) == 75.0
