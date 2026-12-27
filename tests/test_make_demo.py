"""The demo page: sessions rebuilt from the per-call arrays, no typed numbers, always current."""

import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_demo  # noqa: E402


def replay_doc(prompts, prefills, warm, cells):
    n = len(prompts)
    per_call = {
        "prompt": prompts,
        "prefill": prefills,
        "ttft_on_s": [0.1] * n,
        "ttft_off_s": [0.5] * n,
        "warmup": warm,
    }
    return {
        "sets": {"timing": {"sessions": 3, "calls_per_cell": cells}},
        "engines": {"mlx": {"timing": {"per_call": per_call}}},
    }


def test_sessions_split_where_the_prompt_gets_shorter_and_take_their_cell():
    doc = replay_doc(
        [10, 20, 30, 12, 25, 5, 9],
        [10, 10, 10, 12, 13, 5, 4],
        [False] * 3 + [False] * 2 + [True] * 2,
        {"d/agent-a/20260101_m1": 3, "d/agent-b/m2": 4},
    )
    runs = make_demo.sessions(doc)
    assert [len(r["calls"]) for r in runs] == [3, 2, 2]
    assert [(r["harness"], r["model"]) for r in runs] == [
        ("agent-a", "m1"),
        ("agent-b", "m2"),
        ("agent-b", "m2"),
    ]
    assert [r["warmup"] for r in runs] == [False, False, True]
    assert runs[0]["calls"][1] == [20, 10, 0.1, 0.5]


def test_sessions_refuse_counts_that_do_not_fit_the_cells():
    args = ([10, 20, 5, 9, 4], [10, 10, 5, 4, 4], [False] * 5)
    for cells in ({"d/a/x": 3, "d/b/y": 2}, {"d/a/x": 6, "d/b/y": 1}, {"d/a/x": 2, "d/b/y": 2}):
        with pytest.raises(ValueError, match="cells"):
            make_demo.sessions(replay_doc(*args, cells))
    with pytest.raises(ValueError, match="sessions"):
        make_demo.sessions(replay_doc([10, 20, 30], [10] * 3, [False] * 3, {"d/a/x": 3}))


def test_runs_keep_every_timed_call_and_the_page_opens_on_the_longest():
    e7 = json.loads((ROOT / "results/main/e7_replay.json").read_text())
    data = make_demo.page_data(ROOT)
    assert sum(len(r["calls"]) for r in data["runs"]) == e7["engines"]["mlx"]["timing"]["calls"]
    lengths = [len(r["calls"]) for r in data["runs"]]
    assert lengths[0] == max(lengths)
    assert all(c[1] <= c[0] for r in data["runs"] for c in r["calls"])


def test_typed_numbers_are_found_in_text_and_in_script_strings():
    page = '<p class="w3">{{a1}} and more</p><style>p{top:1px}</style><script>f(2,"x")</script>'
    assert make_demo.typed_numbers(page) == []
    assert make_demo.typed_numbers("<p>99.2% served</p>") == ["99.2"]
    assert make_demo.typed_numbers('<script>t("12 calls")</script>') == ["12"]
    assert make_demo.typed_numbers((ROOT / "demo/template.html").read_text()) == []


def test_render_refuses_a_missing_or_unused_fact():
    assert make_demo.render("<p>{{a}}</p>", {"a": "1"}) == "<p>1</p>"
    with pytest.raises(ValueError, match="b"):
        make_demo.render("<p>{{a}}{{b}}</p>", {"a": "1"})
    with pytest.raises(ValueError, match="c"):
        make_demo.render("<p>{{a}}</p>", {"a": "1", "c": "2"})


def test_committed_page_and_hook_are_current_and_the_check_sees_a_changed_number(tmp_path):
    assert make_demo.main(["--check"]) == 0
    for d in ("results", "paper", "demo"):
        shutil.copytree(ROOT / d, tmp_path / d)
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    check = ["--check", "--repo", str(tmp_path)]
    assert make_demo.main(check) == 0
    share = make_demo.facts(ROOT)["explicit_share"]
    for name in ("demo/index.html", "README.md"):
        good = (tmp_path / name).read_text()
        assert share in good
        (tmp_path / name).write_text(good.replace(share, "99.9%", 1))
        assert make_demo.main(check) == 1
        (tmp_path / name).write_text(good)


def test_follow_ups_have_their_own_section_below_the_verdicts():
    page = (ROOT / "demo/index.html").read_text()
    registered, follow = page.split("<h2>Two follow-ups</h2>")
    verdicts = registered.split("<h2>What held up</h2>")[1]
    assert verdicts.count("<li>") == 5 and "ollow-up" not in verdicts
    follow = follow.split("</section>")[0]
    assert follow.count("<li>") == 2
    h1, timing = (
        json.loads((ROOT / "results/main" / f"{n}.json").read_text())
        for n in ("followup_h1", "e7_followup_timing")
    )
    assert f"<strong>{h1['outcome']}</strong>" in follow
    elision = next(c["paired"] for c in h1["cells"] if c["role"] == "h1a")
    fits = [e["timing"]["fits"]["cache_on"]["prefill"] for e in timing["engines"].values()]
    for number in (
        f"{elision['U_ratio']:.2f} times",
        f"{elision['cost_ratio']['0.1']:.3f} times",
        *(f"{f['r2_heldout']:.3f} on" for f in fits),
    ):
        assert number in follow
    # The page says that neither follow-up met its criterion.
    assert not (h1["h1a"]["U_clause"] and h1["h1a"]["cost_clause"])
    assert timing["criterion_met"] is False


def test_page_loads_nothing():
    page = (ROOT / "demo/index.html").read_text()
    urls = re.findall(r"(?:src|href)=[\"']?([^\"' >]+)", page) + re.findall(r"url\(([^)]+)", page)
    assert all(u.startswith("data:") for u in urls), urls
    assert not re.search(r"https?://(?!www\.w3\.org/)", page)
    assert not re.search(r"\b(fetch|XMLHttpRequest|sendBeacon|WebSocket|import)\s*\(", page)


def test_readme_opens_with_name_hook_and_hero():
    head = (ROOT / "README.md").read_text().split("\n## ")[0]
    order = [head.index(s) for s in ("demo/logo.svg", "generated: hook", "demo/hero.gif")]
    assert order == sorted(order) and order[0] < 40
    hero = (ROOT / "demo/hero.gif").read_bytes()
    assert hero[:6] == b"GIF89a" and len(hero) < 1_000_000
