"""Append-only reconstruction, call matching and the E2 decomposition (oracle 6).

Token counts come from a fake prompt builder: a message whose content ends in ``|n`` is ``n``
tokens long and shares no token with any other message, so every common prefix is a whole
number of messages and the expected counts can be written down by hand.
"""

import random

import numpy as np
import pytest

from cachetrace import reconstruct
from cachetrace.experiments import e2_gap as e2
from cachetrace.schema import Call, Message, MessageTable, Trajectory


class FakePrompts:
    def __init__(self) -> None:
        self.ids: dict[str, int] = {}

    def message(self, m: Message) -> np.ndarray:
        k = self.ids.setdefault(m.sha, len(self.ids) + 1)
        n = int(m.content.rsplit("|", 1)[1])
        return np.arange(n, dtype=np.int32) + 1000 * k

    def calls(self, t: Trajectory) -> list[np.ndarray]:
        return [
            np.concatenate([self.message(t.msgs[i]) for i in c.input] or [np.zeros(0, np.int32)])
            for c in t.calls
        ]


def build(spec, calls, final=None, kind="published", flags=None):
    """``spec`` maps a name to (role, tokens); calls are (input names, output name or None)."""
    table = MessageTable()
    idx = {}
    for name, (role, n) in spec.items():
        idx[name] = table.add(Message.make(role, f"{name}|{n}"))
    out = [
        Call(k, [idx[x] for x in inp], None if o is None else idx[o])
        for k, (inp, o) in enumerate(calls)
    ]
    t = Trajectory(
        "traj-1",
        "sweagent" if kind == "published" else "exgentic_v2",
        "swe-agent" if kind == "published" else "claude_code",
        None,
        "swe-bench",
        "task-1",
        "m",
        "exact",
        table.msgs,
        out,
        None if final is None else [idx[x] for x in final],
        {"final_kind": kind, "entry": "E", **(flags or {})},
    )
    t.validate()
    return t


def measure(t):
    return e2.measure(t, FakePrompts(), "fake")


# ---------------------------------------------------------------- synthetic append-only


def append_only_spec(steps: int):
    spec = {"S": ("system", 10), "T": ("user", 20)}
    for k in range(steps):
        spec[f"A{k}"] = ("assistant", 3 + k)
        spec[f"O{k}"] = ("tool", 7 + 2 * k)
    history = ["S", "T"]
    calls = []
    for k in range(steps):
        calls.append((list(history), f"A{k}"))
        history += [f"A{k}", f"O{k}"]
    return spec, calls, history


@pytest.mark.parametrize("kind", ["published", "derived"])
def test_append_only_reconstruction_reproduces_exact_calls_and_every_ratio_is_one(kind):
    spec, calls, history = append_only_spec(6)
    if kind == "derived":
        # The derived transcript is the last call's input plus its output.
        t = build(spec, calls, kind="derived")
    else:
        t = build(spec, calls, final=history[:-1])
    threads = [0] * len(t.calls)
    final = reconstruct.final_of(t, threads)
    assert final.kind == kind and not final.trailing
    recon = reconstruct.append_only_trajectory(t, final)
    assert [c.input for c in recon.calls] == [c.input for c in t.calls]
    assert [c.output for c in recon.calls] == [c.output for c in t.calls]
    row = measure(t)
    s = e2.summarize([row])
    assert s["U_ratio"] == 1.0 and s["total_ratio"] == 1.0
    assert all(v == 1.0 for v in s["cost_ratio"].values())
    assert s["R_diff_pp"] == 0.0
    assert row["side_thread"] == row["prefix_break"] == row["content_delta"] == 0
    assert row["matched"] == 6 and row["break_calls"] == 0 and row["extra_recon"] == 0


def test_published_history_ending_in_an_observation_has_no_trailing_call():
    spec, calls, history = append_only_spec(3)
    t = build(spec, calls, final=history)
    recon = reconstruct.append_only_trajectory(t, reconstruct.final_of(t, [0, 0, 0]))
    assert len(recon.calls) == 3


# ---------------------------------------------------------------- handwritten elided fixture

ELIDED = {
    "S": ("system", 10),
    "T": ("user", 20),
    "A1": ("assistant", 5),
    "O1": ("user", 30),
    "E1": ("user", 3),  # marker that replaces O1
    "A2": ("assistant", 5),
    "O2": ("user", 40),
    "E2": ("user", 3),  # marker that replaces O2
    "A3": ("assistant", 5),
    "O3": ("user", 50),
    "A4": ("assistant", 5),
    "O4": ("user", 7),
    "A5": ("assistant", 2),  # autosubmission turn: in the history, never a model call
    "X": ("system", 8),  # a side call (for example a summarizer) absent from the history
    "Y": ("user", 12),
    "Z": ("assistant", 4),
}
ELIDED_CALLS = [
    (["S", "T"], "A1"),
    (["S", "T", "A1", "O1"], "A2"),
    (["X", "Y"], "Z"),
    (["S", "T", "A1", "E1", "A2", "O2"], "A3"),
    (["S", "T", "A1", "E1", "A2", "E2", "A3", "O3"], "A4"),
]
ELIDED_HISTORY = ["S", "T", "A1", "O1", "A2", "O2", "A3", "O3", "A4", "O4", "A5"]


def test_elided_fixture_matches_hand_computed_values():
    t = build(ELIDED, ELIDED_CALLS, final=ELIDED_HISTORY)
    row = measure(t)
    # Exact calls: n = 30, 65, 20, 83, 101; cached (best earlier call, B = 1) = 0, 30, 0, 35, 43.
    assert (row["calls_exact"], row["prompt_exact"], row["cached_exact"]) == (5, 299, 108)
    # Reconstruction (one call per history assistant message): n = 30, 65, 110, 165, 177;
    # cached = 0, 30, 65, 110, 165.
    assert (row["calls_recon"], row["prompt_recon"], row["cached_recon"]) == (5, 547, 370)
    u_exact, u_recon = 299 - 108, 547 - 370
    assert (u_exact, u_recon) == (191, 177)
    # side call: 20 uncached; calls 3 and 4 break the prefix: (48 - 45) + (58 - 55);
    # the autosubmission call exists only in the reconstruction: -(177 - 165).
    assert (row["side_thread"], row["prefix_break"], row["content_delta"]) == (20, 6, -12)
    assert row["side_thread"] + row["prefix_break"] + row["content_delta"] == u_exact - u_recon
    assert (row["absent_other_thread"], row["absent_no_turn"]) == (0, 1)
    assert (row["matched"], row["break_calls"], row["extra_recon"]) == (4, 2, 1)
    s = e2.summarize([row])
    assert s["U_ratio"] == pytest.approx(191 / 177)
    assert s["cost_ratio"]["0.1"] == pytest.approx((191 + 0.1 * 108) / (177 + 0.1 * 370))
    assert s["cost_ratio"]["0.25"] == pytest.approx((191 + 0.25 * 108) / (177 + 0.25 * 370))
    assert s["cost_ratio"]["0.0"] == pytest.approx(191 / 177)
    assert s["R_exact"] == pytest.approx(108 / 299) and s["R_recon"] == pytest.approx(370 / 547)
    assert s["R_diff_pp"] == pytest.approx(100 * (370 / 547 - 108 / 299))
    assert s["total_ratio"] == pytest.approx(299 / 547)
    shares = s["decomposition"]["share"]
    assert shares == pytest.approx(
        {"side_thread": 20 / 14, "prefix_break": 6 / 14, "content_delta": -12 / 14}
    )
    assert s["ci95"] is None


def test_ratio_intervals_resample_trajectories_in_pairs():
    t = build(ELIDED, ELIDED_CALLS, final=ELIDED_HISTORY)
    s = e2.summarize([measure(t)] * 30)
    lo, hi = s["ci95"]["U_ratio"]
    assert lo == pytest.approx(191 / 177) and hi == pytest.approx(191 / 177)
    assert set(s["ci95"]) == {"U_ratio", "cost_ratio", "R_diff_pp", "total_ratio"}
    assert set(s["ci95"]["cost_ratio"]) == {"0.0", "0.1", "0.25"}


# ---------------------------------------------------------------- derived transcript


DERIVED = {
    "S": ("system", 10),
    "U1": ("user", 15),
    "U2": ("user", 6),  # a user turn sent although the previous output was not appended
    "A1": ("assistant", 4),
    "R1": ("tool", 20),
    "A2": ("assistant", 4),
    "R2": ("tool", 25),
    "Q": ("system", 7),
    "W": ("user", 9),
    "V": ("assistant", 3),
}
DERIVED_CALLS = [
    (["S", "U1"], None),  # output not kept: the next call adds U2 without it
    (["Q", "W"], "V"),  # side thread
    (["S", "U1", "U2"], "A1"),
    (["S", "U1", "U2", "A1", "R1"], "A2"),
    (["S", "U1", "U2", "A1", "R1", "A2", "R2"], None),  # last call, output unknown
]


def test_derived_transcript_uses_the_longest_thread_and_a_trailing_call():
    t = build(DERIVED, DERIVED_CALLS, kind="derived")
    threads = [0, 1, 0, 0, 0]
    final = reconstruct.final_of(t, threads)
    names = {m.sha: m.content.split("|")[0] for m in t.msgs}
    assert [names[t.msgs[i].sha] for i in final.msgs] == ["S", "U1", "U2", "A1", "R1", "A2", "R2"]
    assert final.kind == "derived" and final.trailing and final.source_calls == [0, 2, 3, 4]
    recon = reconstruct.append_only_trajectory(t, final)
    assert [len(c.input) for c in recon.calls] == [3, 5, 7]
    assert recon.calls[-1].output is None
    assert recon.flags["final_kind"] == "derived" and recon.flags["final_trailing_call"]
    # Calls 0 and 2 both saw no assistant message; the later one produced A1.
    assert reconstruct.match_calls(t, recon, final.source_calls) == [None, None, 0, 1, 2]


def test_derived_fixture_matches_hand_computed_values():
    t = build(DERIVED, DERIVED_CALLS, kind="derived")
    row = measure(t)
    # Exact: n = 25, 16, 31, 55, 84; cached = 0, 0, 25, 31, 55 -> U = 25 + 16 + 6 + 24 + 29.
    assert (row["prompt_exact"], row["cached_exact"]) == (211, 111)
    # Reconstruction: n = 31, 55, 84; cached = 0, 31, 55 -> U = 31 + 24 + 29.
    assert (row["prompt_recon"], row["cached_recon"]) == (170, 86)
    assert (211 - 111) - (170 - 86) == 16
    # Calls 0 (superseded) and 1 (other thread) are absent: 25 + 16; call 2 pays 6 against 31.
    assert (row["side_thread"], row["prefix_break"], row["content_delta"]) == (41, 0, -25)
    assert (row["absent_other_thread"], row["absent_no_turn"]) == (1, 1)
    assert row["trailing_call"] is True and row["final_kind"] == "derived"


def test_main_thread_is_the_one_with_most_calls_ties_to_the_latest():
    assert reconstruct.main_thread([0, 1, 0, 1, 2]) == [1, 3]
    assert reconstruct.main_thread([0, 0, 1, 1, 1]) == [2, 3, 4]
    assert reconstruct.main_thread([0]) == [0]


def test_a_break_is_a_matched_call_that_does_not_extend_the_previous_matched_input():
    t = build(ELIDED, ELIDED_CALLS, final=ELIDED_HISTORY)
    recon = reconstruct.append_only_trajectory(t, reconstruct.final_of(t, [0] * 5))
    matches = reconstruct.match_calls(t, recon, list(range(5)))
    assert matches == [0, 1, None, 2, 3]
    assert reconstruct.breaks(t, matches) == [False, False, False, True, True]


def test_decomposition_refuses_a_matching_that_is_not_one_to_one():
    with pytest.raises(ValueError, match="one to one"):
        reconstruct.decompose([5, 5], [5, 5], [0, 0], [False, False])
    with pytest.raises(ValueError, match="one to one"):
        reconstruct.decompose([5, 5], [5, 5], [1, 0], [False, False])


def test_decomposition_identity_holds_on_random_trajectories():
    rng = random.Random(9)
    for case in range(300):
        spec = {
            f"m{i}": (rng.choice(["user", "assistant", "tool"]), rng.randint(1, 9))
            for i in range(8)
        }
        spec["s"] = ("system", 5)
        names = list(spec)
        calls = []
        for _ in range(rng.randint(1, 7)):
            inp = ["s"] + rng.sample(names[:-1], rng.randint(0, 5))
            calls.append((inp, rng.choice(names[:-1] + [None])))
        kind = rng.choice(["published", "derived"])
        final = ["s"] + rng.sample(names[:-1], rng.randint(0, 7)) if kind == "published" else None
        t = build(spec, calls, final=final, kind=kind)
        row = measure(t)
        u_e = row["prompt_exact"] - row["cached_exact"]
        u_r = row["prompt_recon"] - row["cached_recon"]
        assert row["side_thread"] + row["prefix_break"] + row["content_delta"] == u_e - u_r, case
