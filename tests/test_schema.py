import hashlib
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cachetrace.schema import (
    DEV_BYTE_LIMIT,
    Call,
    Message,
    Trajectory,
    Usage,
    message_sha,
    split_key,
    split_of,
    split_of_key,
    tools_message,
)


def _traj(msgs, calls, **kw):
    base = dict(
        traj_id="t1",
        dataset="ds",
        scaffold="s",
        scaffold_version=None,
        benchmark="swe-bench",
        task_id="x__y-1",
        model=None,
        exactness="exact",
        msgs=msgs,
        calls=calls,
    )
    base.update(kw)
    return Trajectory(**base)


def test_message_sha_covers_every_field():
    base = message_sha("user", "hi", None, (), None)
    assert len(base) == 32
    assert base == message_sha("user", "hi", None, (), None)
    variants = [
        message_sha("assistant", "hi", None, (), None),
        message_sha("user", "hi!", None, (), None),
        message_sha("user", "hi", "r", (), None),
        message_sha("user", "hi", None, (("bash", "{}"),), None),
        message_sha("user", "hi", None, (), "id1"),
    ]
    assert len(set(variants + [base])) == 6


def test_message_from_dict_rejects_tampered_sha():
    m = Message.make("user", "hello")
    d = m.to_dict()
    assert Message.from_dict(d) == m
    d["content"] = "hellp"
    with pytest.raises(ValueError):
        Message.from_dict(d)


def test_unknown_role_rejected():
    with pytest.raises(ValueError):
        Message.make("robot", "x")


def test_trajectory_roundtrip():
    msgs = [
        Message.make("system", "s"),
        Message.make("user", "u"),
        Message.make("assistant", "a", "r", (("bash", '{"c":1}'),)),
    ]
    calls = [Call(0, [0, 1], 2, None, 5.0, Usage(10, 2, 0, None, "P"))]
    t = _traj(msgs, calls, final_transcript=[0, 1, 2], flags={"k": 1})
    t.validate()
    t2 = Trajectory.loads(t.dumps())
    assert t2.to_dict() == t.to_dict()
    assert t2.calls[0].usage == Usage(10, 2, 0, None, "P")


def test_validate_rejects_bad_indices_and_order():
    msgs = [Message.make("user", "u")]
    with pytest.raises(ValueError):
        _traj(msgs, [Call(0, [0, 3])]).validate()
    with pytest.raises(ValueError):
        _traj(msgs, [Call(1, [0]), Call(0, [0])]).validate()
    with pytest.raises(ValueError):
        _traj(msgs + [Message.make("user", "u")], []).validate()


def test_tools_message_compact_and_ordered():
    tools = {"name": "bash", "a": [1, 2], "z": "é"}
    m = tools_message(tools)
    assert m.role == "tools"
    assert m.content == '{"name":"bash","a":[1,2],"z":"é"}'
    u = Message.make("user", "u")
    t = _traj([m, u], [Call(0, [1, 0])])
    with pytest.raises(ValueError):
        t.validate()
    _traj([m, u], [Call(0, [0, 1])]).validate()


def test_reconstructed_needs_provenance():
    t = _traj([Message.make("user", "u")], [], exactness="reconstructed")
    with pytest.raises(ValueError):
        t.validate()
    t.flags["reconstructed_by"] = "append_only"
    t.validate()


def test_split_by_task_with_fallback_and_forced_dev():
    assert split_key("swe-bench", "a__b-1", "d", "t") == ("task", "swe-bench:a__b-1")
    assert split_key("bench", None, "d", "t9") == ("trajectory", "d:t9")
    key = "swe-bench:a__b-1"
    expected = "dev" if hashlib.sha1(key.encode()).digest()[0] < DEV_BYTE_LIMIT else "main"
    assert split_of_key(key) == expected
    # Two datasets with the same task always agree.
    t1 = _traj([], [], dataset="d1", traj_id="m1/a")
    t2 = _traj([], [], dataset="d2", traj_id="m2/a")
    assert split_of(t1) == split_of(t2)
    # Forced dev wins.
    main_task = next(
        f"x__y-{i}" for i in range(1000) if split_of_key(f"swe-bench:x__y-{i}") == "main"
    )
    t3 = _traj([], [], task_id=main_task)
    assert split_of(t3) == "main"
    assert split_of(t3, frozenset({main_task})) == "dev"


def test_split_dev_share_near_ten_percent():
    keys = [f"swe-bench:repo__repo-{i}" for i in range(20000)]
    share = sum(split_of_key(k) == "dev" for k in keys) / len(keys)
    assert 0.09 < share < 0.115


@given(
    st.text(),
    st.text(),
    st.one_of(st.none(), st.text()),
    st.lists(st.tuples(st.text(), st.text()), max_size=3),
)
def test_message_roundtrip_property(role_text, content, reasoning, tcs):
    m = Message.make("assistant", content, reasoning, tuple(tcs))
    d = json.loads(json.dumps(m.to_dict()))
    assert Message.from_dict(d) == m


@given(st.text(min_size=1), st.text(min_size=1))
def test_split_depends_only_on_task(task, dataset):
    a = _traj([], [], task_id=task, dataset=dataset, traj_id="a")
    b = _traj([], [], task_id=task, dataset=dataset + "x", traj_id="b")
    assert split_of(a) == split_of(b)
