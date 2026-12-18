"""Append-only reconstruction of per-call inputs from a final transcript.

This is the assumption earlier studies make: the k-th model call sent every message that comes
before the k-th assistant message of the final transcript, and nothing else.
"""

from __future__ import annotations

from .schema import Call, Message, Trajectory


def append_only(final: list[Message]) -> list[Call]:
    """One call per assistant message; inputs and outputs are positions in ``final``."""
    return [
        Call(idx=k, input=list(range(pos)), output=pos)
        for k, pos in enumerate(i for i, m in enumerate(final) if m.role == "assistant")
    ]


def append_only_trajectory(traj: Trajectory) -> Trajectory:
    """The trajectory with its calls replaced by the reconstruction of ``final_transcript``.

    Message indices keep pointing into the same message table; there is no timing or usage.
    """
    if traj.final_transcript is None:
        raise ValueError(f"{traj.traj_id}: no final transcript to reconstruct from")
    final = traj.final_transcript
    calls = [
        Call(c.idx, [final[i] for i in c.input], final[c.output])
        for c in append_only([traj.msgs[i] for i in final])
    ]
    out = Trajectory(
        traj.traj_id,
        traj.dataset,
        traj.scaffold,
        traj.scaffold_version,
        traj.benchmark,
        traj.task_id,
        traj.model,
        "reconstructed",
        list(traj.msgs),
        calls,
        list(final),
        {**traj.flags, "reconstructed_by": "append_only"},
    )
    out.validate()
    return out
