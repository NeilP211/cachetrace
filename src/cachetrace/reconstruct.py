"""Append-only reconstruction of per-call inputs from a final transcript, and the pieces E2
needs to compare it with the exact per-call inputs.

The append-only assumption is the one earlier studies make: the k-th model call sent every
message that comes before the k-th assistant message of the final transcript, and nothing else.

The final transcript has a kind (``Final.kind``):

- ``published``: the scaffold wrote the unprocessed list itself (SWE-agent ``history``), which
  is what a final-transcript dataset contains.
- ``derived``: built here from the exact calls: the input of the last call of the longest thread
  plus that call's output. It has already passed through the scaffold's processors, so it is
  weaker evidence and is reported separately. When the last call's output is unknown, the
  reconstruction ends with one trailing call whose input is the whole transcript (the call a
  transcript that included the final turn would imply), so that call is not lost.

Matching (which reconstructed call stands for which exact call): an exact call whose input holds
j assistant messages produced the transcript's (j+1)-th assistant turn, so it is paired with
reconstructed call j. Candidates are the calls of the transcript's thread in issue order (every
call for a published transcript, whose scaffold runs one conversation; the longest thread for a
derived one). When consecutive candidates hold the same number of assistant messages, only the
last of them is paired (the earlier ones produced output that was not kept). Pairs must be
strictly increasing in j; a candidate that would go back or past the end is left unpaired.

Decomposition of ``U_exact - U_appendonly`` (uncached prefill tokens, exact):

- ``side_thread``: uncached tokens of exact calls with no reconstructed call (calls absent from
  the transcript: other threads, discarded or superseded calls).
- ``prefix_break``: for paired calls whose exact input does not extend the input of the
  previous paired call (message level), exact minus reconstructed uncached tokens.
- ``content_delta``: the remainder: the same difference for the other paired calls, minus the
  uncached tokens of reconstructed calls with no exact call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .schema import Call, Message, Trajectory

PUBLISHED = "published"
DERIVED = "derived"


@dataclass(frozen=True)
class Final:
    msgs: list[int]  # indices into Trajectory.msgs
    kind: str  # published | derived
    trailing: bool  # the reconstruction ends with a call whose input is the whole transcript
    source_calls: list[int]  # positions of the exact calls on the transcript's thread


def append_only(final: list[Message], *, trailing: bool = False) -> list[Call]:
    """One call per assistant message; inputs and outputs are positions in ``final``.

    With ``trailing`` and a transcript that does not end in an assistant message, one more call
    sends the whole transcript and has no known output.
    """
    calls = [
        Call(idx=k, input=list(range(pos)), output=pos)
        for k, pos in enumerate(i for i, m in enumerate(final) if m.role == "assistant")
    ]
    if trailing and final and final[-1].role != "assistant":
        calls.append(Call(idx=len(calls), input=list(range(len(final))), output=None))
    return calls


def main_thread(threads: Sequence[int]) -> list[int]:
    """Positions of the calls on the thread with the most calls; a tie goes to the thread
    whose last call is the latest."""
    if not threads:
        raise ValueError("no calls")
    count: dict[int, int] = {}
    last: dict[int, int] = {}
    for i, th in enumerate(threads):
        count[th] = count.get(th, 0) + 1
        last[th] = i
    best = max(count, key=lambda th: (count[th], last[th]))
    return [i for i, th in enumerate(threads) if th == best]


def final_of(traj: Trajectory, threads: Sequence[int]) -> Final:
    """The transcript a final-message-list dataset would publish for this trajectory."""
    if len(threads) != len(traj.calls):
        raise ValueError("one thread id required per call")
    if traj.flags.get("final_kind") == PUBLISHED:
        if traj.final_transcript is None:
            raise ValueError(f"{traj.traj_id}: final_kind published without a final transcript")
        return Final(list(traj.final_transcript), PUBLISHED, False, list(range(len(traj.calls))))
    source = main_thread(threads)
    last = traj.calls[source[-1]]
    if last.output is None:
        return Final(list(last.input), DERIVED, True, source)
    return Final([*last.input, last.output], DERIVED, False, source)


def append_only_trajectory(traj: Trajectory, final: Final | None = None) -> Trajectory:
    """The trajectory with its calls replaced by the reconstruction of a final transcript.

    Without ``final`` the trajectory's own ``final_transcript`` is used, with no trailing call.
    Message indices keep pointing into the same message table; there is no timing or usage.
    """
    if final is None:
        if traj.final_transcript is None:
            raise ValueError(f"{traj.traj_id}: no final transcript to reconstruct from")
        final = Final(list(traj.final_transcript), PUBLISHED, False, [])
        extra = {}
    else:
        extra = {"final_kind": final.kind, "final_trailing_call": final.trailing}
    seq = final.msgs
    calls = [
        Call(c.idx, [seq[i] for i in c.input], None if c.output is None else seq[c.output])
        for c in append_only([traj.msgs[i] for i in seq], trailing=final.trailing)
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
        list(seq),
        {**traj.flags, **extra, "reconstructed_by": "append_only"},
    )
    out.validate()
    return out


def _assistants(traj: Trajectory, call: Call) -> int:
    return sum(traj.msgs[i].role == "assistant" for i in call.input)


def match_calls(traj: Trajectory, recon: Trajectory, candidates: Sequence[int]) -> list[int | None]:
    """For each exact call, the position of its reconstructed call or None (module docstring)."""
    out: list[int | None] = [None] * len(traj.calls)
    counts = [_assistants(traj, traj.calls[i]) for i in candidates]
    last = -1
    for pos, (i, j) in enumerate(zip(candidates, counts, strict=True)):
        if pos + 1 < len(counts) and counts[pos + 1] == j:
            continue  # superseded by the next candidate with the same history
        if last < j < len(recon.calls):
            out[i] = j
            last = j
    return out


def breaks(traj: Trajectory, matches: Sequence[int | None]) -> list[bool]:
    """Paired calls whose input does not start with the previous paired call's input."""
    out = [False] * len(matches)
    prev: list[int] | None = None
    for i, k in enumerate(matches):
        if k is None:
            continue
        cur = traj.calls[i].input
        if prev is not None and cur[: len(prev)] != prev:
            out[i] = True
        prev = cur
    return out


def decompose(
    u_exact: Sequence[int],
    u_recon: Sequence[int],
    matches: Sequence[int | None],
    is_break: Sequence[bool],
) -> dict:
    """Split ``sum(u_exact) - sum(u_recon)`` into the three components and check the identity."""
    if len(u_exact) != len(matches) or len(is_break) != len(matches):
        raise ValueError("one match and break flag required per exact call")
    paired = [k for k in matches if k is not None]
    if any(b <= a for a, b in zip(paired, paired[1:], strict=False)) or any(
        not 0 <= k < len(u_recon) for k in paired
    ):
        raise ValueError("call matching must be one to one and in order")
    side = brk = content = 0
    for i, k in enumerate(matches):
        if k is None:
            side += u_exact[i]
        elif is_break[i]:
            brk += u_exact[i] - u_recon[k]
        else:
            content += u_exact[i] - u_recon[k]
    used = set(paired)
    content -= sum(u for k, u in enumerate(u_recon) if k not in used)
    total = sum(u_exact) - sum(u_recon)
    if side + brk + content != total:
        raise ValueError(f"decomposition identity fails: {side} + {brk} + {content} != {total}")
    return {
        "side_thread": side,
        "prefix_break": brk,
        "content_delta": content,
        "matched": len(paired),
        "break_calls": sum(1 for i, k in enumerate(matches) if k is not None and is_break[i]),
        "extra_recon": len(u_recon) - len(paired),
    }
