"""Run ``slipstream`` with a heartbeat: ``python slipstream_driver.py PROGRESS replay --trace ...``.

Executed by path inside slipstream's own environment, so it imports nothing from cachetrace.
``Engine.step`` is wrapped to append one JSON line to PROGRESS after a step in which a call
finished; under closed timing with one call in flight that write falls between calls, outside
every measured interval. At the end one line records the peak memory of the process.
"""

from __future__ import annotations

import json
import sys
import time


def install(engine_cls, write) -> None:
    step = engine_cls.step
    done = 0

    def heartbeat_step(self):
        nonlocal done
        events = step(self)
        finished = sum(ev.finish_reason is not None for ev in events)
        if finished:
            done += finished
            write({"calls": done, "t": time.time()})
        return events

    engine_cls.step = heartbeat_step


def main(argv: list[str]) -> int:
    from slipstream import cli
    from slipstream.engine import Engine

    with open(argv[0], "a", encoding="utf-8", buffering=1) as f:

        def write(doc: dict) -> None:
            f.write(json.dumps(doc) + "\n")

        install(Engine, write)
        code = cli.main(argv[1:])
        if "mlx.core" in sys.modules:
            write({"mlx_peak_memory_bytes": int(sys.modules["mlx.core"].get_peak_memory())})
        return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
