"""Denominator accounting: what was listed, fetched, parsed, kept and dropped, and why."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .config import cache_root

DROP_REASONS = (
    "parse_error",
    "no_calls",
    "nontext_content",
    "duplicate",
    "over_size_cap",
    "incomplete_session",
    "missing_usage",
    "not_append_only",
    "not_fetched",
)


@dataclass
class EntryLedger:
    listed: int = 0
    fetched: int = 0
    parsed: int = 0
    kept: int = 0
    dropped: Counter = field(default_factory=Counter)
    calls: int = 0
    passed_prefix_check: int = 0
    dropped_ids: dict[str, list[str]] = field(default_factory=dict)

    def drop(self, reason: str, traj_id: str) -> None:
        if reason not in DROP_REASONS:
            raise ValueError(f"unknown drop reason {reason!r}")
        self.dropped[reason] += 1
        self.dropped_ids.setdefault(reason, []).append(traj_id)

    def balanced(self) -> bool:
        return self.listed == self.kept + sum(self.dropped.values())

    def to_dict(self) -> dict:
        return {
            "listed": self.listed,
            "fetched": self.fetched,
            "parsed": self.parsed,
            "kept": self.kept,
            "dropped": dict(self.dropped),
            "calls": self.calls,
            "passed_prefix_check": self.passed_prefix_check,
            "dropped_ids": self.dropped_ids,
        }

    @classmethod
    def from_dict(cls, d: dict) -> EntryLedger:
        return cls(
            d["listed"],
            d["fetched"],
            d["parsed"],
            d["kept"],
            Counter(d["dropped"]),
            d.get("calls", 0),
            d.get("passed_prefix_check", 0),
            dict(d.get("dropped_ids", {})),
        )


@dataclass
class DatasetLedger:
    dataset: str
    selection: dict = field(default_factory=dict)
    entries: dict[str, EntryLedger] = field(default_factory=dict)

    def entry(self, name: str) -> EntryLedger:
        return self.entries.setdefault(name, EntryLedger())

    def check(self) -> None:
        for name, e in self.entries.items():
            if not e.balanced():
                raise AssertionError(
                    f"{self.dataset}/{name}: listed {e.listed} != kept {e.kept} + dropped "
                    f"{sum(e.dropped.values())}"
                )

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "selection": self.selection,
            "entries": {k: v.to_dict() for k, v in self.entries.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> DatasetLedger:
        return cls(
            d["dataset"],
            d.get("selection", {}),
            {k: EntryLedger.from_dict(v) for k, v in d["entries"].items()},
        )


def ledger_path(dataset: str, root: Path | None = None) -> Path:
    return (root or cache_root()) / "ledger" / f"{dataset}.json"


def save(led: DatasetLedger, root: Path | None = None) -> Path:
    led.check()
    p = ledger_path(led.dataset, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(led.to_dict(), indent=1), encoding="utf-8")
    return p


def load(dataset: str, root: Path | None = None) -> DatasetLedger:
    return DatasetLedger.from_dict(json.loads(ledger_path(dataset, root).read_text("utf-8")))


def load_all(root: Path | None = None) -> list[DatasetLedger]:
    d = (root or cache_root()) / "ledger"
    if not d.exists():
        return []
    return [load(p.stem, root) for p in sorted(d.glob("*.json"))]


def format_table(led: DatasetLedger) -> list[str]:
    lines = []
    reasons = sorted({r for e in led.entries.values() for r in e.dropped})
    head = f"{'entry':48s} {'listed':>6s} {'fetched':>7s} {'parsed':>6s} {'kept':>5s}"
    head += "".join(f" {r:>15s}" for r in reasons) + "  balanced"
    lines.append(head)
    for name, e in led.entries.items():
        row = f"{name:48s} {e.listed:6d} {e.fetched:7d} {e.parsed:6d} {e.kept:5d}"
        row += "".join(f" {e.dropped.get(r, 0):15d}" for r in reasons)
        row += f"  {e.balanced()}"
        lines.append(row)
    return lines
