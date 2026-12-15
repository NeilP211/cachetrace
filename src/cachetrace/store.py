"""Normalized store: one zstd-compressed JSON-lines file per dataset part.

Each line is ``{"split": "dev" | "main", "traj": <Trajectory dict>}``. The split is assigned at
normalize time and re-derived by ``split-check``.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path

import zstandard

from .config import cache_root
from .schema import Trajectory


def norm_dir(dataset: str, root: Path | None = None) -> Path:
    return (root or cache_root()) / "norm" / dataset


def part_path(dataset: str, part: str, root: Path | None = None) -> Path:
    return norm_dir(dataset, root) / f"{part}.jsonl.zst"


class PartWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.tmp = path.with_name(path.name + ".part")
        self._f = open(self.tmp, "wb")
        self._z = zstandard.ZstdCompressor(level=6).stream_writer(self._f)
        self.n = 0

    def write(self, traj: Trajectory, split: str) -> None:
        line = json.dumps(
            {"split": split, "traj": traj.to_dict()}, ensure_ascii=False, separators=(",", ":")
        )
        self._z.write(line.encode("utf-8") + b"\n")
        self.n += 1

    def close(self) -> None:
        self._z.close()  # also closes the underlying file
        self.tmp.replace(self.path)

    def __enter__(self) -> PartWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self._z.close()
            self.tmp.unlink(missing_ok=True)


def iter_part(path: Path) -> Iterator[tuple[str, Trajectory]]:
    with open(path, "rb") as f:
        reader = zstandard.ZstdDecompressor().stream_reader(f)
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                yield row["split"], Trajectory.from_dict(row["traj"])


def iter_dataset(
    dataset: str, split: str = "all", root: Path | None = None
) -> Iterator[Trajectory]:
    for p in sorted(norm_dir(dataset, root).glob("*.jsonl.zst")):
        for s, t in iter_part(p):
            if split == "all" or s == split:
                yield t


def datasets_on_disk(root: Path | None = None) -> list[str]:
    d = (root or cache_root()) / "norm"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []
