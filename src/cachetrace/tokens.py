"""Tokenizer registry and the memoized chunk tokenizer.

Tokenizers (files under ``<cache>/tok/<name>/``, pinned in ``config/datasets.toml``):

- ``qwen3``: Qwen/Qwen3-8B ``tokenizer.json`` through HF ``tokenizers``. ``<|im_start|>`` and
  ``<|im_end|>`` are its own special tokens, so a call is also defined as one whole string, and
  chunk-wise tokenization can be checked against it.
- ``o200k``: tiktoken ``o200k_base``. It has no ChatML tokens: a message start is its
  ``<|endoftext|>`` id, a message end is no token, and text goes through ``encode_ordinary``.
  Chunks therefore never merge across messages by definition; there is no whole-string form.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .config import cache_root, datasets_config
from .render import IM_END, IM_START, Chunk, render_text

# HF tokenizers parallelizes batch encoding over a Rayon pool sized at first use. The machine is
# shared, so the pool is capped unless the caller sets it.
os.environ.setdefault("RAYON_NUM_THREADS", "2")


class TokenizerFileError(RuntimeError):
    pass


def tokenizers_config() -> dict:
    return datasets_config().get("tokenizers", {})


def tok_dir(name: str, root: Path | None = None) -> Path:
    return (root or cache_root()) / "tok" / name


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tiktoken_cache_name(url: str) -> str:
    """File name tiktoken uses for ``url`` inside ``TIKTOKEN_CACHE_DIR``."""
    return hashlib.sha1(url.encode()).hexdigest()


def _checked(path: Path, expected: str, name: str) -> Path:
    if not path.exists():
        raise TokenizerFileError(
            f"{path} is missing; run `cachetrace fetch-tokenizer {name}` first"
        )
    got = sha256_of(path)
    if got != expected:
        raise TokenizerFileError(f"{path}: sha256 {got} differs from the pinned {expected}")
    return path


class HFTokenizer:
    """HF ``tokenizers`` file; framing tokens are its own special tokens."""

    whole_string = True

    def __init__(self, name: str, cfg: dict, root: Path | None = None) -> None:
        from tokenizers import Tokenizer

        self.name = name
        self.path = _checked(
            tok_dir(name, root) / "tokenizer.json", cfg["sha256"]["tokenizer.json"], name
        )
        self.sha256 = cfg["sha256"]["tokenizer.json"]
        self._tok = Tokenizer.from_file(str(self.path))
        self._special: dict[str, list[int]] = {}
        for lit in (IM_START, IM_END):
            i = self._tok.token_to_id(lit)
            if i is None:
                raise TokenizerFileError(f"{name}: {lit} is not in the vocabulary")
            self._special[lit] = [i]

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def special(self, lit: str) -> list[int]:
        return self._special[lit]

    def encode_whole(self, text: str) -> list[int]:
        return self.encode(text)

    def encode_whole_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self._tok.encode_batch(texts, add_special_tokens=False)]


class TiktokenTokenizer:
    """tiktoken encoding loaded from the pinned local file (no network at load time)."""

    whole_string = False

    def __init__(self, name: str, cfg: dict, root: Path | None = None) -> None:
        import tiktoken

        self.name = name
        d = tok_dir(name, root)
        self.path = _checked(d / tiktoken_cache_name(cfg["url"]), cfg["sha256"], name)
        self.sha256 = cfg["sha256"]
        # tiktoken finds the file in its cache dir and checks the same hash before using it.
        os.environ["TIKTOKEN_CACHE_DIR"] = str(d)
        self._enc = tiktoken.get_encoding(cfg["encoding"])
        self._special = {IM_START: [self._enc.eot_token], IM_END: []}

    def encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)

    def special(self, lit: str) -> list[int]:
        return self._special[lit]

    def encode_whole(self, text: str) -> list[int]:
        raise NotImplementedError(f"{self.name} has no whole-string form")


KINDS = {"hf_tokenizers": HFTokenizer, "tiktoken": TiktokenTokenizer}


def load_tokenizer(name: str, root: Path | None = None) -> HFTokenizer | TiktokenTokenizer:
    cfg = tokenizers_config()
    if name not in cfg:
        raise KeyError(f"unknown tokenizer {name!r}; known: {sorted(cfg)}")
    return KINDS[cfg[name]["kind"]](name, cfg[name], root)


class TokenStore:
    """Memoized chunk tokenization for one tokenizer.

    ``ids(chunk)`` is cached by the chunk's memo key in an LRU of ``max_entries`` entries.
    ``whole_call=True`` is the fallback: ``call_ids`` encodes the call as one string instead.
    """

    def __init__(
        self,
        tokenizer_id: str,
        max_entries: int = 200_000,
        *,
        whole_call: bool = False,
        root: Path | None = None,
    ) -> None:
        self.tokenizer_id = tokenizer_id
        self.tok = load_tokenizer(tokenizer_id, root)
        if whole_call and not self.tok.whole_string:
            raise ValueError(f"{tokenizer_id} has no whole-string form")
        self.whole_call = whole_call
        self.max_entries = max_entries
        self._memo: OrderedDict[str, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.encoded_tokens = 0
        self.encode_s = 0.0

    @property
    def sha256(self) -> str:
        return self.tok.sha256

    def ids(self, chunk: Chunk) -> np.ndarray:
        key = chunk.memo_key()
        arr = self._memo.get(key)
        if arr is not None:
            self.hits += 1
            self._memo.move_to_end(key)
            return arr
        self.misses += 1
        t0 = time.perf_counter()
        if chunk.special is not None:
            raw = self.tok.special(chunk.special)
        else:
            raw = self.tok.encode(chunk.text)
        self.encode_s += time.perf_counter() - t0
        arr = np.asarray(raw, dtype=np.int32)
        arr.setflags(write=False)
        self.encoded_tokens += arr.size
        self._memo[key] = arr
        if len(self._memo) > self.max_entries:
            self._memo.popitem(last=False)
        return arr

    def chunkwise_ids(self, chunks: list[Chunk]) -> np.ndarray:
        if not chunks:
            return np.zeros(0, dtype=np.int32)
        return np.concatenate([self.ids(c) for c in chunks])

    def whole_ids(self, chunks: list[Chunk]) -> np.ndarray:
        return np.asarray(self.tok.encode_whole(render_text(chunks)), dtype=np.int32)

    def call_ids(self, chunks: list[Chunk]) -> np.ndarray:
        if self.whole_call:
            return self.whole_ids(chunks)
        return self.chunkwise_ids(chunks)
