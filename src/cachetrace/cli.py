"""`cachetrace` command line."""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import typer

from . import fetch as fetch_mod
from . import ledger as ledger_mod
from .config import RESULTS_DIR, cache_root, dataset_config, probe_exclusions
from .loaders import NORMALIZERS
from .schema import split_key, split_of, split_of_key
from .store import datasets_on_disk, iter_dataset, iter_part, norm_dir

app = typer.Typer(add_completion=False, no_args_is_help=True)

SPLITS = ("dev", "main", "all")


class FreezeError(RuntimeError):
    pass


def freeze_guard(split: str, results_dir: Path | None = None) -> None:
    """Refuse main-split analysis until results/FREEZE exists.

    Every analysis command calls this first. "all" includes main, so it is refused too.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "dev":
        return
    freeze = (results_dir or RESULTS_DIR) / "FREEZE"
    if not freeze.exists():
        raise FreezeError(
            f"--split {split} is refused: {freeze} does not exist (the main split is analysed "
            "only after the pre-registered freeze)"
        )


@app.command()
def fetch(
    datasets: list[str],
    plan: bool = typer.Option(False, "--plan", help="List and plan only; download nothing."),
) -> None:
    """Plan from public listings, then download missing files under the byte caps."""
    for dataset in datasets:
        typer.echo(f"== {dataset}")
        try:
            _fetch_one(dataset, plan)
        except fetch_mod.CapExceeded as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from exc


def _fetch_one(dataset: str, plan: bool) -> None:
    cfg = dataset_config(dataset)
    p = fetch_mod.plan_dataset(dataset)
    fetch_mod.save_plan(p)
    if "n_common" in p:
        typer.echo(f"common ids in all {len(p['entries'])} entries: {p['n_common']}")
        typer.echo(
            f"eligible ids (every file <= {p['per_file_cap_bytes']} bytes): {p['n_eligible']}"
        )
        typer.echo(
            f"ids excluded by the per-file size rule: {len(p['excluded_over_cap'])} "
            f"{p['excluded_over_cap']}"
        )
        typer.echo(
            f"excluded among the first {cfg['n_select'] + 10} candidates: "
            f"{p['over_cap_in_first_n_plus_10']}"
        )
    if "row_groups_listed" in p:
        for entry, ids in p["selected_by_entry"].items():
            typer.echo(
                f"  {entry}: shards {p['listed_files'][entry]} row groups listed "
                f"{p['row_groups_listed'][entry]} rows listed {p['rows_listed'][entry]} "
                f"selected row groups {len(ids)}"
            )
            for it in (i for i in p["items"] if i["entry"] == entry):
                typer.echo(f"    {it['iid']} rows {it['rows']} bytes {it['size']}")
        for entry, dirs in p["skipped_directories"].items():
            if dirs:
                typer.echo(f"  {entry}: subdirectories not fetched {dirs}")
    elif "selected_by_entry" in p:
        for entry, ids in p["selected_by_entry"].items():
            typer.echo(f"  {entry}: selected ids: {len(ids)}")
    else:
        typer.echo(f"selected ids: {len(p['selected'])}")
    for e, ids in p["missing"].items():
        typer.echo(f"  {e}: {len(ids)} selected ids not listed")
    for e, ids in p["over_cap_in_entry"].items():
        typer.echo(f"  {e}: {len(ids)} ids excluded by the per-file cap")
    typer.echo(f"planned files: {len(p['items'])}")
    typer.echo(f"planned bytes: {p['planned_bytes']} (dataset cap {cfg['cap_bytes']})")
    if plan:
        typer.echo("downloaded: 0 (plan only)")
        return
    r = fetch_mod.download(p)
    typer.echo(f"files: {r['files']} already current: {r['already_current']}")
    typer.echo(f"downloaded: {r['downloaded']} ({r['downloaded_bytes']} bytes)")


@app.command()
def normalize(
    datasets: list[str],
    split: str = typer.Option("all", "--split", help="dev, main or all"),
) -> None:
    """Parse fetched files into the normalized store and write the ledger."""
    from .loaders import NormalizeError

    if split not in SPLITS:
        raise typer.BadParameter(f"split must be one of {SPLITS}")
    failed = False
    for dataset in datasets:
        if len(datasets) > 1:
            typer.echo(f"== {dataset}")
        cfg = dataset_config(dataset)
        try:
            led = NORMALIZERS[cfg["kind"]](dataset, split=split, echo=typer.echo)
        except NormalizeError as exc:
            typer.echo(f"normalize failed: {exc}", err=True)
            failed = True
            continue
        tot_listed = sum(e.listed for e in led.entries.values())
        tot_kept = sum(e.kept for e in led.entries.values())
        tot_drop = sum(sum(e.dropped.values()) for e in led.entries.values())
        typer.echo(
            f"total: listed {tot_listed} kept {tot_kept} dropped {tot_drop} "
            f"listed==kept+dropped {tot_listed == tot_kept + tot_drop}"
        )
        if split == "all":
            p = ledger_mod.save(led)
            typer.echo(f"ledger written: {p}")
        else:
            typer.echo("partial split: store and ledger not written")
    if failed:
        raise typer.Exit(1)


@app.command()
def ledger() -> None:
    """Print the denominator ledger of every normalized dataset."""
    leds = ledger_mod.load_all()
    if not leds:
        typer.echo("no ledgers yet")
        raise typer.Exit(1)
    for led in leds:
        typer.echo(f"== {led.dataset}")
        sel = led.selection or {}
        if sel.get("n_common") is not None:
            typer.echo(
                f"selection: common {sel['n_common']} eligible {sel['n_eligible']} "
                f"over_size_cap {len(sel.get('excluded_over_cap') or [])}"
            )
        for line in ledger_mod.format_table(led):
            typer.echo(line)
        led.check()


@app.command("split-check")
def split_check() -> None:
    """Check that no task is in both splits and report the dev share per key kind."""
    forced = probe_exclusions()
    task_splits: dict[str, set[str]] = defaultdict(set)
    key_kind: dict[str, str] = {}
    kinds: dict[tuple[str, str | None], Counter] = defaultdict(Counter)
    mismatched = 0
    n = 0
    for ds in datasets_on_disk():
        for p in sorted(norm_dir(ds).glob("*.jsonl.zst")):
            for stored, t in iter_part(p):
                n += 1
                if split_of(t, forced) != stored:
                    mismatched += 1
                kind, key = split_key(t.benchmark, t.task_id, t.dataset, t.traj_id)
                kinds[(ds, t.benchmark)][kind] += 1
                task_splits[key].add(stored)
                key_kind[key] = kind
    both = sum(1 for s in task_splits.values() if len(s) > 1)
    typer.echo(f"trajectories: {n} stored split differs from recomputed: {mismatched}")
    for (ds, bench), c in sorted(kinds.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        typer.echo(f"  {ds} benchmark={bench}: split key {dict(c)}")
    for kind in ("task", "trajectory"):
        keys = [k for k, kd in key_kind.items() if kd == kind]
        if not keys:
            continue
        dev = sum(1 for k in keys if task_splits[k] == {"dev"})
        hash_dev = sum(1 for k in keys if split_of_key(k) == "dev")
        line = f"{kind} keys: {len(keys)} dev: {dev} ({dev / len(keys):.1%})"
        if kind == "task":
            forced_present = sum(1 for k in keys if k.split(":", 1)[-1] in forced)
            line += f" forced into dev by probe exclusions: {forced_present}"
        typer.echo(line)
        typer.echo(
            f"  dev by the hash rule alone: {hash_dev} ({hash_dev / len(keys):.1%}); "
            f"added only by probe exclusions: {dev - hash_dev}"
        )
    typer.echo(f"tasks in both splits: {both}")
    if both or mismatched:
        raise typer.Exit(1)


@app.command("cache-info")
def cache_info() -> None:
    """Print the cache location and its size."""
    root = cache_root()
    typer.echo(f"{root}: {fetch_mod.cache_bytes(root) if root.exists() else 0} bytes")


@app.command("fetch-tokenizer")
def fetch_tokenizer(name: str = typer.Argument("all", help="tokenizer name or all")) -> None:
    """Download pinned tokenizer files into tok/<name>/ and check their sha256."""
    from .tokens import load_tokenizer, tokenizers_config

    cfg = tokenizers_config()
    names = sorted(cfg) if name == "all" else [name]
    for n in names:
        if n not in cfg:
            raise typer.BadParameter(f"unknown tokenizer {n!r}; known: {sorted(cfg)}")
        p = fetch_mod.plan_tokenizer(n, cfg[n])
        r = fetch_mod.download(p)
        tok = load_tokenizer(n)
        typer.echo(
            f"{n}: files {r['files']} downloaded {r['downloaded']} ({r['downloaded_bytes']} "
            f"bytes) sha256 {tok.sha256} ok"
        )


@app.command("fetch-model")
def fetch_model(name: str = typer.Argument("qwen3_0_6b_4bit", help="model name")) -> None:
    """Download a pinned replay model into models/<name>/ under the byte caps."""
    from .config import datasets_config

    models = datasets_config().get("models", {})
    if name not in models:
        raise typer.BadParameter(f"unknown model {name!r}; known: {sorted(models)}")
    try:
        p = fetch_mod.plan_model(name, models[name])
        typer.echo(f"planned files: {len(p['items'])} bytes: {p['planned_bytes']}")
        r = fetch_mod.download(p)
    except fetch_mod.CapExceeded as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(
        f"{name}: files {r['files']} downloaded {r['downloaded']} ({r['downloaded_bytes']} "
        f"bytes) already current {r['already_current']}"
    )


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=RESULTS_DIR.parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def write_compact_json(path: Path, doc: dict) -> None:
    """One-line JSON for the large grids (E1, E4), so each file stays under the 1 MB limit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def freeze_hash(results_dir: Path | None = None) -> str | None:
    """The commit named in results/FREEZE, or None before the freeze."""
    path = (results_dir or RESULTS_DIR) / "FREEZE"
    return path.read_text().strip() if path.exists() else None


def _guarded(split: str) -> None:
    try:
        freeze_guard(split)
    except FreezeError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e


@app.command()
def tokens(
    dataset: str = typer.Option(..., "--dataset"),
    split: str = typer.Option("dev", "--split"),
    tokenizer: str = typer.Option("qwen3", "--tokenizer"),
    renderer: str = typer.Option("chatml_generic", "--renderer"),
    whole_call: bool = typer.Option(False, "--whole-call", help="fallback: no chunk memo"),
    stats: bool = typer.Option(False, "--stats", help="print memo and throughput figures"),
) -> None:
    """Render and tokenize every call of a dataset split; print token counts."""
    from .render import renderer_for
    from .tokens import TokenStore

    _guarded(split)
    store = TokenStore(tokenizer, whole_call=whole_call)
    r = renderer_for(renderer, dataset_config(dataset))
    n_traj = n_calls = n_tok = 0
    t0 = time.perf_counter()
    for t in iter_dataset(dataset, split):
        n_traj += 1
        for c in t.calls:
            n_tok += int(store.call_ids(r.chunks(t, c)).size)
            n_calls += 1
    el = time.perf_counter() - t0
    typer.echo(
        f"{dataset} split={split} tokenizer={tokenizer} renderer={r.variant}: "
        f"trajectories {n_traj} calls {n_calls} call tokens {n_tok}"
    )
    if stats:
        typer.echo(
            f"memo: hits {store.hits} misses {store.misses} encoded tokens {store.encoded_tokens}"
        )
        typer.echo(f"elapsed_s: {el:.1f} (includes reading the store) PROVISIONAL")
        if el > 0:
            typer.echo(f"call tokens per second: {n_tok / el:,.0f} PROVISIONAL")
        if store.encode_s > 0:
            typer.echo(
                f"tokenizer encode tokens per second: {store.encoded_tokens / store.encode_s:,.0f} "
                "PROVISIONAL"
            )


@app.command("verify-tokens")
def verify_tokens(
    datasets: str = typer.Option("mini_v2", "--datasets", help="comma-separated"),
    split: str = typer.Option("dev", "--split"),
    tokenizer: str = typer.Option("qwen3", "--tokenizer"),
    renderer: str = typer.Option("chatml_generic", "--renderer"),
    skip_verified: bool = typer.Option(
        False,
        "--skip-verified",
        help="skip a dataset whose recorded run has the same inputs, tokenizer, renderer and code",
    ),
) -> None:
    """Check chunk-wise ids against whole-string ids on every call; write the counts."""
    import hashlib

    from .experiments.e1_census import verification_key
    from .render import renderer_for
    from .tokens import TokenStore

    _guarded(split)
    store = TokenStore(tokenizer)
    if not store.tok.whole_string:
        typer.echo(f"{tokenizer}: no whole-string form; chunks never merge by definition")
        raise typer.Exit(1)
    out_path = RESULTS_DIR / split / "verify_tokens.json"
    doc = json.loads(out_path.read_text()) if out_path.exists() else {"runs": {}}
    total_calls = total_bad = 0
    t0 = time.perf_counter()
    code = _tokenizer_code_sha256()
    for ds in [d.strip() for d in datasets.split(",") if d.strip()]:
        r = renderer_for(renderer, dataset_config(ds))
        key = verification_key(tokenizer, ds, r.id)
        if skip_verified:
            old = doc["runs"].get(key, {})
            inputs = hashlib.sha256()
            for t in iter_dataset(ds, split):
                inputs.update(t.dumps().encode())
            same = {
                "split": split,
                "tokenizer_sha256": store.sha256,
                "inputs_sha256": inputs.hexdigest(),
                "code_sha256": code,
                **r.describe(),
            }
            if old and all(old.get(k) == v for k, v in same.items()):
                typer.echo(
                    f"{ds}: recorded run is current (calls checked: {old['calls_checked']} "
                    f"mismatches: {old['mismatches']}), skipped"
                )
                total_calls += old["calls_checked"]
                total_bad += old["mismatches"]
                continue
        calls = bad = n_tok = n_traj = 0
        inputs = hashlib.sha256()
        examples: list[dict] = []
        last_call = dataset_config(ds).get("exactness") == "reconstructed"
        n_whole = 0
        for t in iter_dataset(ds, split):
            n_traj += 1
            inputs.update(t.dumps().encode())
            c_n, c_bad, c_tok, c_whole, bad_idx = verify_trajectory(t, r, store, last_call)
            calls += c_n
            bad += c_bad
            n_tok += c_tok
            n_whole += c_whole
            for idx in bad_idx:
                if len(examples) < 20:
                    examples.append({"traj_id": t.traj_id, "call": idx})
        typer.echo(
            f"{ds}: trajectories {n_traj} calls checked: {calls} tokens {n_tok} mismatches: {bad}"
        )
        if last_call:
            typer.echo(
                f"{ds}: mode last_call_prefix: whole-string encoding of {n_whole} calls (the last "
                "call of each trajectory and any call that is not a chunk prefix of it); every "
                "other call's chunk list is checked to be a prefix of the last call's"
            )
        doc["runs"][key] = {
            "dataset": ds,
            "split": split,
            "tokenizer": tokenizer,
            "tokenizer_sha256": store.sha256,
            "inputs_sha256": inputs.hexdigest(),
            "code_sha256": code,
            **r.describe(),
            "trajectories": n_traj,
            "calls_checked": calls,
            "tokens_checked": n_tok,
            "mismatches": bad,
            "mode": "last_call_prefix" if last_call else "every_call",
            "calls_encoded_whole": n_whole,
            "fallback": "whole-call" if bad else None,
            "mismatch_examples": examples,
            "commit": _git_commit(),
        }
        total_calls += calls
        total_bad += bad
    el = time.perf_counter() - t0
    typer.echo(f"calls checked: {total_calls}")
    typer.echo(f"mismatches: {total_bad} ({tokenizer})")
    if total_bad:
        typer.echo("fallback: whole-call")
    typer.echo(f"elapsed_s: {el:.1f} PROVISIONAL")
    # Provenance shared with the experiment files; a token check draws nothing at random.
    doc["split"] = split
    doc["freeze"] = freeze_hash()
    doc["seed"] = None
    doc["dataset_revisions"] = {
        run["dataset"]: dataset_config(run["dataset"]).get(
            "revision", "S3 ETag per file in manifest.jsonl"
        )
        for run in doc["runs"].values()
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"written: {out_path.relative_to(RESULTS_DIR.parent)}")
    if total_calls == 0:
        raise typer.Exit(1)


def _tokenizer_code_sha256() -> str:
    """Hash of the code that renders and tokenizes (what a verification run vouches for)."""
    import hashlib

    from .config import REPO_ROOT

    src = REPO_ROOT / "src" / "cachetrace"
    digest = hashlib.sha256()
    for name in ("render.py", "tokens.py"):
        digest.update((src / name).read_bytes())
    return digest.hexdigest()


def verify_trajectory(t, r, store, last_call: bool = False):
    """Chunk-wise ids against whole-string ids for one trajectory.

    Returns (calls covered, mismatching calls, tokens encoded whole, calls encoded whole,
    indices of mismatching calls). With ``last_call`` (append-only reconstructions) only the
    last call is encoded whole; every other call whose chunk list is the last call's message
    chunks cut at a message boundary plus the same generation-prompt chunks is covered by it,
    because chunks start and end at framing tokens. A call that is not such a prefix is encoded
    whole as well. A mismatch on the last call counts every call it covers.
    """
    from itertools import batched

    from .render import render_text

    def check(batch):
        chunk_lists = [r.chunks(t, c) for c in batch]
        whole = store.tok.encode_whole_batch([render_text(ch) for ch in chunk_lists])
        out = []
        for c, ch, w in zip(batch, chunk_lists, whole, strict=True):
            a = store.chunkwise_ids(ch)
            out.append((c, len(w), a.size != len(w) or not (a == w).all()))
        return out

    if not t.calls:
        return 0, 0, 0, 0, []
    if not last_call:
        bad_idx, n_tok = [], 0
        # Bound the number of long prompts held in memory at once.
        for batch in batched(t.calls, 16):
            for c, n, is_bad in check(batch):
                n_tok += n
                if is_bad:
                    bad_idx.append(c.idx)
        return len(t.calls), len(bad_idx), n_tok, len(t.calls), bad_idx
    last = t.calls[-1]
    last_chunks = r.chunks(t, last)
    body, tail = last_chunks[:-2], last_chunks[-2:]
    covered, separate = [], []
    for c in t.calls[:-1]:
        ch = r.chunks(t, c)
        if ch[-2:] == tail and ch[:-2] == body[: len(ch) - 2]:
            covered.append(c)
        else:
            separate.append(c)
    results = check([last])
    for batch in batched(separate, 16):
        results += check(batch)
    (_, n_last, last_bad), rest = results[0], results[1:]
    n_tok = n_last + sum(n for _, n, _ in rest)
    bad_idx = ([last.idx] + [c.idx for c in covered]) if last_bad else []
    bad_idx += [c.idx for c, _, is_bad in rest if is_bad]
    return len(t.calls), len(bad_idx), n_tok, 1 + len(separate), sorted(bad_idx)


@app.command()
def census(
    split: str = typer.Option("dev", "--split"),
    datasets: str = typer.Option("mini_v2,exgentic_v2", "--datasets", help="comma-separated"),
    tokenizers: str = typer.Option("qwen3,o200k", "--tokenizers", help="comma-separated"),
    renderer: str = typer.Option(
        "chatml_generic", "--renderer", help="chatml_generic, or native_jinja (D4 only)"
    ),
    check_sim: str | None = typer.Option(
        None,
        "--check-sim",
        help="compare the reference simulator with lcp_best instead of running the census",
    ),
    limit: int | None = typer.Option(
        None, "--limit", min=1, help="with --check-sim: first N trajectories per dataset"
    ),
) -> None:
    """E1: reusable input prefixes by scaffold, model entry and tokenizer."""
    _guarded(split)
    from .experiments import e1_census as e1
    from .tokens import TokenizerFileError, tokenizers_config

    if split not in ("dev", "main"):
        raise typer.BadParameter("census requires a single split")
    names = list(dict.fromkeys(d.strip() for d in datasets.split(",")))
    toks = list(dict.fromkeys(t.strip() for t in tokenizers.split(",")))
    if not set(names).issubset(e1.DATASETS):
        raise typer.BadParameter(f"choose datasets from {e1.DATASETS}")
    if not set(toks).issubset(tokenizers_config()):
        raise typer.BadParameter(f"choose tokenizers from {sorted(tokenizers_config())}")
    if limit is not None and check_sim is None:
        raise typer.BadParameter("--limit applies only with --check-sim")
    if check_sim is not None:
        if check_sim != "reference":
            raise typer.BadParameter("--check-sim supports only reference")
        from .sim import census_check

        try:
            n_diff, n_calls = census_check.run(split, names, toks, renderer, limit, typer.echo)
        except (OSError, ValueError, TokenizerFileError) as e:
            typer.echo(f"check-sim failed: {e}", err=True)
            raise typer.Exit(1) from e
        if n_diff or not n_calls:
            raise typer.Exit(1)
        return
    try:
        doc = e1.run(split, names, toks, RESULTS_DIR, typer.echo, renderer)
    except (OSError, ValueError, TokenizerFileError) as e:
        typer.echo(f"census failed: {e}", err=True)
        raise typer.Exit(1) from e
    out = RESULTS_DIR / split / "e1_census.json"
    old = json.loads(out.read_text()) if out.exists() else None
    doc["freeze"] = freeze_hash()
    write_compact_json(out, e1.merge(old, doc))
    typer.echo(f"written: {out.relative_to(RESULTS_DIR.parent)}")


@app.command()
def provider(
    split: str = typer.Option("dev", "--split"),
    infer_profiles: bool = typer.Option(
        False, "--infer-profiles", help="infer undocumented profile values on dev and write them"
    ),
    profiles_path: str = typer.Option("", "--profiles", help="provider_profiles.toml"),
) -> None:
    """E5: provider-reported cache delivery per D1 model entry (tokenizer-free)."""
    import datetime
    import hashlib
    import math

    from . import ledger as ledger_mod
    from . import provider as pv
    from .config import CONFIG_DIR
    from .experiments import e5_provider as e5
    from .stats import N_BOOT, SEED

    _guarded(split)
    path = Path(profiles_path) if profiles_path else CONFIG_DIR / "provider_profiles.toml"
    try:
        profiles = pv.load_profiles(path)
    except (pv.ProfileError, OSError) as e:
        typer.echo(f"provider profiles invalid: {e}", err=True)
        raise typer.Exit(1) from e

    if infer_profiles:
        if split != "dev":
            typer.echo("--infer-profiles runs on the dev split only", err=True)
            raise typer.Exit(2)
        if (RESULTS_DIR / "FREEZE").exists():
            typer.echo("--infer-profiles is refused after the freeze", err=True)
            raise typer.Exit(2)
        found: dict[str, dict] = {}
        for ds in e5.DATASETS:
            for t in iter_dataset(ds, "dev"):
                v = pv.infer_values([t])
                acc = found.setdefault(t.flags["entry"], {"g": 0, "m": None})
                acc["g"] = math.gcd(acc["g"], v["g"] or 0)
                if v["m"] is not None:
                    acc["m"] = v["m"] if acc["m"] is None else min(acc["m"], v["m"])
        today = datetime.date.today().isoformat()
        for e in sorted(profiles):
            if e not in found:
                typer.echo(f"{e}: no dev trajectories; inferred values left as they are")
                continue
            inf = {"g": found[e]["g"] or None, "m": found[e]["m"]}
            profiles[e] = pv.apply_inferred(profiles[e], inf, "dev", today)
            p = profiles[e]
            typer.echo(
                f"{e}: m={p.m.value} ({p.m.status}) g={p.g.value} ({p.g.status}) "
                f"ttl_s={p.ttl_s.value} ({p.ttl_s.status}) -> {p.label()}"
            )
        path.write_text(pv.dump_profiles(profiles, pv.PROFILES_HEADER), encoding="utf-8")
        pv.load_profiles(path)
        typer.echo(f"written: {path}")
        return

    try:
        pv.require_inferred(profiles)
    except pv.ProfileError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    from .experiments import workcache

    t0 = time.perf_counter()
    profiles_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    code = workcache.package_sha256()
    identity = [code, profiles_sha, [workcache.store_sha256(ds) for ds in e5.DATASETS]]

    def compute() -> dict:
        t = time.perf_counter()
        body = e5.run(split, profiles, iter_dataset)
        elapsed = time.perf_counter() - t
        calls_all = sum(e.calls for e in ledger_mod.load("mini_v2").entries.values())
        calls_split = (
            sum(len(t.calls) for t in iter_dataset("mini_v2", split))
            if split != "all"
            else calls_all
        )
        return {
            "body": body,
            "elapsed_s": elapsed,
            "calls_all": calls_all,
            "calls_split": calls_split,
        }

    unit, fresh = workcache.load_or_compute(
        workcache.unit_path("e5_provider", split, identity), compute
    )
    body = unit["body"]
    elapsed = time.perf_counter() - t0
    est_main = workcache.est_main_s([unit]) if split == "dev" else None
    doc = {
        "experiment": "e5_provider",
        "split": split,
        "commit": _git_commit(),
        "freeze": freeze_hash(),
        "package_sha256": code,
        "seed": SEED,
        "n_boot": N_BOOT,
        "datasets": list(e5.DATASETS),
        "dataset_revision": "S3 ETag per file, recorded in manifest.jsonl",
        "dataset_revisions": {
            ds: dataset_config(ds).get("revision", "S3 ETag per file in manifest.jsonl")
            for ds in e5.DATASETS
        },
        "profiles_sha256": profiles_sha,
        "units": "provider-reported tokens",
        **body,
        "elapsed_s": round(elapsed, 2),
        "provisional_timing": True,
    }
    out = RESULTS_DIR / split / "e5_provider.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def f(x):
        return "n/a" if x is None else f"{x:.3f}"

    for e, s in body["entries"].items():
        da, de = s["delivery_all"], s["delivery_eligible"]
        ci = da["ci95"]
        typer.echo(
            f"{e}: n {s['trajectories']} transitions {s['transitions']} used "
            f"{s['transitions_used']} anomalies {s['anomalies']} "
            f"unreliable {s['usage_unreliable']} delivery all {f(da['value'])} "
            f"[{f(ci[0]) if ci else 'n/a'}, {f(ci[1]) if ci else 'n/a'}] eligible "
            f"{f(de['value'])} profile {s['profile']['label']} documented-rule share "
            f"{f(s['documented_rule_share'])} prefix-check {f(s['prefix_check']['share'])}"
            + (" FLAG<95%" if s["prefix_check"]["flag_under_95"] else "")
        )
    g = body["group_contrast"]
    if g.get("available"):
        typer.echo(
            f"group contrast (explicit - other, {g['tasks']} tasks): {f(g['difference'])} "
            f"CI {g['difference_ci95']}"
        )
    r = body["retest"]
    if r.get("available"):
        typer.echo(
            f"retest ({r['tasks']} tasks, identical usage sequences "
            f"{r['tasks_with_identical_usage_sequence']}): difference {f(r['difference'])}"
        )
    typer.echo(f"usage_unreliable: {body['flags']['usage_unreliable']}")
    typer.echo(f"prefix check under 95%: {body['flags']['prefix_check_under_95']}")
    typer.echo(f"cells computed: {int(fresh)}")
    typer.echo(f"elapsed_s: {elapsed:.1f} PROVISIONAL")
    if est_main is not None:
        typer.echo(f"est_main_s: {est_main:.1f} PROVISIONAL (recorded seconds)")
    typer.echo(f"written: {out.relative_to(RESULTS_DIR.parent)}")


@app.command()
def counterfactual(
    split: str = typer.Option("dev", "--split"),
    datasets: str = typer.Option("mini_v2", "--datasets", help="comma-separated"),
    tokenizer: str = typer.Option("qwen3", "--tokenizer"),
    transforms_opt: str = typer.Option(
        "all", "--transforms", help="comma-separated kinds: elide,window,compact,dynamic,reorder"
    ),
) -> None:
    """E4: total and uncached prompt tokens under counterfactual context transforms."""
    _guarded(split)
    from .experiments import e4_counterfactual as e4
    from .tokens import TokenizerFileError, tokenizers_config

    if split not in ("dev", "main"):
        raise typer.BadParameter("counterfactual requires a single split")
    names = list(dict.fromkeys(d.strip() for d in datasets.split(",")))
    if not set(names).issubset(e4.DATASETS):
        raise typer.BadParameter(f"choose datasets from {e4.DATASETS}")
    if tokenizer not in tokenizers_config():
        raise typer.BadParameter(f"choose a tokenizer from {sorted(tokenizers_config())}")
    kinds = list(e4.KINDS) if transforms_opt == "all" else transforms_opt.split(",")
    if not set(kinds).issubset(e4.KINDS):
        raise typer.BadParameter(f"choose transforms from {e4.KINDS}")
    try:
        doc = e4.run(split, names, tokenizer, kinds, RESULTS_DIR, typer.echo)
    except (OSError, ValueError, TokenizerFileError) as e:
        typer.echo(f"counterfactual failed: {e}", err=True)
        raise typer.Exit(1) from e
    out = RESULTS_DIR / split / "e4_counterfactual.json"
    old = json.loads(out.read_text()) if out.exists() else None
    doc["freeze"] = freeze_hash()
    write_compact_json(out, e4.merge(old, doc))
    typer.echo(f"written: {out.relative_to(RESULTS_DIR.parent)}")


@app.command()
def gap(
    split: str = typer.Option("dev", "--split"),
    datasets: str = typer.Option(
        "sweagent,exgentic_v2,lmcache", "--datasets", help="comma-separated"
    ),
    tokenizer: str = typer.Option("qwen3", "--tokenizer"),
) -> None:
    """E2: exact per-call inputs against the append-only reconstruction of the transcript."""
    _guarded(split)
    from .experiments import e2_gap as e2
    from .tokens import TokenizerFileError, tokenizers_config

    if split not in ("dev", "main"):
        raise typer.BadParameter("gap requires a single split")
    names = list(dict.fromkeys(d.strip() for d in datasets.split(",")))
    if not set(names).issubset(e2.DATASETS):
        raise typer.BadParameter(f"choose datasets from {e2.DATASETS}")
    if tokenizer not in tokenizers_config():
        raise typer.BadParameter(f"choose a tokenizer from {sorted(tokenizers_config())}")
    try:
        doc = e2.run(split, names, tokenizer, RESULTS_DIR, typer.echo)
    except (OSError, ValueError, TokenizerFileError) as e:
        typer.echo(f"gap failed: {e}", err=True)
        raise typer.Exit(1) from e
    out = RESULTS_DIR / split / "e2_gap.json"
    old = json.loads(out.read_text()) if out.exists() else None
    doc["freeze"] = freeze_hash()
    e2.write_json(out, e2.merge(old, doc))
    typer.echo(f"written: {out.relative_to(RESULTS_DIR.parent)}")


@app.command("breaks")
def breaks_cmd(
    split: str = typer.Option("dev", "--split"),
    datasets: str = typer.Option(
        "sweagent,exgentic_v2,lmcache", "--datasets", help="comma-separated"
    ),
    tokenizer: str = typer.Option("qwen3", "--tokenizer"),
) -> None:
    """E3: prefix breaks within a conversation, lost tokens by cause, injection validation."""
    _guarded(split)
    from .experiments import e3_breaks as e3
    from .tokens import TokenizerFileError, tokenizers_config

    if split not in ("dev", "main"):
        raise typer.BadParameter("breaks requires a single split")
    names = list(dict.fromkeys(d.strip() for d in datasets.split(",")))
    if not set(names).issubset(e3.DATASETS):
        raise typer.BadParameter(f"choose datasets from {e3.DATASETS}")
    if tokenizer not in tokenizers_config():
        raise typer.BadParameter(f"choose a tokenizer from {sorted(tokenizers_config())}")
    try:
        doc = e3.run(split, names, tokenizer, RESULTS_DIR, typer.echo)
    except (OSError, ValueError, TokenizerFileError) as e:
        typer.echo(f"breaks failed: {e}", err=True)
        raise typer.Exit(1) from e
    out = RESULTS_DIR / split / "e3_breaks.json"
    old = json.loads(out.read_text()) if out.exists() else None
    doc["freeze"] = freeze_hash()
    e3.write_json(out, e3.merge(old, doc))
    typer.echo(f"written: {out.relative_to(RESULTS_DIR.parent)}")


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def _words(text: str) -> list[str]:
    return list(dict.fromkeys(x.strip() for x in text.split(",") if x.strip()))


@app.command()
def fleet(
    split: str = typer.Option("dev", "--split"),
    dataset: str = typer.Option("mini_v2", "--dataset", help="comma-separated"),
    concurrency: str | None = typer.Option(None, "--concurrency", help="comma-separated"),
    capacity_x: str | None = typer.Option(None, "--capacity-x", help="multiples of W, or inf"),
    policy: str | None = typer.Option(None, "--policy", help="lru,clairvoyant"),
    block: str | None = typer.Option(None, "--block", help="block sizes, comma-separated"),
    ttl: str | None = typer.Option(None, "--ttl", help="seconds, or inf"),
    scope: str | None = typer.Option(None, "--scope", help="global,session"),
    publish: str | None = typer.Option(None, "--publish", help="done,arrive"),
    seeds: int | None = typer.Option(None, "--seeds", min=1, help="at most this many seeds"),
    shard: str | None = typer.Option(
        None, "--shard", help="k/n: compute only shard k of n (1-based) into the work cache"
    ),
) -> None:
    """E6: capacity, eviction, TTL and cross-trajectory sharing on fleets of sessions.

    The tier rules in config/experiments.toml choose the grid cells; the options replace axes,
    so they can only remove cells. With --shard the command computes its share of the cells into
    the work cache and writes no result file; a run without --shard then collects every cell.
    """
    _guarded(split)
    from .experiments import e6_fleet as e6
    from .tokens import TokenizerFileError

    if split not in ("dev", "main"):
        raise typer.BadParameter("fleet requires a single split")
    shard_kn = None
    if shard is not None:
        k, _, n = shard.partition("/")
        if not (k.isdigit() and n.isdigit() and 1 <= int(k) <= int(n)):
            raise typer.BadParameter("--shard is k/n with 1 <= k <= n")
        shard_kn = (int(k) - 1, int(n))
    names = _words(dataset)
    if not set(names).issubset(e6.DATASETS):
        raise typer.BadParameter(f"choose datasets from {e6.DATASETS}")
    full = e6.load_config()
    grid = dict(full)
    if concurrency is not None:
        grid["concurrency"] = _floats(concurrency)
    if capacity_x is not None:
        grid["capacity_x"] = _floats(capacity_x)
    if policy is not None:
        grid["policies"] = _words(policy)
    if block is not None:
        grid["block_sizes"] = [int(b) for b in _words(block)]
    if ttl is not None:
        grid["ttl_s"] = _floats(ttl)
    if scope is not None:
        grid["scopes"] = _words(scope)
    if publish is not None:
        grid["publish"] = _words(publish)
    if seeds is not None:
        grid["max_seeds"] = seeds
    if not set(grid["policies"]) <= {"lru", "clairvoyant"} or not grid["policies"]:
        raise typer.BadParameter("policies are lru and clairvoyant")
    if not set(grid["scopes"]) <= {"global", "session"} or "global" not in grid["scopes"]:
        raise typer.BadParameter("scopes are global and session, and global is required")
    if not set(grid["publish"]) <= {"done", "arrive"} or not grid["publish"]:
        raise typer.BadParameter("publish settings are done and arrive")
    opts = {
        "grid": grid,
        "full_grid": full,
        "concurrency": grid["concurrency"],
        "block_sizes": grid["block_sizes"],
        "cache_key": {k: e6._jsonable(v) for k, v in grid.items()},
        "shard": shard_kn,
    }
    try:
        doc = e6.run(split, names, opts, RESULTS_DIR, typer.echo)
    except (OSError, ValueError, TokenizerFileError) as e:
        typer.echo(f"fleet failed: {e}", err=True)
        raise typer.Exit(1) from e
    failed = False
    labels = {
        "global_unbounded_arrive_vs_lcp_over_earlier_requests": "check unbounded global row "
        "(publish=arrive) vs longest match over all earlier requests",
        "session_unbounded_arrive_vs_e1_best_scope": "check unbounded session row "
        "(publish=arrive) vs E1 best scope",
        "session_vs_e1_census_json": "check unbounded session row vs results e1_census.json",
    }
    for key, label in labels.items():
        n, bad = doc["checks"][key]
        if not n:
            typer.echo(f"{label}: not run")
            failed |= key != "session_vs_e1_census_json" and shard_kn is None
        elif bad:
            typer.echo(f"{label}: FAILED ({bad} of {n} fleets differ)")
            failed = True
        else:
            typer.echo(f"{label}: ok ({n} fleets, tolerance 0)")
    typer.echo(f"rows with overflow_blocks: {doc['rows_with_overflow_counts']}")
    for b, t in doc["throughput"].items():
        typer.echo(
            f"simulated requests per second: {t['requests_per_s']:.0f} at B={b} "
            f"({t['requests_simulated']} requests in {t['sim_s']:.1f} s) PROVISIONAL"
        )
    for ds, calib in (doc.get("calibration_by_dataset") or {}).items():
        for b, v in calib["per_block_size"].items():
            typer.echo(
                f"calibration B={b} ({ds}): {v['sim_requests_per_s']:.0f} simulated requests per "
                f"second, {v['fleet_s_per_request'] * 1e3:.3f} ms per request per fleet over "
                f"{len(v['settings'])} settings PROVISIONAL"
            )
    est = doc["estimate_main"]
    if est:
        for ds, n in est["grid_cells"].items():
            typer.echo(
                f"grid cells per {ds} cell: core {n.get('core', 0)} "
                f"sensitivity {n.get('sensitivity', 0)}"
            )
        for ds, d in est["datasets"].items():
            parts = " ".join(f"{k} {v:.1f}" for k, v in d["added_s"].items())
            typer.echo(
                f"est_main worker-s {ds} (costs of {d['calibrated_on']}): core {d['core_s']:.1f} "
                f"sensitivity {d['sensitivity_s']:.1f} prepare {d['prepare_s']:.1f} "
                f"added {parts} PROVISIONAL"
            )
        for tier, sec in est["by_tier"].items():
            typer.echo(f"est_main_s {tier}: {sec:.1f} PROVISIONAL")
        sizes = est["max_sessions"]
        verdict = "within budget" if est["within_budget"] else "OVER BUDGET"
        typer.echo(
            f"est_main_s total: {est['est_main_s']:.1f} PROVISIONAL (tiered E6 grid of "
            f"2026-12-18, max_sessions {sizes['recorded']} recorded / {sizes['synthetic']} "
            f"synthetic, {est['workers']} workers, budget {est['budget_s']} s: {verdict})"
        )
        for group, sec in est["added"].items():
            typer.echo(
                f"est_main_s {group} (added 2026-12-19, not budgeted): {sec:.1f} PROVISIONAL"
            )
        typer.echo(f"est_main_s with added rows: {est['est_main_s_with_added']:.1f} PROVISIONAL")
    if shard_kn is not None:
        typer.echo(
            f"shard {shard_kn[0] + 1}/{shard_kn[1]}: cells computed: {doc['cells_computed']}"
        )
        typer.echo(f"elapsed_s: {doc['elapsed_s']:.1f} PROVISIONAL")
        if failed:
            raise typer.Exit(1)
        return
    typer.echo(f"cells computed: {doc['cells_computed']}")
    typer.echo(f"elapsed_s: {doc['elapsed_s']:.1f} PROVISIONAL")
    out = RESULTS_DIR / split / "e6_fleet.json"
    old = json.loads(out.read_text()) if out.exists() else None
    doc["freeze"] = freeze_hash()
    if split == "main":
        tables = RESULTS_DIR / split / "e6"
        e6.write_tables(doc["cells"], tables)
        merged = e6.finish_main(e6.merge(old, e6.slim(doc)), tables)
        write_compact_json(out, merged)
        typer.echo(
            f"written: {tables.relative_to(RESULTS_DIR.parent)}/ "
            f"({len(merged['rows_files'])} CSV files)"
        )
    else:
        e6.write_json(out, e6.merge(old, doc))
    typer.echo(f"written: {out.relative_to(RESULTS_DIR.parent)}")
    if failed:
        raise typer.Exit(1)


REPLAY_DIR_NAME = "replay"


def _replay_default(name: str) -> Path:
    return cache_root() / REPLAY_DIR_NAME / name


@app.command("replay-export")
def replay_export(
    set_name: str = typer.Option("rs1", "--set", help="rs1 (closed loop) or rs2 (fleet)"),
    split: str = typer.Option("dev", "--split"),
    cut: int | None = typer.Option(
        None,
        "--cut",
        min=1,
        help="drop a session's calls from the first prompt longer than this (rs1: 6000)",
    ),
    token_budget: int = typer.Option(400_000, "--token-budget", min=1),
    seed: int = typer.Option(20261214, "--seed"),
    out: str = typer.Option("", "--out", help="trace path (.jsonl.gz)"),
    source: str = typer.Option("", "--from", help="rs2: the RS1 trace it is drawn from"),
) -> None:
    """E7: write a replay trace in slipstream.replay/v1 plus its meta file."""
    _guarded(split)
    from .engines import replay_format as rf
    from .tokens import TokenizerFileError

    if set_name not in ("rs1", "rs2"):
        raise typer.BadParameter("--set is rs1 or rs2")
    if split not in ("dev", "main"):
        raise typer.BadParameter("replay-export requires a single split")
    path = Path(out).expanduser() if out else _replay_default(f"{set_name}_{split}.jsonl.gz")
    t0 = time.perf_counter()
    if set_name == "rs2":
        rs1 = Path(source).expanduser() if source else _replay_default(f"rs1_{split}.jsonl.gz")
        try:
            meta = rf.export_rs2(rs1, split, cut=cut or rf.RS2_CUT, seed=seed, out=path)
        except (OSError, ValueError, TokenizerFileError) as e:
            typer.echo(f"replay-export failed: {e}", err=True)
            raise typer.Exit(1) from e
        f = meta["fleet"]
        limits = ", ".join(f"{k} {v}" for k, v in f["cache_limits_blocks"].items())
        typer.echo(
            f"rs2: sessions {f['sessions']} (wanted {f['sessions_wanted']}) concurrency "
            f"{f['concurrency']} cut {f['cut']} calls {f['calls']} prompt tokens "
            f"{f['prompt_tokens']} new {f['new_prompt_tokens']}"
        )
        typer.echo(
            f"W {f['w_tokens']:.0f} tokens; cache limits in blocks: {limits}; span "
            f"{f['span_s']:.0f} s (stretch {f['stretch']:.3f})"
        )
        typer.echo(f"lines validated against slipstream.replay/v1: {meta['calls']}, invalid: 0")
        typer.echo(f"written: {path}")
        return
    try:
        meta = rf.export_rs1(
            split, cut=cut or 6000, budget=token_budget, seed=seed, out=path, echo=typer.echo
        )
    except (OSError, ValueError, TokenizerFileError) as e:
        typer.echo(f"replay-export failed: {e}", err=True)
        raise typer.Exit(1) from e
    for cell, c in meta["cells"].items():
        typer.echo(
            f"  {cell}: sessions {c['sessions']} calls {c['calls']} prompt tokens "
            f"{c['prompt_tokens']} new {c['new_prompt_tokens']} prefix breaks "
            f"{c['prefix_breaks']} empty after cut {c.get('sessions_empty_after_cut', 0)}"
        )
    el = meta["elision_rule"]
    typer.echo(
        f"elision cell {el['cell']}: calls {el['calls']} breaks {el['breaks']} (needs "
        f"{el.get('min_calls')} and {el.get('min_breaks')}): {'met' if el['met'] else 'NOT met'}"
        f"{' after redraw' if meta['redrawn'] else ''}"
    )
    rs = meta["resend_rule"]
    typer.echo(
        f"resend calls (whole prompt inside an earlier prompt plus output): {rs['calls']} (needs "
        f"{rs['min_calls']}, sessions added past the budget {rs['sessions_added']}): "
        f"{'met' if rs['met'] else 'NOT met'}"
    )
    ar = meta["aligned_resend_rule"]
    typer.echo(
        f"resend calls with a prompt of whole {rf.ALIGNED_BLOCK}-token blocks: {ar['calls']} "
        f"(needs {ar['min_calls']}, sessions added past the budget {ar['sessions_added']}): "
        f"{'met' if ar['met'] else 'NOT met'}"
    )
    typer.echo(
        f"sessions {meta['sessions']} calls {meta['calls']} prompt tokens {meta['prompt_tokens']} "
        f"new prompt tokens {meta['new_prompt_tokens']} (budget {token_budget})"
    )
    typer.echo(f"lines validated against slipstream.replay/v1: {meta['calls']}, invalid: 0")
    typer.echo(f"elapsed_s: {time.perf_counter() - t0:.1f} PROVISIONAL")
    typer.echo(f"written: {path}")
    typer.echo(f"written: {rf.meta_path(path)}")


def _engine_paths(trace: Path | str, engine: str) -> tuple[Path, Path]:
    base = str(trace)
    return Path(f"{base}.{engine}.report.jsonl"), Path(f"{base}.{engine}.summary.json")


def _run_name(engine: str, runner: str, cache: str, limit: str = "", pilot: int | None = None):
    """The part of a report's name that keeps fake and real engines, cache off and on, cache
    limits (RS2) and pilots apart."""
    name = f"{engine}-{runner}" if engine == "slipstream" else engine
    name += "-off" if cache == "off" else ""
    name += f"-cap{limit}" if limit else ""
    return name if pilot is None else f"{name}-pilot{pilot}"


def _heartbeat(path: Path, calls: int) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"calls": calls, "t": time.time()}) + "\n")


@app.command("replay-run")
def replay_run(
    engine: str = typer.Option(..., "--engine", help="mlx, stub or slipstream"),
    trace: str = typer.Option("", "--trace", help="trace path (default: rs1_dev in the cache)"),
    max_bytes: int = typer.Option(
        1_200_000_000, "--max-bytes", help="mlx: LRUPromptCache max_bytes"
    ),
    max_size: int = typer.Option(10, "--max-size", help="mlx: LRUPromptCache max_size"),
    prefill_step: int = typer.Option(512, "--prefill-step", help="mlx: prefill chunk"),
    pilot_sessions: int | None = typer.Option(
        None, "--pilot-sessions", min=1, help="replay only the first N sessions"
    ),
    block_size: int = typer.Option(16, "--block-size", help="stub and slipstream"),
    kv_blocks: int | None = typer.Option(None, "--kv-blocks", help="slipstream"),
    cache_blocks: int | None = typer.Option(
        None, "--cache-blocks", help="stub and slipstream: cap on unreferenced cached blocks"
    ),
    runner: str = typer.Option("fake", "--runner", help="slipstream: fake or mlx"),
    cache: str = typer.Option("on", "--cache", help="on, or off (no prefix reuse)"),
    slipstream_dir: str | None = typer.Option(None, "--slipstream-dir"),
    out_prefix: str = typer.Option(
        "", "--out-prefix", help="write <prefix>.report.jsonl and <prefix>.summary.json"
    ),
    progress: str = typer.Option("", "--progress", help="heartbeat file, a line per call"),
) -> None:
    """E7: replay a trace on an engine; write its report and summary next to the trace."""
    from .engines import replay_format as rf

    path = Path(trace).expanduser() if trace else _replay_default("rs1_dev.jsonl.gz")
    meta = json.loads(rf.meta_path(path).read_text(encoding="utf-8"))
    _guarded(meta["split"])
    lines = list(rf.read_jsonl(path))
    if cache not in ("on", "off"):
        raise typer.BadParameter("--cache is on or off")
    fleet = meta["set"] == "rs2"
    if fleet and engine != "slipstream":
        raise typer.BadParameter("rs2 is a fleet set for slipstream only")
    limit = str(cache_blocks if cache_blocks is not None else "none") if fleet else ""
    name = _run_name(engine, runner, cache, limit, pilot_sessions)
    report, summary_path = _engine_paths(path, name)
    if out_prefix:
        report = Path(f"{out_prefix}.report.jsonl")
        summary_path = Path(f"{out_prefix}.summary.json")
    beat = Path(progress) if progress else None
    for p in (report, summary_path):  # a failed run must not leave the last run's files in place
        if p.exists():
            p.replace(p.with_name(p.name + ".old"))
    t0 = time.perf_counter()
    if engine == "mlx":
        from .engines import mlx_oracle
        from .fetch import model_dir
        from .tokens import sha256_of, tokenizers_config

        mdir = model_dir("qwen3_0_6b_4bit")
        want = tokenizers_config()["qwen3"]["sha256"]["tokenizer.json"]
        if sha256_of(mdir / "tokenizer.json") != want or meta["tokenizer_sha256"] != want:
            typer.echo("replay model tokenizer differs from the trace tokenizer", err=True)
            raise typer.Exit(1)
        rows, summary = mlx_oracle.run_mlx(
            lines,
            mdir,
            max_size=max_size,
            max_bytes=max_bytes,
            prefill_step=prefill_step,
            echo=typer.echo,
            limit_sessions=pilot_sessions,
            cache=cache == "on",
            on_call=None if beat is None else lambda n: _heartbeat(beat, n),
        )
    elif engine == "stub":
        from .engines import stub

        if pilot_sessions is not None:
            raise typer.BadParameter("--pilot-sessions is for engines that take time")
        evict = "lru" if cache == "on" else "none"
        rows = stub.replay(lines, block_size=block_size, cache_blocks=cache_blocks, evict=evict)
        summary = {
            "engine": "cachetrace-stub",
            "config": {"block_size": block_size, "cache_blocks": cache_blocks, "evict": evict},
            "provisional": True,
        }
    elif engine == "slipstream":
        from .engines import slipstream

        if pilot_sessions is not None:
            raise typer.BadParameter("--pilot-sessions is for the mlx engine")
        try:
            _, summary, rows = slipstream.run(
                path,
                path.parent / f"{path.name}.{name}-work",
                slipstream_dir=slipstream_dir,
                progress=beat,
                runner=runner,
                block_size=block_size,
                kv_blocks=kv_blocks,
                cache_blocks=cache_blocks,
                evict="lru" if cache == "on" else "none",
                timing="arrival" if fleet else "closed",
            )
        except (ValueError, RuntimeError) as e:
            typer.echo(f"replay-run failed: {e}", err=True)
            raise typer.Exit(1) from e
    else:
        raise typer.BadParameter("engine is mlx, stub or slipstream")
    summary["trace"] = path.name
    summary["pilot_sessions"] = pilot_sessions
    report.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cached = sum(r["cached_tokens"] for r in rows)
    computed = sum(r["computed_tokens"] for r in rows)
    typer.echo(
        f"{engine}: sessions {len({r['session_id'] for r in rows})} calls {len(rows)} cached "
        f"{cached} computed {computed}"
    )
    if "mlx_peak_memory_bytes" in summary:
        typer.echo(f"mlx peak memory: {summary['mlx_peak_memory_bytes']} bytes PROVISIONAL")
    typer.echo(f"elapsed_s: {time.perf_counter() - t0:.1f} PROVISIONAL")
    typer.echo(f"written: {report}")
    typer.echo(f"written: {summary_path}")


def _find_report(path: Path, engine: str, runner: str, cache: str) -> str:
    """Report name for replay-compare; without --runner, the newest slipstream report."""
    names = [_run_name(engine, r, cache) for r in ([runner] if runner else ["fake", "mlx"])]
    have = [n for n in dict.fromkeys(names) if _engine_paths(path, n)[0].exists()]
    if not have:
        want = _engine_paths(path, names[-1])[0]
        typer.echo(f"no report for {engine}: run replay-run first ({want})", err=True)
        raise typer.Exit(1)
    return max(have, key=lambda n: _engine_paths(path, n)[0].stat().st_mtime)


@app.command("replay-compare")
def replay_compare(
    engine: str = typer.Option(..., "--engine", help="mlx, stub or slipstream"),
    trace: str = typer.Option("", "--trace", help="trace path (default: rs1_dev in the cache)"),
    negative_controls: bool = typer.Option(False, "--negative-controls"),
    runner: str = typer.Option("", "--runner", help="slipstream: fake or mlx (default: newest)"),
    cache: str = typer.Option("on", "--cache", help="on or off"),
) -> None:
    """E7: engine cached tokens against the prediction, call by call; results JSON."""
    from .engines import replay_format as rf
    from .experiments import e7_replay as e7
    from .experiments.e1_census import write_json

    path = Path(trace).expanduser() if trace else _replay_default("rs1_dev.jsonl.gz")
    meta = json.loads(rf.meta_path(path).read_text(encoding="utf-8"))
    split = meta["split"]
    _guarded(split)
    if meta["set"] == "rs2":
        _compare_rs2(path, meta)
        return
    name = _find_report(path, engine, runner, cache)
    report, summary_path = _engine_paths(path, name)
    lines = list(rf.read_jsonl(path))
    rows = list(rf.read_jsonl(report))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    bad = e7.incomplete_calls(lines, rows)
    if bad:
        typer.echo(f"{len(bad)} failed or incomplete call(s), first: {bad[0]}", err=True)
        raise typer.Exit(1)
    records = rf.records_from_report(rows)
    body, predicted = e7.check_run(engine, lines, rows, summary, negative_controls)
    simulated = any(r.get("simulated") for r in rows)
    typer.echo(f"report: {name}{' (simulated)' if simulated else ''}")
    for text in e7.check_lines(body):
        typer.echo(text)
    fit = e7.timing_fit(records)
    fit["simulated"] = simulated
    if fit.get("available"):
        typer.echo(
            f"timing fit (held out): R^2 prefill {fit['prefill']['r2_heldout']:.4f} MAPE "
            f"{fit['prefill']['mape_heldout']:.4f} | baseline prompt R^2 "
            f"{fit['baseline_prompt']['r2_heldout']:.4f} "
            f"{'SIMULATED' if fit['simulated'] else 'PROVISIONAL'}"
        )
    doc = {
        "experiment": "e7_replay",
        "engine": engine,
        "split": split,
        "commit": _git_commit(),
        "trace": path.name,
        "trace_sha256": e7.sha256(path),
        "trace_meta": e7.trace_meta(meta),
        "engine_summary": {k: v for k, v in summary.items() if k != "trace"},
        **body,
        "timing_fit": fit,
        "per_call": e7.per_call(lines, records, predicted),
    }
    out = RESULTS_DIR / split / f"e7_replay_{name}.json"
    write_json(out, doc)
    typer.echo(f"written: {out.relative_to(RESULTS_DIR.parent)}")
    if e7.check_failed(body):
        raise typer.Exit(1)


def _compare_rs2(path: Path, meta: dict) -> None:
    """Print, per cache limit with a report, the share of calls inside the publish bracket."""
    from .engines import replay_format as rf
    from .experiments import e7_replay as e7

    lines = list(rf.read_jsonl(path))
    seen = 0
    for label, blocks in meta["fleet"]["cache_limits_blocks"].items():
        limit = "none" if blocks is None else str(blocks)
        for runner in ("fake", "mlx"):
            report, summary = _engine_paths(path, _run_name("slipstream", runner, "on", limit))
            if not report.exists():
                continue
            seen += 1
            rows = list(rf.read_jsonl(report))
            b = e7.check_bracket(lines, rows, json.loads(summary.read_text(encoding="utf-8")))
            typer.echo(f"{runner} {e7.bracket_line(label, blocks, b)}")
    if not seen:
        typer.echo("no rs2 report: run replay-run --engine slipstream on this trace", err=True)
        raise typer.Exit(1)


quiet_app = typer.Typer(no_args_is_help=True, help="E7: the detached quiet-machine run.")
app.add_typer(quiet_app, name="replay-quiet")
SPLIT_OPTION = typer.Option("dev", "--split", help="main: the quiet run; dev: a rehearsal")
MAX_LOAD_OPTION = typer.Option(None, "--max-load", help="dev only: the rehearsal's load gate")


def _quiet_setup(split: str, max_load: float | None = None):
    """(run directory, settings) of a split; only a rehearsal may choose its load gate."""
    from .engines import quiet

    if split not in ("dev", "main"):
        raise typer.BadParameter("--split is dev or main")
    _guarded(split)
    root = quiet.root_of(cache_root(), split)
    if split == "main":
        if max_load is not None:
            raise typer.BadParameter("the main run keeps the registered load gate")
        return root, quiet.Settings()
    saved = quiet.read_json(root / "settings.json")
    return root, quiet.rehearsal(
        quiet.Settings(), max_load or (saved or {}).get("max_load", quiet.Settings().max_load)
    )


@quiet_app.command("launch")
def quiet_launch(
    split: str = SPLIT_OPTION,
    slipstream_dir: str | None = typer.Option(None, "--slipstream-dir"),
    max_load: float | None = MAX_LOAD_OPTION,
) -> None:
    """Start or resume the run, detached."""
    import sys

    from .engines import quiet, slipstream

    root, s = _quiet_setup(split, max_load)
    root.mkdir(parents=True, exist_ok=True)
    if quiet.status(root, s)["running"]:
        typer.echo("already running", err=True)
        raise typer.Exit(1)
    folder = str(slipstream.resolve_dir(slipstream_dir).resolve())
    argv = [sys.executable, "-m", "cachetrace.cli", "replay-quiet", "run", "--split", split]
    argv += ["--slipstream-dir", folder]
    if split == "dev":
        argv += ["--max-load", str(s.max_load)]
    pid = quiet.launch(root, argv)
    typer.echo(f"started pid {pid}, log {root / 'job.log'}")


@quiet_app.command("run")
def quiet_run(
    split: str = SPLIT_OPTION,
    slipstream_dir: str | None = typer.Option(None, "--slipstream-dir"),
    max_load: float | None = MAX_LOAD_OPTION,
) -> None:
    """The job itself in the foreground (``launch`` starts this one detached)."""
    import os
    import signal
    import sys

    from .engines import quiet, slipstream
    from .tokens import tokenizers_config

    root, s = _quiet_setup(split, max_load)
    if split == "main" and os.nice(0) != 0:
        typer.echo(f"refused: running at nice {os.nice(0)}, use launch", err=True)
        raise typer.Exit(2)
    folder = str(slipstream.resolve_dir(slipstream_dir).resolve())
    want = tokenizers_config()["qwen3"]["sha256"]["tokenizer.json"]
    if slipstream.tokenizer_sha256(folder) != want:
        typer.echo("slipstream's tokenizer differs from the trace tokenizer", err=True)
        raise typer.Exit(1)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # lets the watchdog end the engine
    if sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())])
    name = "rs1_dev_c12000" if split == "dev" else "rs1_main"
    rs1, rs2 = _replay_default(f"{name}.jsonl.gz"), _replay_default(f"rs2_{split}.jsonl.gz")
    quiet.prepare(root, s, split, rs1, rs2)
    code = quiet.run_all(
        root,
        s,
        command=lambda run, prefix, progress: quiet.replay_command(
            run, s, root, prefix, progress, folder
        ),
        echo=lambda text: print(text, flush=True),
    )
    raise typer.Exit(code)


@quiet_app.command("status")
def quiet_status(split: str = SPLIT_OPTION) -> None:
    """One line per run, then ``complete`` or ``not complete``."""
    from .engines import quiet

    root, s = _quiet_setup(split)
    st = quiet.status(root, s)
    for run_id, r in st["records"].items():
        if r is not None:
            typer.echo(
                f"  {run_id}: {r['wall_s']:.0f} s, load {r['load_before'][0]:.2f} before, "
                f"{r['load_after'][0]:.2f} after, own CPU {r['cpu_s'] / r['wall_s']:.2f}, "
                f"attempts {r['attempts']}, waited "
                f"{r['waited_s']:.0f} s{'' if r['gate_ok'] else ', LOAD GATE FAILED'}"
            )
    if st["current"] and st["running"]:
        c = st["current"]
        typer.echo(f"  now: {c['id']}, call {c['calls']} of {c['of']}")
    typer.echo(f"runs done {st['done']} of {st['runs']}, job {'alive' if st['running'] else 'not'}")
    if st["last_stop"] and not st["running"]:
        typer.echo(f"last stop: {st['last_stop']}")
    typer.echo(st["state"])


@quiet_app.command("stop")
def quiet_stop(split: str = SPLIT_OPTION) -> None:
    """End the job and its engine; finished runs are kept."""
    from .engines import quiet

    gone = quiet.stop(_quiet_setup(split)[0])
    typer.echo("stopped" if gone else "still running")
    raise typer.Exit(0 if gone else 1)


@quiet_app.command("build")
def quiet_build(
    split: str = SPLIT_OPTION,
    slipstream_dir: str | None = typer.Option(
        None,
        "--slipstream-dir",
        envvar="CACHETRACE_SLIPSTREAM_DIR",
        help="compares the engine source if runs had different slipstream commits",
    ),
) -> None:
    """Write results/<split>/e7_replay.json from a complete run and print its checks."""
    from .engines import slipstream
    from .experiments import e7_replay as e7

    root, s = _quiet_setup(split)
    source = partial(slipstream.engine_source, slipstream_dir) if slipstream_dir else None
    doc = e7.build_result(root, s, split, source)
    doc = {"freeze": freeze_hash(), "commit": _git_commit(), "seed": s.seed, **doc}
    for engine, e in doc["engines"].items():
        typer.echo(f"{engine} RS1")
        for text in e7.check_lines(e):
            typer.echo(f"  {text}")
        t = e["timing"]
        fit, sv = t["fits"]["cache_on"], t["saving"]
        typer.echo(
            f"  TTFT on prefill tokens, held out: R^2 {fit['prefill']['r2_heldout']:.4f} MAPE "
            f"{fit['prefill']['mape_heldout']:.4f}; on prompt tokens R^2 "
            f"{fit['baseline_prompt']['r2_heldout']:.4f}"
        )
        typer.echo(
            f"  saving predicted over measured {sv['ratio_predicted_to_measured']:.4f} on "
            f"{sv['calls']} calls; spread of 3 repetitions, median: off "
            f"{t['spread']['cache_off']['median']:.4f}, on {t['spread']['cache_on']['median']:.4f}"
            f"; power: {t['power'] or 'not recorded'}"
        )
    for r in doc["rs2"]:
        typer.echo(e7.bracket_line(r["limit"], r["cache_blocks"], r))
    ld = doc["load"]
    typer.echo(
        f"load before timed runs at most {ld['max_before_timed']:.2f}, after "
        f"{ld['max_after_timed']:.2f} (limit {ld['limit']})"
    )
    for p in doc["problems"]:
        typer.echo(f"problem: {p}")
    typer.echo(f"provisional: {str(doc['provisional']).lower()}")
    out = RESULTS_DIR / split / "e7_replay.json"
    write_compact_json(out, doc)
    typer.echo(f"written: {out.relative_to(RESULTS_DIR.parent)}")
    if any(e7.check_failed(e) for e in doc["engines"].values()):
        raise typer.Exit(1)


@app.command("transform-check")
def transform_check(
    dataset: str = typer.Option("sweagent", "--dataset"),
    entry: str = typer.Option("20250511_sweagent_lm_32b", "--entry"),
    split: str = typer.Option("dev", "--split"),
) -> None:
    """Oracle 10: the elision transform against a scaffold's own exact per-step inputs."""
    _guarded(split)
    from . import transforms
    from .experiments.e1_census import write_json

    if split not in ("dev", "main"):
        raise typer.BadParameter("transform-check requires a single split")
    diffs: Counter[str] = Counter()
    calls = exact = extra = n = 0
    differing = []
    config = None
    try:
        for t in iter_dataset(dataset, split):
            if t.flags.get("entry") != entry:
                continue
            r = transforms.check_against_exact(t)
            cfg = {"keep_last": r["keep_last"], "polling": r["polling"]}
            if config not in (None, cfg):
                raise ValueError(f"processor settings differ within the entry: {config} {cfg}")
            config = cfg
            n += 1
            calls += r["calls"]
            exact += r["message_exact"]
            extra += r["extra_reconstructed_calls"]
            diffs.update(r["differences"])
            if r["differences"]:
                differing.append(
                    {
                        "traj_id": t.traj_id,
                        "calls": r["calls"],
                        "message_exact": r["message_exact"],
                        "first_differing_call": r["first_differing_call"],
                        "differences": r["differences"],
                    }
                )
    except (OSError, ValueError) as e:
        typer.echo(f"transform-check failed: {e}", err=True)
        raise typer.Exit(1) from e
    if not n:
        typer.echo(f"no {split} trajectories for {dataset}/{entry}", err=True)
        raise typer.Exit(1)
    share = exact / calls if calls else 0.0
    threshold = 0.99
    typer.echo(f"trajectories: {n} processor: last_n_observations {config}")
    typer.echo(f"calls: {calls}, message-exact: {exact}")
    typer.echo(f"share message-exact: {share:.4f} (target {threshold})")
    typer.echo(f"differences by type: {dict(sorted(diffs.items()))}")
    typer.echo(f"extra reconstructed calls (not in the exact trace): {extra}")
    doc = {
        "check": "transform_check",
        "split": split,
        "freeze": freeze_hash(),
        "seed": None,
        "dataset_revisions": {
            dataset: dataset_config(dataset).get("revision", "S3 ETag per file in manifest.jsonl")
        },
        "dataset": dataset,
        "entry": entry,
        "commit": _git_commit(),
        "transform": "elide_observations",
        "processor": config,
        "trajectories": n,
        "calls": calls,
        "message_exact": exact,
        "share": share,
        "threshold": threshold,
        "transform_validated": share >= threshold,
        "differences": dict(sorted(diffs.items())),
        "extra_reconstructed_calls": extra,
        "trajectories_with_differences": differing,
    }
    out = RESULTS_DIR / split / "transform_check.json"
    write_json(out, doc)
    typer.echo(f"transform_validated: {str(doc['transform_validated']).lower()}")
    typer.echo(f"written: {out.relative_to(RESULTS_DIR.parent)}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
