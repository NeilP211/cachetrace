"""Manifest-driven downloads with per-file, per-dataset and total byte caps.

A fetch is always planned from public listings first. Files larger than the per-file cap are
never opened. Every downloaded file gets a manifest row (url, etag, bytes, sha256, fetched_at).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import cache_root, datasets_config

S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


class CapExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int
    etag: str


@dataclass
class PlanItem:
    entry: str
    iid: str
    url: str
    size: int
    etag: str
    path: str  # relative to the cache root
    sha256: str | None = None  # expected content hash, when the listing publishes one
    row_group: int | None = None  # set for a row group read out of a remote parquet file
    rows: int | None = None  # rows in that row group (from the file footer)


def user_agent() -> str:
    return datasets_config().get("global", {}).get("user_agent", "Mozilla/5.0")


def http_get(url: str, max_bytes: int | None = None, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent()})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if max_bytes is None:
            return r.read()
        data = r.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise CapExceeded(f"{url}: body larger than per-file cap {max_bytes}")
        return data


def s3_list(
    bucket_url: str, prefix: str, get: Callable[[str], bytes] = http_get
) -> list[ObjectInfo]:
    """List every object under a prefix of a public bucket (ListObjectsV2, paginated)."""
    out: list[ObjectInfo] = []
    token = None
    while True:
        q = {"list-type": "2", "max-keys": "1000", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(get(bucket_url + "?" + urllib.parse.urlencode(q)))
        for c in root.iter(S3_NS + "Contents"):
            out.append(
                ObjectInfo(
                    key=c.findtext(S3_NS + "Key"),
                    size=int(c.findtext(S3_NS + "Size")),
                    etag=(c.findtext(S3_NS + "ETag") or "").strip('"'),
                )
            )
        if (root.findtext(S3_NS + "IsTruncated") or "false") != "true":
            break
        token = root.findtext(S3_NS + "NextContinuationToken")
        if not token:
            break
    return out


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- selection


@dataclass
class Selection:
    common: list[str]  # ids present in every entry, sorted by sha1(iid)
    over_cap: list[str]  # common ids with at least one file over the per-file cap
    eligible: list[str]  # common minus over_cap, sorted by sha1(iid)
    selected: list[str]  # first n of eligible
    over_cap_in_first: int  # over_cap ids among the first n + 10 common ids (risk R12)


def select_ids(sizes: dict[str, dict[str, int]], n: int, per_file_cap: int) -> Selection:
    """Ids present in all entries with every file <= cap; take the n lowest sha1(iid)."""
    entries = list(sizes)
    common = set(sizes[entries[0]])
    for e in entries[1:]:
        common &= set(sizes[e])
    order = sorted(common, key=sha1_hex)
    over = [i for i in order if any(sizes[e][i] > per_file_cap for e in entries)]
    over_set = set(over)
    eligible = [i for i in order if i not in over_set]
    first = order[: n + 10]
    return Selection(order, over, eligible, eligible[:n], sum(1 for i in first if i in over_set))


def iid_sizes(objs: Iterable[ObjectInfo]) -> dict[str, ObjectInfo]:
    """Map instance id to its .traj.json object (layout trajs/<iid>/<iid>.traj.json)."""
    out = {}
    for o in objs:
        if not o.key.endswith(".traj.json"):
            continue
        parts = o.key.split("/")
        iid = parts[-1][: -len(".traj.json")]
        if len(parts) >= 2 and parts[-2] != iid:
            raise ValueError(f"unexpected layout: {o.key}")
        out[iid] = o
    return out


HF_BASE = "https://huggingface.co"


def hf_tree(
    repo: str,
    revision: str,
    path: str,
    get: Callable[[str], bytes] = http_get,
    repo_type: str = "datasets",
) -> list[dict]:
    """List one directory of a Hugging Face repo (dataset or model) at a pinned revision."""
    url = f"{HF_BASE}/api/{repo_type}/{repo}/tree/{revision}" + (f"/{path}" if path else "")
    out = json.loads(get(url))
    if not isinstance(out, list):
        raise RuntimeError(f"unexpected tree listing for {url}")
    return out


def plan_hf_files(name: str, cfg: dict, lister: Callable[..., list[dict]] | None = None) -> dict:
    """Plan the requested files of one directory of a pinned HF dataset revision.

    The listing's LFS oid is the sha256 of the file; it is the revision tag of each file and is
    checked after download. The file count and byte total must equal the configured values.
    """
    lister = lister or hf_tree
    repo, rev, path = cfg["repo"], cfg["revision"], cfg["path"]
    suffix = cfg.get("suffix", "")
    rows = [r for r in lister(repo, rev, path) if r.get("type") == "file"]
    if "files" in cfg:
        wanted = {f"{path}/{filename}" for filename in cfg["files"]}
        rows = [r for r in rows if r["path"] in wanted]
        if {r["path"] for r in rows} != wanted:
            raise RuntimeError(f"{name}: pinned files missing from listing")
    rows = sorted((r for r in rows if r["path"].endswith(suffix)), key=lambda r: r["path"])
    cap = cfg["per_file_cap_bytes"]
    items: list[PlanItem] = []
    over: list[str] = []
    for r in rows:
        lfs = r.get("lfs") or {}
        fname = r["path"].rsplit("/", 1)[-1]
        if r["size"] > cap:
            over.append(fname)
            continue
        items.append(
            PlanItem(
                entry=path,
                iid=fname,
                url=f"{HF_BASE}/datasets/{repo}/resolve/{rev}/{r['path']}",
                size=int(r["size"]),
                etag=lfs.get("oid") or r.get("oid", ""),
                path=f"raw/{name}/{fname}",
                sha256=lfs.get("oid"),
            )
        )
    planned = sum(it.size for it in items)
    if over:
        raise CapExceeded(f"{name}: files over the per-file cap {cap}: {over}")
    if planned > cfg["cap_bytes"]:
        raise CapExceeded(f"{name}: planned {planned} bytes over dataset cap {cfg['cap_bytes']}")
    exp_files, exp_bytes = cfg.get("expected_files"), cfg.get("expected_bytes")
    if exp_files is not None and len(items) != exp_files:
        raise RuntimeError(f"{name}: listing has {len(items)} files, expected {exp_files}")
    if exp_bytes is not None and planned != exp_bytes:
        raise RuntimeError(f"{name}: listing has {planned} bytes, expected {exp_bytes}")
    return {
        "dataset": name,
        "planned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "entries": [path],
        "repo": repo,
        "revision": rev,
        "per_file_cap_bytes": cap,
        "listed_files": {path: len(rows)},
        "selected": [it.iid for it in items],
        "missing": {},
        "over_cap_in_entry": {},
        "planned_bytes": planned,
        "items": [asdict(it) for it in items],
    }


def plan_sweagent(name: str, cfg: dict, lister: Callable[[str, str], list[ObjectInfo]]) -> dict:
    """Select each entry independently, preserving the listed flat or nested S3 key."""
    cap = cfg["per_file_cap_bytes"]
    listed, selected, over, sizes = {}, {}, {}, {}
    items = []
    for entry, count in cfg["entries"].items():
        prefix = cfg["prefix_template"].format(entry=entry)
        objects = {}
        for obj in lister(cfg["bucket_url"], prefix):
            if not obj.key.endswith(".traj"):
                continue
            iid = obj.key.rsplit("/", 1)[-1].removesuffix(".traj")
            if iid in {"", ".", ".."} or obj.key not in (
                f"{prefix}{iid}.traj",
                f"{prefix}{iid}/{iid}.traj",
            ):
                raise ValueError(f"unexpected trajectory layout: {obj.key}")
            if iid in objects:
                raise ValueError(f"duplicate trajectory for {entry}/{iid}")
            objects[iid] = obj
        listed[entry] = len(objects)
        sel = select_ids({entry: {i: o.size for i, o in objects.items()}}, count, cap)
        if len(sel.selected) != count:
            raise RuntimeError(f"{entry}: only {len(sel.eligible)} eligible files, need {count}")
        selected[entry] = sel.selected
        over[entry] = sel.over_cap
        sizes[entry] = sum(objects[i].size for i in sel.selected)
        for iid in sel.selected:
            obj = objects[iid]
            items.append(
                PlanItem(
                    entry,
                    iid,
                    cfg["bucket_url"] + obj.key,
                    obj.size,
                    obj.etag,
                    f"raw/{name}/{entry}/{iid}.traj",
                )
            )
    planned = sum(sizes.values())
    if planned > cfg["cap_bytes"]:
        raise CapExceeded(
            f"{name}: planned {planned} bytes over dataset cap {cfg['cap_bytes']} "
            f"({len(items)} files, bytes per entry {sizes})"
        )
    return {
        "dataset": name,
        "planned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "entries": list(cfg["entries"]),
        "per_file_cap_bytes": cap,
        "listed_files": listed,
        "selected_by_entry": selected,
        "over_cap_in_entry": over,
        "missing": {},
        "planned_bytes": planned,
        "items": [asdict(it) for it in items],
    }


def _https():
    import fsspec

    return fsspec.filesystem("https", headers={"User-Agent": user_agent()})


def read_remote_footer(url: str) -> list[dict]:
    """Row groups of a remote parquet file from its footer (range reads only).

    Returns one dict per row group: rows and the compressed bytes of each leaf column chunk.
    """
    import pyarrow.parquet as pq

    with _https().open(url, block_size=1 << 16) as f:
        md = pq.ParquetFile(f).metadata
    out = []
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        cols = {}
        for j in range(rg.num_columns):
            c = rg.column(j)
            cols[c.path_in_schema] = cols.get(c.path_in_schema, 0) + c.total_compressed_size
        out.append({"rows": rg.num_rows, "columns": cols})
    return out


def read_remote_row_group(url: str, row_group: int, columns: list[str]):
    """One row group of a remote parquet file, selected columns only, through range reads."""
    import pyarrow.parquet as pq

    with _https().open(url, block_size=1 << 20) as f:
        return pq.ParquetFile(f).read_row_group(row_group, columns=columns, use_threads=False)


def selected_bytes(column_bytes: dict[str, int], columns: list[str]) -> int:
    """Compressed bytes of the leaf column chunks under the selected (possibly nested) columns."""
    return sum(
        n
        for path, n in column_bytes.items()
        if any(path == c or path.startswith(c + ".") for c in columns)
    )


def plan_row_groups(
    name: str,
    cfg: dict,
    lister: Callable[..., list[dict]] | None = None,
    footer: Callable[[str], list[dict]] | None = None,
) -> dict:
    """Seeded random row groups per (harness, teacher) of a pinned HF parquet dataset.

    Lists each directory at the pinned revision, reads every shard footer, enumerates all
    (shard, row group) pairs in path order, shuffles them with
    ``random.Random(f"{seed}:{harness}/{teacher}")`` and takes them in that order until at least
    ``row_groups`` row groups and ``min_rows`` rows (default 0) are selected. Planned bytes are
    the compressed sizes of the selected columns, which is what the range reads transfer.
    """
    import random

    lister = lister or hf_tree
    footer = footer or read_remote_footer
    repo, rev, cols = cfg["repo"], cfg["revision"], list(cfg["columns"])
    cap = cfg["per_file_cap_bytes"]
    items: list[PlanItem] = []
    listed, rg_listed, rows_listed, skipped, selected, over = {}, {}, {}, {}, {}, {}
    for teacher, tcfg in cfg["teachers"].items():
        for harness in cfg["harnesses"]:
            entry = f"{harness}/{teacher}"
            path = tcfg["path_template"].format(harness=harness)
            tree = lister(repo, rev, path)
            files = sorted(
                (r for r in tree if r.get("type") == "file" and r["path"].endswith(".parquet")),
                key=lambda r: r["path"],
            )
            skipped[entry] = sorted(r["path"] for r in tree if r.get("type") == "directory")
            if not files:
                raise RuntimeError(f"{name}: no parquet files under {path}")
            urls = [f"{HF_BASE}/datasets/{repo}/resolve/{rev}/{r['path']}" for r in files]
            with ThreadPoolExecutor(max_workers=4) as ex:
                footers = list(ex.map(footer, urls))
            pairs = [(k, g, rg) for k, fo in enumerate(footers) for g, rg in enumerate(fo)]
            listed[entry] = len(files)
            rg_listed[entry] = len(pairs)
            rows_listed[entry] = sum(rg["rows"] for _, _, rg in pairs)
            want, min_rows = tcfg["row_groups"], tcfg.get("min_rows", 0)
            if len(pairs) < want:
                raise RuntimeError(f"{entry}: {len(pairs)} row groups listed, need {want}")
            # A seeded permutation, taken in order until both the row-group and row minimums hold.
            order = list(range(len(pairs)))
            random.Random(f"{cfg['seed']}:{entry}").shuffle(order)
            picks, rows = [], 0
            for p in order:
                if len(picks) >= want and rows >= min_rows:
                    break
                picks.append(p)
                rows += pairs[p][2]["rows"]
            if rows < min_rows:
                raise RuntimeError(f"{entry}: {rows} rows listed, need {min_rows}")
            picks.sort()
            selected[entry] = []
            for p in picks:
                k, g, rg = pairs[p]
                size = selected_bytes(rg["columns"], cols)
                stem = files[k]["path"].rsplit("/", 1)[-1].removesuffix(".parquet")
                iid = f"{stem}.rg{g:02d}"
                if size > cap:
                    over.setdefault(entry, []).append(iid)
                    continue
                selected[entry].append(iid)
                lfs = files[k].get("lfs") or {}
                items.append(
                    PlanItem(
                        entry=entry,
                        iid=iid,
                        url=f"{urls[k]}#row_group={g}",
                        size=size,
                        etag=lfs.get("oid") or files[k].get("oid", ""),
                        path=f"raw/{name}/{entry}/{iid}.parquet",
                        row_group=g,
                        rows=rg["rows"],
                    )
                )
    if over:
        raise CapExceeded(f"{name}: row groups over the per-file cap {cap}: {over}")
    planned = sum(it.size for it in items)
    if planned > cfg["cap_bytes"]:
        raise CapExceeded(f"{name}: planned {planned} bytes over dataset cap {cfg['cap_bytes']}")
    return {
        "dataset": name,
        "planned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "entries": list(selected),
        "repo": repo,
        "revision": rev,
        "seed": cfg["seed"],
        "columns": cols,
        "per_file_cap_bytes": cap,
        "listed_files": listed,
        "row_groups_listed": rg_listed,
        "rows_listed": rows_listed,
        "skipped_directories": skipped,
        "selected_by_entry": selected,
        "over_cap_in_entry": over,
        "missing": {},
        "planned_bytes": planned,
        "items": [asdict(it) for it in items],
    }


def plan_dataset(
    name: str,
    lister: Callable[[str, str], list[ObjectInfo]] | None = None,
    hf_lister: Callable[..., list[dict]] | None = None,
) -> dict:
    """Build a download plan from listings. Downloads nothing."""
    cfg = datasets_config()["datasets"][name]
    if cfg["kind"] == "hf_row_groups":
        return plan_row_groups(name, cfg, hf_lister)
    if cfg["kind"] in {"hf_parquet", "lmcache_parquet"}:
        return plan_hf_files(name, cfg, hf_lister)
    if cfg["kind"] == "s3_sweagent":
        return plan_sweagent(name, cfg, lister or s3_list)
    if cfg["kind"] != "s3_bash_only":
        raise NotImplementedError(f"no planner for kind {cfg['kind']!r}")
    lister = lister or s3_list
    listings: dict[str, dict[str, ObjectInfo]] = {}
    for e in cfg["entries"]:
        listings[e] = iid_sizes(lister(cfg["bucket_url"], cfg["prefix_template"].format(entry=e)))
        if not listings[e]:
            raise RuntimeError(f"empty listing for {e}")
    cap = cfg["per_file_cap_bytes"]
    if "ids_from" in cfg:
        base = load_plan(cfg["ids_from"])
        ids = base["selected"]
        sel = None
    else:
        sel = select_ids(
            {e: {i: o.size for i, o in v.items()} for e, v in listings.items()},
            cfg["n_select"],
            cap,
        )
        ids = sel.selected
    items: list[PlanItem] = []
    missing: dict[str, list[str]] = {}
    over: dict[str, list[str]] = {}
    for e in cfg["entries"]:
        for iid in ids:
            o = listings[e].get(iid)
            if o is None:
                missing.setdefault(e, []).append(iid)
                continue
            if o.size > cap:
                over.setdefault(e, []).append(iid)
                continue
            items.append(
                PlanItem(
                    e,
                    iid,
                    cfg["bucket_url"] + o.key,
                    o.size,
                    o.etag,
                    f"raw/{name}/{e}/{iid}.traj.json",
                )
            )
    planned = sum(it.size for it in items)
    if planned > cfg["cap_bytes"]:
        raise CapExceeded(f"{name}: planned {planned} bytes over dataset cap {cfg['cap_bytes']}")
    plan = {
        "dataset": name,
        "planned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "entries": cfg["entries"],
        "per_file_cap_bytes": cap,
        "listed_files": {e: len(v) for e, v in listings.items()},
        "selected": list(ids),
        "missing": missing,
        "over_cap_in_entry": over,
        "planned_bytes": planned,
        "items": [asdict(it) for it in items],
    }
    if sel is not None:
        plan.update(
            {
                "n_common": len(sel.common),
                "n_eligible": len(sel.eligible),
                "excluded_over_cap": sel.over_cap,
                "over_cap_in_first_n_plus_10": sel.over_cap_in_first,
            }
        )
    return plan


def plan_path(name: str) -> Path:
    return cache_root() / "plans" / f"{name}.json"


def save_plan(plan: dict) -> Path:
    p = plan_path(plan["dataset"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p


def load_plan(name: str) -> dict:
    p = plan_path(name)
    if not p.exists():
        raise FileNotFoundError(f"no plan for {name}; run `cachetrace fetch {name} --plan` first")
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- manifest and download


def manifest_path() -> Path:
    return cache_root() / "manifest.jsonl"


def load_manifest() -> dict[str, dict]:
    """Latest manifest row per url."""
    p = manifest_path()
    rows: dict[str, dict] = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["url"]] = r
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_bytes(root: Path | None = None) -> int:
    root = root or cache_root()
    total = 0
    for dirpath, _, files in os.walk(root):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, fn))
            except OSError:
                pass
    return total


def is_current(item: PlanItem, manifest: dict[str, dict], root: Path) -> bool:
    row = manifest.get(item.url)
    p = root / item.path
    if row is None or not p.exists():
        return False
    if item.row_group is not None:
        # The local file re-encodes the row group, so its size is the manifest's, not the plan's.
        if row.get("etag") != item.etag or row.get("source_bytes") != item.size:
            return False
        return p.stat().st_size == row.get("bytes") and sha256_file(p) == row.get("sha256")
    if row.get("etag") != item.etag or row.get("bytes") != item.size:
        return False
    return p.stat().st_size == item.size and sha256_file(p) == row.get("sha256")


ROW_GROUP_WORKERS = 3  # each worker holds one decoded row group (about 100 MB)


def _fetch_row_group(it: PlanItem, plan: dict, reader: Callable) -> tuple[bytes, dict]:
    import io

    import pyarrow.parquet as pq

    table = reader(it.url.split("#", 1)[0], it.row_group, plan["columns"])
    if table.num_rows != it.rows:
        raise RuntimeError(f"{it.url}: got {table.num_rows} rows, footer said {it.rows}")
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=9)
    del table
    return buf.getvalue(), {"source_bytes": it.size, "rows": it.rows, "row_group": it.row_group}


def download(
    plan: dict,
    get: Callable[..., bytes] = http_get,
    workers: int | None = None,
    rg_reader: Callable | None = None,
) -> dict:
    """Fetch every plan item not already current. Returns counts.

    Row-group items are read with range requests (selected columns only) and stored as one
    local parquet file per row group; their manifest row also records the source bytes.
    """
    root = cache_root()
    gcfg = datasets_config().get("global", {})
    workers = workers or gcfg.get("download_workers", 4)
    rg_reader = rg_reader or read_remote_row_group
    cap = plan["per_file_cap_bytes"]
    manifest = load_manifest()
    items = [PlanItem(**it) for it in plan["items"]]
    todo = [it for it in items if not is_current(it, manifest, root)]
    need = sum(it.size for it in todo)
    total_cap = gcfg.get("total_cap_bytes", 7_500_000_000)
    have = cache_bytes(root) if root.exists() else 0
    if have + need > total_cap:
        raise CapExceeded(f"cache would hold {have + need} bytes, over total cap {total_cap}")
    for it in todo:
        if it.size > cap:
            raise CapExceeded(f"{it.url}: listed size {it.size} over per-file cap {cap}")

    if any(it.row_group is not None for it in todo):
        workers = min(workers, ROW_GROUP_WORKERS)

    def one(it: PlanItem) -> dict:
        extra: dict = {}
        if it.row_group is not None:
            data, extra = _fetch_row_group(it, plan, rg_reader)
        else:
            data = get(it.url, max_bytes=cap)
            if len(data) != it.size:
                raise RuntimeError(f"{it.url}: got {len(data)} bytes, listing said {it.size}")
        digest = hashlib.sha256(data).hexdigest()
        if it.sha256 and digest != it.sha256:
            raise RuntimeError(f"{it.url}: sha256 {digest} differs from the listing {it.sha256}")
        p = root / it.path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_bytes(data)
        tmp.replace(p)
        return {
            "url": it.url,
            "etag": it.etag,
            "bytes": len(data),
            "sha256": digest,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "path": it.path,
            "dataset": plan["dataset"],
            **extra,
        }

    done = 0
    nbytes = 0
    manifest_path().parent.mkdir(parents=True, exist_ok=True)
    with (
        ThreadPoolExecutor(max_workers=workers) as ex,
        open(manifest_path(), "a", encoding="utf-8") as mf,
    ):
        for row in ex.map(one, todo):
            mf.write(json.dumps(row) + "\n")
            mf.flush()
            done += 1
            nbytes += row["bytes"]
    return {
        "files": len(items),
        "downloaded": done,
        "downloaded_bytes": nbytes,
        "already_current": len(items) - len(todo),
    }


# ---------------------------------------------------------------- tokenizer files


def http_head(url: str, timeout: float = 60.0) -> tuple[int, str]:
    """Content length and ETag of a URL."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": user_agent()})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers["Content-Length"]), r.headers.get("ETag", "")


def plan_tokenizer(
    name: str,
    cfg: dict,
    lister: Callable[..., list[dict]] | None = None,
    head: Callable[[str], tuple[int, str]] | None = None,
) -> dict:
    """Plan the files of one tokenizer into ``tok/<name>/``; every planned hash is pinned."""
    from .tokens import tiktoken_cache_name

    cap = cfg["per_file_cap_bytes"]
    items: list[PlanItem] = []
    if cfg["kind"] == "hf_tokenizers":
        lister = lister or (lambda r, v, p: hf_tree(r, v, p, repo_type="models"))
        repo, rev = cfg["repo"], cfg["revision"]
        rows = {r["path"]: r for r in lister(repo, rev, "") if r.get("type") == "file"}
        pinned = cfg.get("sha256", {})
        for fname in cfg["files"]:
            if fname not in rows:
                raise RuntimeError(f"{name}: {fname} not listed in {repo}@{rev}")
            r = rows[fname]
            lfs_oid = (r.get("lfs") or {}).get("oid")
            want = pinned.get(fname)
            if want and lfs_oid and want != lfs_oid:
                raise RuntimeError(f"{name}: {fname} listing sha256 {lfs_oid} is not {want}")
            items.append(
                PlanItem(
                    entry=f"{repo}@{rev}",
                    iid=fname,
                    url=f"{HF_BASE}/{repo}/resolve/{rev}/{fname}",
                    size=int(r["size"]),
                    etag=lfs_oid or r.get("oid", ""),
                    path=f"tok/{name}/{fname}",
                    sha256=want or lfs_oid,
                )
            )
    elif cfg["kind"] == "tiktoken":
        size, etag = (head or http_head)(cfg["url"])
        items.append(
            PlanItem(
                entry=cfg["encoding"],
                iid=cfg["encoding"],
                url=cfg["url"],
                size=size,
                etag=etag,
                path=f"tok/{name}/{tiktoken_cache_name(cfg['url'])}",
                sha256=cfg["sha256"],
            )
        )
    else:
        raise ValueError(f"{name}: unknown tokenizer kind {cfg['kind']!r}")
    for it in items:
        if it.size > cap:
            raise CapExceeded(f"{it.url}: {it.size} bytes over per-file cap {cap}")
    return {
        "dataset": f"tok:{name}",
        "per_file_cap_bytes": cap,
        "planned_bytes": sum(it.size for it in items),
        "items": [asdict(it) for it in items],
    }


# ---------------------------------------------------------------- replay model


def plan_model(name: str, cfg: dict, lister: Callable[..., list[dict]] | None = None) -> dict:
    """Plan every file of a pinned Hugging Face model repo into ``models/<name>/``.

    Hashes pinned in the config must equal the listing's LFS ids; other LFS files take the
    listing's id; small files carry no published hash and are recorded after download.
    """
    lister = lister or (lambda r, v, p: hf_tree(r, v, p, repo_type="models"))
    repo, rev, cap = cfg["repo"], cfg["revision"], cfg["per_file_cap_bytes"]
    pinned = cfg.get("sha256", {})
    rows = {r["path"]: r for r in lister(repo, rev, "") if r.get("type") == "file"}
    for fname in pinned:
        if fname not in rows:
            raise RuntimeError(f"{name}: {fname} not listed in {repo}@{rev}")
    items: list[PlanItem] = []
    for fname, r in sorted(rows.items()):
        lfs_oid = (r.get("lfs") or {}).get("oid")
        want = pinned.get(fname)
        if want and want != lfs_oid:
            raise RuntimeError(f"{name}: {fname} listing sha256 {lfs_oid} is not {want}")
        if int(r["size"]) > cap:
            raise CapExceeded(f"{name}: {fname} has {r['size']} bytes, over per-file cap {cap}")
        items.append(
            PlanItem(
                entry=f"{repo}@{rev}",
                iid=fname,
                url=f"{HF_BASE}/{repo}/resolve/{rev}/{fname}",
                size=int(r["size"]),
                etag=lfs_oid or r.get("oid", ""),
                path=f"models/{name}/{fname}",
                sha256=want or lfs_oid,
            )
        )
    planned = sum(it.size for it in items)
    if planned > cfg["cap_bytes"]:
        raise CapExceeded(f"{name}: planned {planned} bytes, over model cap {cfg['cap_bytes']}")
    return {
        "dataset": f"model:{name}",
        "per_file_cap_bytes": cap,
        "planned_bytes": planned,
        "items": [asdict(it) for it in items],
    }


def model_dir(name: str, root: Path | None = None) -> Path:
    return (root or cache_root()) / "models" / name
