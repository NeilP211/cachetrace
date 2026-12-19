import hashlib
import json

import pytest

from cachetrace import fetch
from cachetrace.fetch import ObjectInfo, select_ids


def _sha1(s):
    return hashlib.sha1(s.encode()).hexdigest()


def test_select_ids_common_cap_and_order():
    ids = [f"r__r-{i}" for i in range(30)]
    sizes = {"A": {i: 10 for i in ids}, "B": {i: 10 for i in ids[:25]}}
    order = sorted(ids[:25], key=_sha1)
    big = order[2]
    sizes["B"][big] = 999  # over the cap in one entry only: excluded for both
    sel = select_ids(sizes, 5, per_file_cap=100)
    assert len(sel.common) == 25
    assert sel.over_cap == [big]
    assert big not in sel.eligible and len(sel.eligible) == 24
    assert sel.selected == [i for i in order if i != big][:5]
    assert sel.over_cap_in_first == 1


S3_PAGE = """<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<IsTruncated>{trunc}</IsTruncated>{token}
{contents}
</ListBucketResult>"""


def _page(keys, trunc, token=None):
    contents = "".join(
        f"<Contents><Key>{k}</Key><Size>{s}</Size><ETag>&quot;e{s}&quot;</ETag></Contents>"
        for k, s in keys
    )
    tok = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return S3_PAGE.format(trunc=trunc, token=tok, contents=contents).encode()


def test_s3_list_follows_pagination():
    urls = []

    def get(url):
        urls.append(url)
        if "continuation-token" not in url:
            return _page([("p/a/a.traj.json", 3)], "true", "T1")
        return _page([("p/b/b.traj.json", 4)], "false")

    objs = fetch.s3_list("https://bucket/", "p/", get=get)
    assert [(o.key, o.size, o.etag) for o in objs] == [
        ("p/a/a.traj.json", 3, "e3"),
        ("p/b/b.traj.json", 4, "e4"),
    ]
    assert len(urls) == 2 and "list-type=2" in urls[0] and "continuation-token=T1" in urls[1]


def test_iid_sizes_rejects_unexpected_layout():
    good = fetch.iid_sizes([ObjectInfo("x/trajs/i1/i1.traj.json", 1, "e")])
    assert set(good) == {"i1"}
    with pytest.raises(ValueError):
        fetch.iid_sizes([ObjectInfo("x/trajs/other/i1.traj.json", 1, "e")])


def _fake_lister(n_ids=250, big=None):
    def lister(bucket, prefix):
        out = []
        for i in range(n_ids):
            iid = f"r__r-{i}"
            size = 20_000_000 if (big and iid == big and "glm" in prefix) else 1000
            out.append(ObjectInfo(f"{prefix}{iid}/{iid}.traj.json", size, f"etag{i}"))
        return out

    return lister


def test_plan_mini_v2_from_listings(cache_home):
    p = fetch.plan_dataset("mini_v2", lister=_fake_lister(big="r__r-7"))
    assert p["n_common"] == 250
    assert p["excluded_over_cap"] == ["r__r-7"]
    assert len(p["selected"]) == 200 and "r__r-7" not in p["selected"]
    assert len(p["items"]) == 12 * 200
    assert p["planned_bytes"] == 12 * 200 * 1000
    assert all(it["path"].startswith("raw/mini_v2/") for it in p["items"])


def test_plan_refuses_over_dataset_cap(cache_home):
    def lister(bucket, prefix):
        return [
            ObjectInfo(f"{prefix}r__r-{i}/r__r-{i}.traj.json", 15_000_000, "e") for i in range(250)
        ]

    with pytest.raises(fetch.CapExceeded):
        fetch.plan_dataset("mini_v2", lister=lister)


def _small_plan(files):
    items = [
        dict(
            entry="E",
            iid=k,
            url=f"https://h/{k}",
            size=len(v),
            etag=f"e-{k}",
            path=f"raw/test/E/{k}.traj.json",
        )
        for k, v in files.items()
    ]
    return {"dataset": "test", "per_file_cap_bytes": 100, "items": items}


def test_download_is_idempotent_and_records_manifest(cache_home):
    files = {"a": b'{"x":1}', "b": b'{"y":22}'}
    calls = []

    def get(url, max_bytes=None):
        calls.append(url)
        return files[url.rsplit("/", 1)[1]]

    plan = _small_plan(files)
    r1 = fetch.download(plan, get=get, workers=2)
    assert r1["downloaded"] == 2 and r1["already_current"] == 0
    rows = [json.loads(x) for x in (cache_home / "manifest.jsonl").read_text().splitlines()]
    assert {r["sha256"] for r in rows} == {hashlib.sha256(v).hexdigest() for v in files.values()}
    assert all(r["etag"].startswith("e-") for r in rows)
    r2 = fetch.download(plan, get=get, workers=2)
    assert r2["downloaded"] == 0 and len(calls) == 2
    # A corrupted file is fetched again.
    (cache_home / "raw/test/E/a.traj.json").write_bytes(b'{"x":9}')
    assert fetch.download(plan, get=get)["downloaded"] == 1


def test_download_enforces_caps(cache_home):
    plan = _small_plan({"a": b"x" * 10})
    plan["items"][0]["size"] = 1000
    with pytest.raises(fetch.CapExceeded):
        fetch.download(plan, get=lambda url, max_bytes=None: b"")
    plan = _small_plan({"a": b"x" * 10})
    with pytest.raises(RuntimeError):
        fetch.download(plan, get=lambda url, max_bytes=None: b"x" * 9)


def _hf_rows(sizes):
    rows = [{"type": "directory", "path": "data/train/sub", "oid": "d", "size": 0}]
    for i, s in enumerate(sizes):
        data = b"x" * s
        rows.append(
            {
                "type": "file",
                "path": f"data/train/{i:04d}.parquet",
                "size": s,
                "oid": f"git{i}",
                "lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": s},
            }
        )
    rows.append({"type": "file", "path": "data/train/README.md", "size": 5, "oid": "r"})
    return rows


HF_CFG = {
    "repo": "org/ds",
    "revision": "abc123",
    "path": "data/train",
    "suffix": ".parquet",
    "per_file_cap_bytes": 100,
    "cap_bytes": 1000,
}


def test_plan_hf_files_lists_parquet_only_and_pins_revision():
    plan = fetch.plan_hf_files("d2", HF_CFG, lister=lambda *a: _hf_rows([10, 20, 30]))
    assert plan["selected"] == ["0000.parquet", "0001.parquet", "0002.parquet"]
    assert plan["planned_bytes"] == 60
    it = plan["items"][1]
    assert (
        it["url"] == "https://huggingface.co/datasets/org/ds/resolve/abc123/data/train/0001.parquet"
    )
    assert it["sha256"] == hashlib.sha256(b"x" * 20).hexdigest() == it["etag"]
    assert it["path"] == "raw/d2/0001.parquet"


def test_plan_hf_files_enforces_caps_and_expected_totals():
    with pytest.raises(fetch.CapExceeded):
        fetch.plan_hf_files("d2", HF_CFG, lister=lambda *a: _hf_rows([10, 200]))
    with pytest.raises(fetch.CapExceeded):
        fetch.plan_hf_files("d2", {**HF_CFG, "cap_bytes": 50}, lister=lambda *a: _hf_rows([30, 30]))
    with pytest.raises(RuntimeError):
        fetch.plan_hf_files(
            "d2", {**HF_CFG, "expected_files": 3}, lister=lambda *a: _hf_rows([10, 10])
        )
    with pytest.raises(RuntimeError):
        fetch.plan_hf_files(
            "d2", {**HF_CFG, "expected_bytes": 21}, lister=lambda *a: _hf_rows([10, 10])
        )


def test_download_checks_listed_sha256(cache_home):
    plan = fetch.plan_hf_files("d2", HF_CFG, lister=lambda *a: _hf_rows([10, 20]))

    def get(url, max_bytes=None):
        n = 10 if url.endswith("0000.parquet") else 20
        return b"x" * n

    r = fetch.download(plan, get=get, workers=1)
    assert r["downloaded"] == 2
    assert fetch.download(plan, get=get, workers=1)["downloaded"] == 0
    (cache_home / "raw/d2/0001.parquet").write_bytes(b"y" * 20)  # corrupted on disk

    with pytest.raises(RuntimeError):
        fetch.download(plan, get=lambda url, max_bytes=None: b"y" * (10 if "0000" in url else 20))


def _swe_listing(bucket, prefix):
    ids = sorted((f"pkg__pkg-{i}" for i in range(202)), key=_sha1)
    nested = "sonnet" in prefix
    rows = [ObjectInfo(prefix + "ignored.patch", 1, "other")]
    for i, iid in enumerate(ids):
        path = f"{iid}/{iid}.traj" if nested else f"{iid}.traj"
        size = 40_000_001 if nested and i == 0 else 10
        rows.append(ObjectInfo(prefix + path, size, str(i)))
    return rows


def test_sweagent_independent_selection_and_nested_paths():
    plan = fetch.plan_dataset("sweagent", lister=_swe_listing)
    a, b, c = plan["entries"]
    ids = sorted((f"pkg__pkg-{i}" for i in range(202)), key=_sha1)
    assert plan["selected_by_entry"] == {a: ids[:200], b: ids[1:101], c: ids[:100]}
    assert plan["over_cap_in_entry"][b] == [ids[0]]
    assert plan["planned_bytes"] == 4000
    assert plan["items"][0]["url"].endswith(f"verified/{a}/trajs/{ids[0]}.traj")
    assert plan["items"][200]["url"].endswith(f"verified/{b}/trajs/{ids[1]}/{ids[1]}.traj")
    assert plan["items"][200]["etag"] == "1"


def test_sweagent_rejects_short_or_ambiguous_listings():
    with pytest.raises(RuntimeError, match="eligible"):
        fetch.plan_dataset("sweagent", lister=lambda *a: _swe_listing(*a)[:20])
    with pytest.raises(ValueError, match="duplicate"):
        fetch.plan_dataset("sweagent", lister=lambda *a: _swe_listing(*a) * 2)


def test_sweagent_refuses_over_budget_selection():
    def large(bucket, prefix):
        return [ObjectInfo(r.key, 5_500_001, r.etag) for r in _swe_listing(bucket, prefix)]

    with pytest.raises(fetch.CapExceeded, match="2200000400 bytes over dataset cap 2200000000"):
        fetch.plan_dataset("sweagent", lister=large)


def _lmcache_listing(*args):
    return [
        dict(
            type="file", path=f"data/train-{i:05}-of-00005.parquet", size=size, lfs={"oid": str(i)}
        )
        for i, size in enumerate([502_376_957, 555_802_662, 800_000_000])
    ]


def test_lmcache_only_pinned_shards():
    plan = fetch.plan_dataset("lmcache", hf_lister=_lmcache_listing)
    assert plan["selected"] == ["train-00000-of-00005.parquet", "train-00001-of-00005.parquet"]
    assert plan["planned_bytes"] == 1_058_179_619
    assert [item["sha256"] for item in plan["items"]] == ["0", "1"]
    with pytest.raises(RuntimeError):
        fetch.plan_dataset("lmcache", hf_lister=lambda *a: _lmcache_listing()[1:])


def test_multi_dataset_fetch_plan(cache_home, monkeypatch):
    from typer.testing import CliRunner

    from cachetrace.cli import app

    monkeypatch.setattr(fetch, "s3_list", _swe_listing)
    monkeypatch.setattr(fetch, "hf_tree", _lmcache_listing)
    result = CliRunner().invoke(app, ["fetch", "sweagent", "lmcache", "--plan"])
    assert result.exit_code == 0, result.output
    assert result.output.count("downloaded: 0 (plan only)") == 2
    assert len(fetch.load_plan("sweagent")["items"]) == 400
    assert len(fetch.load_plan("lmcache")["items"]) == 2


def test_plan_model_pins_hashes_and_places_files_under_models():
    from cachetrace.fetch import CapExceeded, plan_model

    cfg = {
        "repo": "o/m",
        "revision": "abc",
        "sha256": {"tokenizer.json": "f" * 64},
        "per_file_cap_bytes": 100,
        "cap_bytes": 120,
    }
    rows = [
        {"type": "file", "path": "tokenizer.json", "size": 50, "lfs": {"oid": "f" * 64}},
        {"type": "file", "path": "model.safetensors", "size": 60, "lfs": {"oid": "a" * 64}},
        {"type": "file", "path": "config.json", "size": 5, "oid": "g1"},
        {"type": "directory", "path": "sub"},
    ]
    p = plan_model("m", cfg, lister=lambda r, v, path: rows)
    by = {it["iid"]: it for it in p["items"]}
    assert sorted(by) == ["config.json", "model.safetensors", "tokenizer.json"]
    assert by["tokenizer.json"]["path"] == "models/m/tokenizer.json"
    assert by["tokenizer.json"]["sha256"] == "f" * 64
    assert by["model.safetensors"]["sha256"] == "a" * 64
    assert by["config.json"]["sha256"] is None
    assert by["config.json"]["url"] == "https://huggingface.co/o/m/resolve/abc/config.json"
    assert p["planned_bytes"] == 115
    rows[0]["lfs"]["oid"] = "e" * 64
    with pytest.raises(RuntimeError, match="is not"):
        plan_model("m", cfg, lister=lambda r, v, path: rows)
    rows[0]["lfs"]["oid"] = "f" * 64
    rows[1]["size"] = 101
    with pytest.raises(CapExceeded):
        plan_model("m", cfg, lister=lambda r, v, path: rows)
    rows[1]["size"] = 70
    with pytest.raises(CapExceeded, match="model cap"):
        plan_model("m", cfg, lister=lambda r, v, path: rows)


def test_replay_model_tokenizer_is_the_qwen3_tokenizer_file():
    from cachetrace.config import datasets_config

    cfg = datasets_config()
    model = cfg["models"]["qwen3_0_6b_4bit"]
    qwen3 = cfg["tokenizers"]["qwen3"]["sha256"]["tokenizer.json"]
    assert model["sha256"]["tokenizer.json"] == qwen3
    assert cfg["global"]["total_cap_bytes"] == 8_000_000_000
