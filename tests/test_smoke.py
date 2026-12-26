"""tools/smoke.py: the workspace holds only dev tasks and cannot reach the committed results."""

import importlib.util
import tomllib
from pathlib import Path

from cachetrace.config import probe_exclusions
from cachetrace.schema import split_of_key

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("smoke", ROOT / "tools" / "smoke.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_every_smoke_task_is_in_the_dev_split():
    forced = probe_exclusions()
    assert len(smoke.TASKS) == 10
    for t in smoke.TASKS:
        assert split_of_key(f"swe-bench:{t}", forced, t) == "dev", t


def test_smoke_config_changes_only_the_d1_entries_and_ids():
    text = (ROOT / "config" / "datasets.toml").read_text(encoding="utf-8")
    before, after = tomllib.loads(text), tomllib.loads(smoke.smoke_config(text))
    d1 = after["datasets"].pop("mini_v2")
    old = before["datasets"].pop("mini_v2")
    assert after == before
    assert tuple(d1.pop("entries")) == smoke.ENTRIES
    assert set(smoke.ENTRIES) <= set(old.pop("entries"))
    assert d1.pop("ids_from") == "smoke"
    assert d1 == old


def test_workspace_has_no_freeze_and_its_own_results_folder(tmp_path):
    home = smoke.prepare(tmp_path)
    assert home == tmp_path / "home"
    assert not (tmp_path / "results").exists()
    assert (tmp_path / "src" / "cachetrace" / "cli.py").exists()
    assert "main" not in {a for step in smoke.STEPS for a in step}
