import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def cache_home(tmp_path, monkeypatch):
    home = tmp_path / "cache"
    home.mkdir()
    monkeypatch.setenv("CACHETRACE_HOME", str(home))
    return home


@pytest.fixture
def chat_doc():
    return json.loads((FIXTURES / "mini_v2" / "chat.traj.json").read_text())


@pytest.fixture
def responses_doc():
    return json.loads((FIXTURES / "mini_v2" / "responses.traj.json").read_text())
