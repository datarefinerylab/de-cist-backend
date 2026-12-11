import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def main_mod(tmp_path, monkeypatch):
    """The `main` module with all user caches redirected to a temp dir (never ~/de-cist)."""
    import main

    monkeypatch.setattr(main, "cache_root", tmp_path)
    monkeypatch.setattr(main, "caches", {})
    yield main
    for c in main.caches.values():
        c.close()


@pytest.fixture
def client(main_mod):
    # No `with` block: the lifespan (full data load) must not run.
    return TestClient(main_mod.app)
