import subprocess
import sys
import threading
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

from buildings_env import UID, benv  # noqa: F401  (fixture)


class FakeIdf:
    """Mimics geomeppy's IDF.view_model(test=True), which opens a figure and never closes it."""

    active = 0
    max_active = 0
    lock = threading.Lock()

    def __init__(self, fail=False):
        self.fail = fail

    def view_model(self, test=False):
        with FakeIdf.lock:
            FakeIdf.active += 1
            FakeIdf.max_active = max(FakeIdf.max_active, FakeIdf.active)
        try:
            fig = plt.figure()
            fig.add_subplot(projection="3d").plot([0, 1], [0, 1], [0, 1])
            time.sleep(0.03)
            if self.fail:
                raise RuntimeError("view failed")
        finally:
            with FakeIdf.lock:
                FakeIdf.active -= 1


@pytest.fixture
def idf_client(client, benv, monkeypatch):
    benv.set_gdf([101])
    FakeIdf.active = FakeIdf.max_active = 0
    state = {"fail": False}

    def fake_get_initialized_idf(bag_id, n_sim):
        if bag_id != 101:  # like the real thing: unknown buildings raise.
            raise KeyError(bag_id)
        return (FakeIdf(fail=state["fail"]), None, None)

    monkeypatch.setattr(benv.main, "get_initialized_idf", fake_get_initialized_idf)
    matplotlib.use("Agg")  # Keep these tests independent of a GUI backend; the real backend is checked separately.
    plt.close("all")
    client.state = state
    client.benv = benv
    yield client
    plt.close("all")


def get(client, bag_id):
    return client.get("/api/idf/", params={"user_id": UID, "bag_id": bag_id})


def test_known_building_returns_png(idf_client):
    r = get(idf_client, 101)
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content.startswith(b"\x89PNG")


def test_no_figures_leak_over_many_requests(idf_client):
    for _ in range(50):
        assert get(idf_client, 101).status_code == 200
    assert plt.get_fignums() == []


def test_figure_closed_when_rendering_fails(idf_client):
    idf_client.state["fail"] = True
    with pytest.raises(RuntimeError):
        get(idf_client, 101)
    assert plt.get_fignums() == []


def test_unknown_bag_id_is_404(idf_client):
    assert get(idf_client, 1).status_code == 404


def test_broken_building_is_404(idf_client):
    idf_client.benv.broken[101] = "RuntimeError: broken"
    assert get(idf_client, 101).status_code == 404


def test_concurrent_requests_do_not_share_pyplot_state(idf_client):
    results = []

    def worker():
        results.append(get(idf_client, 101).status_code)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == [200] * 5
    assert FakeIdf.max_active == 1
    assert plt.get_fignums() == []


def test_importing_main_selects_agg_backend():
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run(
        [sys.executable, "-c", "import main, matplotlib; print(matplotlib.get_backend())"],
        cwd=root, capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip().splitlines()[-1].lower() == "agg"
