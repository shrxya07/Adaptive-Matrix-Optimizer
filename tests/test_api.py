import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from backend.main import app

c = TestClient(app)


def test_hardware():
    assert c.get("/api/hardware").json()["logical_processors"] >= 1


def test_benchmark_results_csv():
    r = c.post("/api/benchmark", json={"n": 128, "algo": "blocked_omp", "sched": "dynamic", "threads": 2, "tile": 32, "reps": 3}).json()
    assert r["result"]["correct"] and r["result"]["speedup"] > 0
    assert len(c.get("/api/results").json()["live"]) >= 1
    assert c.get("/api/results/csv").text.startswith("n,label")


def test_adaptive_and_validation():
    assert c.post("/api/adaptive", json={"n": 128, "threads": 2, "reps": 2}).json()["final"]["correct"]
    assert c.post("/api/benchmark", json={"n": 100}).status_code == 422
