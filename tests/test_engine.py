import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.main import engine_path


def run(*a):
    p = subprocess.run([engine_path(), *map(str, a)], capture_output=True, text=True)
    return p.returncode, json.loads(p.stdout.strip().splitlines()[-1])


def test_selftest_all_algorithms_correct_and_multithreaded():
    rc, out = run("selftest")
    assert rc == 0 and out["failures"] == 0
    assert out["max_threads_used_with_4_requested"] > 1


def test_bench_correct():
    for algo in ("seq", "omp", "blocked_seq", "blocked_omp"):
        rc, out = run("bench", "--n", 128, "--algo", algo, "--sched", "guided", "--threads", 2, "--tile", 32, "--reps", 3)
        assert rc == 0 and out["result"]["correct"] and out["result"]["median_ms"] > 0


def test_adaptive_picks_measured_best():
    rc, out = run("adapt", "--n", 128, "--threads", 2, "--reps", 2)
    assert rc == 0 and out["final"]["correct"] and out["tuning_ms"] > 0
    best = min(c["median_ms"] for c in out["candidates"] if c["correct"])
    assert out["best_probe"]["median_ms"] == best
