"""FastAPI backend: talks to the C++ engine through subprocess. Run: uvicorn backend.main:app --port 8000"""
import csv, io, json, os, platform, subprocess, threading
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIELDS = "n,label,algo,sched,threads,tile,reps,median_ms,min_ms,gflops,speedup,efficiency,correct".split(",")
SIZES, TILES = (128, 256, 512, 1024, 2048), (16, 32, 64, 128)
app = FastAPI(title="Matrix Optimization Studio API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_lock, _baseline, _live = threading.Lock(), {}, []


def engine_path() -> str:
    env = os.environ.get("ENGINE_PATH")
    cands = [Path(env)] if env else []
    cands += [ROOT / "engine/build" / p for p in ("Release/engine.exe", "engine.exe", "engine", "Debug/engine.exe")]
    for c in cands:
        if c.exists():
            return str(c)
    raise HTTPException(503, "Engine not built. See README: cmake build in engine/")


def run_engine(args, timeout=1800):
    with _lock:  # one benchmark at a time so measurements do not disturb each other
        p = subprocess.run([engine_path(), *map(str, args)], capture_output=True, text=True, timeout=timeout)
    if p.returncode not in (0, 2) or not p.stdout.strip():
        raise HTTPException(500, f"engine failed: {p.stderr[:300]}")
    return json.loads(p.stdout)


def cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


class BenchReq(BaseModel):
    n: int = 512
    algo: str = "omp"          # seq | omp | blocked_seq | blocked_omp
    sched: str = "static"      # static | dynamic | guided
    threads: int = 4
    tile: int = 64
    reps: int = 3


class AdaptReq(BaseModel):
    n: int = 512
    threads: int = 4
    reps: int = 3


def check(n, reps, threads, tile=64, algo="omp", sched="static"):
    if n not in SIZES or tile not in TILES or not 1 <= threads <= 256 or not 1 <= reps <= 9 \
            or algo not in ("seq", "omp", "blocked_seq", "blocked_omp") or sched not in ("static", "dynamic", "guided"):
        raise HTTPException(422, "invalid parameters")


@app.get("/api/hardware")
def hardware():
    info = run_engine(["info"])
    info.update(cpu=cpu_name(), os=f"{platform.system()} {platform.release()}", python=platform.python_version())
    return info


@app.post("/api/benchmark")
def benchmark(r: BenchReq):
    check(r.n, r.reps, r.threads, r.tile, r.algo, r.sched)
    key = (r.n, r.reps)
    args = ["bench", "--n", r.n, "--algo", r.algo, "--sched", r.sched, "--threads", r.threads, "--tile", r.tile, "--reps", r.reps]
    if key in _baseline:
        args += ["--seq_ms", _baseline[key]]
    out = run_engine(args)
    _baseline[key] = out["seq_ms"]
    _live.append(out["result"])
    return out


@app.post("/api/adaptive")
def adaptive(r: AdaptReq):
    check(r.n, r.reps, r.threads)
    args = ["adapt", "--n", r.n, "--threads", r.threads, "--reps", r.reps]
    if (r.n, r.reps) in _baseline:
        args += ["--seq_ms", _baseline[(r.n, r.reps)]]
    out = run_engine(args)
    _baseline[(r.n, r.reps)] = out["seq_ms"]
    _live.append(out["final"])
    return out


def sweep_rows():
    f = RESULTS / "results.json"
    return json.loads(f.read_text())["rows"] if f.exists() else []


@app.get("/api/results")
def results():
    return {"sweep": sweep_rows(), "live": _live}


@app.get("/api/results/csv")
def results_csv():
    buf = io.StringIO()
    w = csv.DictWriter(buf, FIELDS, extrasaction="ignore")
    w.writeheader()
    for row in sweep_rows() + _live:
        w.writerow(row)
    return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=matrix_results.csv"})
