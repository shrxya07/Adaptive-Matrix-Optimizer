# Adaptive Matrix Optimizer — Matrix Optimization Studio
Matrix multiplication on multicore CPUs: OpenMP scheduling (static / dynamic / guided), cache blocking and an adaptive configuration tuner.
**Stack:** C++17 + OpenMP + CMake · FastAPI (subprocess to engine) · React + Vite + Tailwind + Recharts.

## Layout
`engine/` C++ engine · `backend/` FastAPI · `frontend/` dashboard · `analysis/plots.py` charts · `tests/` pytest · `results/` CSV/JSON/PNG · `research/` notes.

## Build & run (Windows 11, MSVC — Developer PowerShell for VS)
```powershell
pip install -r requirements.txt
cd engine; cmake -S . -B build; cmake --build build --config Release; cd ..
engine\build\Release\engine.exe selftest            # correctness + multithread check
# terminal 1 (project root):
uvicorn backend.main:app --port 8000
# terminal 2:
cd frontend; npm install; npm run dev                # open http://localhost:5173
```
Linux/macOS: binary is `engine/build/engine`. Override path with env `ENGINE_PATH`.

## Generate real benchmark data (run on your multicore machine)
```powershell
engine\build\Release\engine.exe sweep --sizes 128,256,512,1024,2048 --reps 5 --out results
python analysis\plots.py 1024
python -m pytest -q tests
```
Engine CLI: `info | bench | sweep | adapt | selftest` with `--n --algo seq|omp|blocked_seq|blocked_omp --sched static|dynamic|guided --threads --tile --reps`.

## Design notes
- i-k-j kernels on contiguous `std::vector<double>`; in the blocked kernel each C tile is one OpenMP work item.
- Correctness: Freivalds check C·x = A·(B·x) on every measured run; `selftest` compares all variants with the sequential result.
- Metrics: median of repeated runs; speedup = seq median / median; efficiency = speedup / threads; GFLOP/s = 2N³ / time.
- Adaptive optimizer: benchmarks 30 candidates at probe size min(N,512), picks the fastest measured, runs it at N, reports tuning overhead and compares with fixed configs.
- Only OpenMP 2.0 features are used, so MSVC's default `/openmp` works.

## Demo sequence
1. Dashboard shows CPU/threads. 2. N=1024, dynamic, cache blocking, tile 64, max threads → Run benchmark. 3. Vary tile size; read charts. 4. Run adaptive optimizer; read tuning overhead and fixed-vs-adaptive table. 5. Export CSV.

## Caveat
The files in `results/` were produced in a **1-vCPU Linux sandbox** (GCC, threads oversubscribed), so they show no parallel speedup. Re-run the sweep on your own machine before reporting results.
