# Development log
- Sandbox: GCC 13.3, Python 3.12, Node 22, 1 vCPU. cmake installed via pip.
- Engine `selftest`: 0 failures over 72 configs; 4 OpenMP threads observed.
- pytest: 6 passed (engine + API). Sweep (N 128–1024, threads 1,2,4, 3 reps) saved to results/.
- Integration verified: uvicorn + Vite proxy returned real data for hardware, benchmark, adaptive, CSV. `npm run build` succeeds.
- Not verified: MSVC build on Windows, visual browser check, multicore speedups.
