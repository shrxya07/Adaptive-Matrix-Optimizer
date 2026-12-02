# Research notes
- Static: lowest overhead, good for uniform work. Dynamic: balances irregular load, more overhead. Guided: shrinking chunks, compromise.
- Cache blocking: tile working set 3·B²·8 bytes (B=32 → 24 KiB, 64 → 96 KiB, 128 → 384 KiB); best tile depends on cache sizes, hence empirical tuning.
- Adaptive tuning is ATLAS-style autotuning; its overhead is amortized over repeated multiplications. Probe size ≤512 assumes transfer to larger N.
- Metrics: S=T1/Tp, E=S/p, GFLOP/s=2N³/t; limited by serial fraction (Amdahl) and memory bandwidth.
