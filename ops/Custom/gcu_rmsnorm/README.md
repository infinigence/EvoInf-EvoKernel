# Custom op: RMSNorm on Enflame GCU (sol_score mode)

Same problem as `ops/Examples/rmsnorm` (`rmsnorm_bf16`, bf16 in/out, fp32
accumulation), with `eval.py` adapted to run on `torch.device("gcu")` and
`torch.gcu.synchronize()`. This bypasses the stock `sol-execbench` evaluator,
which requires a CUDA stack; it keeps the same CLI and traces.jsonl contract.

## `sol_ms` (speed-of-light) derivation

`sol_ms` is the theoretical memory-bandwidth lower bound, not a measured
latency: `sol_ms = bytes_moved / BW * 1000`, where `bytes_moved = 4*rows*hidden`
(read x + write y, bf16 = 2 bytes each) and `BW` is the saturated HBM copy
bandwidth measured on the target Enflame L600 host (2999.4568 GB/s from a
`torch.gcu.synchronize()`-timed `b.copy_(a)` over 64M/128M/256M float32
elements, median of 30 iterations, largest transfer = saturated bandwidth).

| workload | bytes_moved | `sol_ms` (L600, 2999.46 GB/s) | reference `sol_ms` (8 TB/s) |
|---|---|---|---|
| 4096x4096 | 67108864 | 0.022374 | 0.008390 |
| 16384x4096 | 268435456 | 0.089495 | 0.033555 |
| 8192x8192 | 268435456 | 0.089495 | 0.033556 |
| 32768x2048 | 268435456 | 0.089495 | 0.033555 |

The 8 TB/s column reproduces `ops/Examples/rmsnorm/timings.csv` exactly,
confirming the byte-count formula; only the bandwidth input is replaced with
the value measured on this GCU host. `baseline_ms` is left blank so hiker
measures the torch reference once on the host and freezes it in
`task/baseline_measured.csv`.

## Verification on Enflame L600

`hiker op check` -> `OK` (4 workloads, `sol_score`, `eval.py (custom)`).
Official `Launcher.seed_eval` with `HIKER_EXEC=direct HIKER_ACCEL=gcu`:
4/4 PASSED, `score_mean=0.4996`, `latency_geomean_ms=0.844628`,
`speedup_vs_sol_geomean=0.0749`, `speedup_vs_baseline_geomean=0.9984`;
built-in `step_curve` skill produced `step_curve.pdf`.
