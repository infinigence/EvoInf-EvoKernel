# Custom op: MetaX C500X RMSNorm (`sol_score` mode)

BF16 RMSNorm (`y = x * rsqrt(mean(x^2, dim=-1) + eps) * weight`) ported from
`ops/Examples/rmsnorm` for MetaX C500X GPUs running MACA PyTorch + Triton.

## Setup

- **Hardware**: MetaX C500X (64 GiB HBM, 104 SMs, 64-lane wavefront, driver `3.10.33`,
  MACA `3.9.1.6` / container stack `3.11.1`).
- **Image**: `mxcr.io/ai-release/maca/sglang:1.0.0-maca.ai3.11.1.103-torch2.10-py310-ubuntu24.04-amd64`
  (PyTorch `2.10.0+metax3.11.1.2`, Triton `3.6.0`, `mxcc` at `/opt/maca/mxgpu_llvm/bin/mxcc`).
- **Custom evaluator** (`eval.py`): implements the `sol-execbench` CLI and `traces.jsonl`
  contract on MACA PyTorch (`torch.cuda.Event` median timing, `atol=0.02, rtol=0.02` + finite
  output check), sets `sys.dont_write_bytecode = True` to keep snapshots clean under root
  containers, and re-execs `/opt/conda/bin/python3` when the non-login container `PATH` hits
  `/usr/bin/python3`.
- **Baseline** (`baseline.py`): stock 1-row-per-program Triton RMSNorm (same as
  `ops/Examples/rmsnorm/baseline.py`), measured once per task on host and frozen in
  `task/baseline_measured.csv`; hidden from agents.
- **SOL times** (`timings.csv`): calibrated from real MetaX C500X saturated HBM copy
  bandwidth (`b.copy_(a)` on 256M fp32 elements = 2.147 GB moved in `1.5076 ms` ->
  **`1424.45 GB/s`** via `torch.cuda.Event`, cross-checked at `1385.34 GB/s` wall-clock).
  Formula: `sol_ms = (4 * rows * hidden + 2 * hidden) / 1424.4538e9 * 1e3`.

## Verified end-to-end results on MetaX C500X

Verified across `docker` mode (through `hiker-gpud` unix socket + `Launcher` + `Broker` with
A/B/A/B enabled + `gate.decide()`) and `direct` mode (inside the target MetaX sglang container):

| Submission | Passed | `score_mean` (`sol_score`) | Geomean latency | vs Baseline | vs SOL | `ab_unstable` |
|---|---:|---:|---:|---:|---:|---:|
| `seed` (eager PyTorch reference) | 4/4 | `0.1007` | `1.3972 ms` | `0.1969x` | `0.0954x` | - |
| `baseline.py` (stock Triton, frozen) | 4/4 | `0.5000` (par) | `0.2751 ms` | `1.0000x` | `0.4844x` | - |
| `triton_multirow` (tuned Triton) | 4/4 | `0.7877` | `0.1759 ms` | `1.5641x` | `0.7576x` | `0` |
| `maca_cpp_vec8` (native `mxcc` C++) | 4/4 | **`0.8153`** | **`0.1694 ms`** | **`1.6236x`** | **`0.7865x`** | `0` |

Per-workload official A/B/A/B latency of `maca_cpp_vec8` (128-bit `uint4` 8x bf16 vectorized
loads/stores + 64-lane wavefront `__shfl_xor_sync` + register-cached `float2` weights):

| Workload | `sol_ms` | Reference | Triton baseline | `maca_cpp_vec8` | Speedup vs Ref | Speedup vs Base | `sol_score` | ABAB spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096x4096` | `0.0471` | `0.5551 ms` | `0.1196 ms` | `0.0808 ms` | `6.87x` | `1.48x` | `0.6824` | `0.48%` |
| `16384x4096` | `0.1885` | `1.9037 ms` | `0.3660 ms` | `0.2212 ms` | `8.60x` | `1.65x` | `0.8441` | `0.08%` |
| `8192x8192` | `0.1885` | `1.8996 ms` | `0.3834 ms` | `0.2145 ms` | `8.85x` | `1.79x` | `0.8820` | `0.02%` |
| `32768x2048` | `0.1885` | `1.8955 ms` | `0.3415 ms` | `0.2148 ms` | `8.82x` | `1.59x` | `0.8529` | `0.18%` |

## Quick check

```bash
HIKER_ACCEL=metax hiker op check ops/Custom/metax_rmsnorm
```
