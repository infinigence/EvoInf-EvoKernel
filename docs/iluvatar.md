# Iluvatar CoreX Backend (BI-V150 & TG-V300)

This guide covers running `EvoInf-EvoKernel` (`hiker`) on Iluvatar CoreX GPUs:

| Product name (`ixsmi`) | CoreX arch | Triton arch | Warp size | SLB / SM | Status |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `Iluvatar BI-V150` / `BI-V150S` / `MR-V100` | `ivcore11` | `71` | `64` | 128 KB | **Verified end-to-end on BI-V150** |
| `Iluvatar TG-V200` | `ivcore20` | `80` | `64` | 256 KB | Mapped (unit-tested) |
| `Iluvatar TG-V300 OAM` / `TG-V300 PCIe` / `ZN-V300` | `ivcore30` | `81` | `64` | 192 KB | **Verified end-to-end on TG-V300 OAM** (72 GB/die, cc 8.1, 20 SMs, 16 MiB L2, `IX1`/`IX2` IXLinks) |

## Quick start

```bash
source scripts/env_iluvatar.sh

# 1. Verify accelerator detection and GPU occupancy
hiker gpus
python3 -c "from hiker.bench.adapters.sol_execbench.provider import detect_gpu; print(detect_gpu())"

# 2. Check the built-in CoreX custom op
hiker op check ops/Iluvatar/rmsnorm

# 3. Start the GPU lease daemon pinned to idle GPUs (example: GPU 0 only)
mkdir -p /tmp/hiker-iluvatar/leases
HIKER_GPU_SOCKET=/tmp/hiker-iluvatar/gpu.sock \
HIKER_GPU_LEASE_DIR=/tmp/hiker-iluvatar/leases \
hiker-gpud --socket /tmp/hiker-iluvatar/gpu.sock --allow "$PWD/runs" --gpus 0
```

## Notes

- **`ixsmi` differences from `nvidia-smi`**: `ixsmi` supports the exact CSV fields used by `query()` (`index,memory.free,memory.used,memory.total,utilization.gpu`, `index,uuid`, `gpu_uuid,pid`), but does **not** expose `compute_cap`. `IluvatarBackend.describe()` queries `name,memory.total` and infers `ivcore11` / `ivcore20` / `ivcore30` from the product name.
- **No-Docker execution**: `scripts/env_iluvatar.sh` sets `HIKER_EXEC=direct` and `HIKER_NO_CONTAINER=1` so `hiker` runs directly inside a CoreX container or host without requiring Docker-in-Docker.
- **Profilers**: `ixkn-cli` and `ixsys` are registered in `runner.PROFILERS`, and `*.ixkn-rep` / `*.ixsys-rep` / `*.ixkn` / `*.ixsys` are ignored in task git repos (`vcs.DEFAULT_GITIGNORE`).
- **Flow**: Use `ralph_loop_variants/iluvatar-triton-cuda` for Triton + CoreX CUDA C++ optimization loops (`warp_size=64`, no NVIDIA PTX/WGMMA/TMA/CuTe DSL).
- **Cursor CLI driver**: When `cursor-agent` is installed and logged in locally, configure `driver: cursor` with a Cursor model slug (for example `deepseek-v41-flash-1017-high` or `deepseek-v41-flash-1017-max`; omit `base_url` / `api_key_env` to use the local Cursor account login):

```yaml
flow:
  name: ralph_loop_variants/iluvatar-triton-cuda
  max_round_secs: 900
  min_round_secs: 120
  max_idle: 3
  agents:
    - name: deepseek
      driver: cursor
      model: deepseek-v41-flash-1017-high
```

## Verified end-to-end bring-up (`ops/Iluvatar/rmsnorm`)

Both BI-V150 (`ivcore11`) and TG-V300 OAM (`ivcore30`) passed full end-to-end verification (`hiker gpus`, `hiker-gpud` direct lease, `prepare_baseline`, PyTorch seed `4/4`, Triton fused RMSNorm `hiker selftest --full` `4/4`, and `hiker gpu-run ixkn-cli --set default`):

| GPU | CoreX / Triton | PyTorch seed geomean | Triton fused geomean | Speedup (geomean) | `ixkn-cli` |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Iluvatar BI-V150` (`ivcore11`) | CoreX 5.1.0 / Triton 3.6.0 (`arch=71, warp=64`) | `0.4722 ms` | `0.0639 ms` | `7.53×` | `rc=0` |
| `Iluvatar TG-V300 OAM` (`ivcore30`) | CoreX 5.1.0 / Triton 3.6.0 (`arch=81, warp=64`) | `0.3305 ms` | `0.0293 ms` | `11.25×` | `rc=0` (`1,087.52 GB/s`) |
