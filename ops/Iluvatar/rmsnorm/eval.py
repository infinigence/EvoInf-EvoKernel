"""CoreX-verified custom evaluator for Iluvatar/rmsnorm.

Implements the sol-execbench CLI and JSONL output contract:
    python3 eval.py <problem_dir> --solution <solution.json> --config <config.json>
                    --timeout <seconds> -o <traces.jsonl>

Correctness checks:
  - exact output count, shape, and dtype
  - all output values finite (no NaN / Inf)
  - fp32 torch.allclose within workload tolerance (max_atol / max_rtol)
  - input tensors are not mutated in place

Timing:
  - warmup runs followed by L2-flush-separated CUDA Event timing (median ms)
  - supports benchmark_reference for eval.abab live pairing
"""

import argparse
import importlib.util
import json
import pathlib
import statistics
import sys
import types

import torch


def load_module(name: str, path: pathlib.Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def as_list(out):
    return list(out) if isinstance(out, (tuple, list)) else [out]


def time_ms(fn, args, warmup: int, iters: int, l2_flush: torch.Tensor) -> float:
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        l2_flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("problem_dir")
    p.add_argument("--solution", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("-o", "--output", required=True)
    a = p.parse_args()

    problem = pathlib.Path(a.problem_dir)
    definition = json.loads((problem / "definition.json").read_text())
    workloads = [
        json.loads(ln)
        for ln in (problem / "workload.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    cfg = json.loads(pathlib.Path(a.config).read_text())
    sol_path = pathlib.Path(a.solution)
    solution = json.loads(sol_path.read_text())
    file, _, symbol = solution["spec"]["entry_point"].partition("::")
    symbol = symbol or "run"

    out_path = pathlib.Path(a.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref_file = out_path.parent / "_reference.py"
    ref_file.write_text(definition["reference"])
    ref = load_module("_hiker_iluvatar_reference", ref_file)
    user = load_module("_hiker_iluvatar_solution", sol_path.parent / file)
    user_fn, ref_fn = getattr(user, symbol), ref.run
    get_inputs = getattr(ref, definition.get("custom_inputs_entrypoint") or "get_inputs")
    names = list(definition["inputs"])
    device = torch.device("cuda:0")
    hw_name = torch.cuda.get_device_name(0)
    # 32 MiB flush buffer exceeds BI-V150's 16 MiB L2 cache and helps clear TG-V300 caches.
    l2_flush = torch.empty(32 * 1024 * 1024, dtype=torch.int8, device=device)

    warmup = int(cfg.get("warmup_runs", 10))
    iters = int(cfg.get("iterations", 50))
    seed = int(cfg.get("seed", 0))
    bench_ref = bool(cfg.get("benchmark_reference"))

    with open(out_path, "w") as out:
        for w in workloads:
            ev = {
                "status": "PASSED",
                "performance": {},
                "environment": {"hardware": hw_name},
            }
            try:
                torch.manual_seed(seed)
                inputs = get_inputs(w["axes"], device)
                args = [inputs[n] for n in names]
                snaps = [t.clone() if isinstance(t, torch.Tensor) else t for t in args]
                want = as_list(ref_fn(*args))
                got = as_list(user_fn(*args))
                if any(
                    isinstance(t, torch.Tensor) and not torch.equal(t, s)
                    for t, s in zip(args, snaps)
                ):
                    ev["status"] = "RUNTIME_ERROR"
                    ev["log"] = "solution mutated input tensor in place"
                elif len(got) != len(want):
                    ev["status"] = "INCORRECT_NUMERICAL"
                    ev["log"] = f"output count {len(got)} != {len(want)}"
                else:
                    tol = w.get("tolerance") or {}
                    atol = float(tol.get("max_atol", 1e-2))
                    rtol = float(tol.get("max_rtol", 1e-2))
                    ok = True
                    for g, r in zip(got, want):
                        if not isinstance(g, torch.Tensor) or g.shape != r.shape or g.dtype != r.dtype:
                            ok = False
                            ev["log"] = "output shape/dtype mismatch"
                            break
                        if not torch.isfinite(g).all().item():
                            ok = False
                            ev["log"] = "output contains NaN or Inf"
                            break
                        if not torch.allclose(g.float(), r.float(), atol=atol, rtol=rtol):
                            ok = False
                            max_abs = (g.float() - r.float()).abs().max().item()
                            ev["log"] = f"allclose failed (max_abs={max_abs:.4g}, atol={atol}, rtol={rtol})"
                            break
                    if not ok:
                        ev["status"] = "INCORRECT_NUMERICAL"
                    else:
                        ev["performance"]["latency_ms"] = time_ms(
                            user_fn, args, warmup, iters, l2_flush
                        )
                        if bench_ref:
                            ev["performance"]["reference_latency_ms"] = time_ms(
                                ref_fn, args, warmup, iters, l2_flush
                            )
            except Exception as e:  # report, keep going with the next workload
                ev["status"] = "RUNTIME_ERROR"
                ev["log"] = repr(e)
            out.write(
                json.dumps(
                    {
                        "definition": definition["name"],
                        "workload": {"uuid": w["uuid"], "axes": w["axes"]},
                        "evaluation": ev,
                    }
                )
                + "\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
