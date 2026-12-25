"""Custom evaluator for MetaX C500X (MACA PyTorch) RMSNorm.

Implements the same CLI and traces.jsonl contract as `sol-execbench` (see docs/custom_ops.md)
so hiker can drive MetaX evaluations inside the official MACA sglang image without requiring
an NVIDIA CUDA / sol-execbench stack.
"""

import argparse
import importlib.util
import json
import os
import pathlib
import statistics
import sys

# Avoid leaving root-owned __pycache__ files inside broker snapshot directories
# when stock vendor images run as uid 0.
sys.dont_write_bytecode = True

# MetaX sglang images install PyTorch in /opt/conda/bin, which is not on the default
# non-login container PATH used by `docker create`. Re-exec with conda's python3 if needed.
if importlib.util.find_spec("torch") is None:
    _CONDA_PY = "/opt/conda/bin/python3"
    if os.path.isfile(_CONDA_PY) and os.path.realpath(sys.executable) != os.path.realpath(
        _CONDA_PY
    ):
        _conda_bin = "/opt/conda/bin"
        _path = os.environ.get("PATH", "")
        if _conda_bin not in _path.split(":"):
            os.environ["PATH"] = f"{_conda_bin}:{_path}" if _path else _conda_bin
        os.execv(_CONDA_PY, [_CONDA_PY, *sys.argv])

import torch  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def as_list(out):
    return list(out) if isinstance(out, (tuple, list)) else [out]


def time_ms(fn, args, warmup, iters):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def outputs_match(got, want, atol, rtol):
    if len(got) != len(want):
        return False
    for g, r in zip(got, want):
        if g.shape != r.shape or g.dtype != r.dtype:
            return False
        gf, rf = g.float(), r.float()
        if not torch.isfinite(gf).all():
            return False
        if not torch.allclose(gf, rf, atol=atol, rtol=rtol):
            return False
    return True


def main():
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
        json.loads(ln) for ln in (problem / "workload.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    cfg = json.loads(pathlib.Path(a.config).read_text())
    sol_path = pathlib.Path(a.solution)
    solution = json.loads(sol_path.read_text())
    file, _, symbol = solution["spec"]["entry_point"].partition("::")

    ref_file = pathlib.Path(a.output).parent / "_reference.py"
    ref_file.write_text(definition["reference"])
    ref = load_module("_hiker_reference", ref_file)
    user = load_module("_hiker_solution", sol_path.parent / file)
    user_fn, ref_fn = getattr(user, symbol), ref.run
    get_inputs = getattr(ref, definition.get("custom_inputs_entrypoint") or "get_inputs")
    names = list(definition["inputs"])
    device = torch.device("cuda:0")
    hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "MetaX GPU"

    with open(a.output, "w") as out:
        for w in workloads:
            ev = {"status": "PASSED", "performance": {}, "environment": {"hardware": hw}}
            try:
                torch.manual_seed(int(cfg.get("seed", 0)))
                inputs = get_inputs(w["axes"], device)
                args = [inputs[n] for n in names]
                want = as_list(ref_fn(*args))
                got = as_list(user_fn(*args))
                torch.cuda.synchronize()
                tol = w.get("tolerance") or {}
                atol, rtol = tol.get("max_atol", 1e-2), tol.get("max_rtol", 1e-2)
                if not outputs_match(got, want, atol, rtol):
                    ev["status"] = "INCORRECT_NUMERICAL"
                else:
                    warmup = int(cfg.get("warmup_runs", 10))
                    iters = int(cfg.get("iterations", 50))
                    ev["performance"]["latency_ms"] = time_ms(user_fn, args, warmup, iters)
                    if cfg.get("benchmark_reference"):
                        ev["performance"]["reference_latency_ms"] = time_ms(
                            ref_fn, args, warmup, iters
                        )
            except Exception as e:
                ev["status"] = "RUNTIME_ERROR"
                ev["log"] = repr(e)
            out.write(json.dumps({
                "definition": definition["name"],
                "workload": {"uuid": w["uuid"], "axes": w["axes"]},
                "evaluation": ev,
            }) + "\n")
            out.flush()
            print(f"{w['uuid']}: {ev['status']} {ev['performance']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
