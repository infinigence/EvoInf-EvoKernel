"""Reference implementation for Iluvatar/rmsnorm."""

import torch

EPS = 1e-6


def get_inputs(axes, device):
    m = int(axes["M"])
    n = int(axes["N"])
    x = torch.randn((m, n), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n,), dtype=torch.bfloat16, device=device)
    return {"x": x, "weight": weight}


def run(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return (xf * rrms).to(x.dtype) * weight
