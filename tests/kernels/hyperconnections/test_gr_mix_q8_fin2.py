"""
gr_mix_q8 finalize, EXL3_GR_FIN2=1 (rank sweep loaded up front, group scales and LR compile-time) against the default kernel:
bitwise on post and mixed at the low rank it serves (Qwen4-35B-A3B 256; Flash-Next 320 keeps the default kernel), 1..4 rows and an 8-row
two-group call, per-row and group scales, half and float output, with and without post. The switch is read once per process,
so each arm runs in its own interpreter.
"""
import os
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.rocm_only

CASES = [(D, LR, R, gs, half, post) for D, LR in ((2048, 256), (2560, 320)) for R in (1, 2, 3, 4, 8)
         for gs in (False, True) for half in (False, True) for post in (False, True)]

ARM = r"""
import sys, torch
from exllamav3.ext import exllamav3_ext as ext
out = {}
for i, (D, LR, R, gs, half, post) in enumerate(eval(sys.argv[2])):
    g = torch.Generator().manual_seed(i)
    M = LR + (4 if post else 0)
    ri = lambda *s: torch.randint(-128, 128, s, dtype = torch.int8, generator = g).cuda()
    rf = lambda n, a, b: (torch.rand(n, generator = g) * a + b).cuda()
    streams = torch.randn((R, 4, D), generator = g).cuda()
    fn, upt = ri(M, 4 * D), ri(4, D // 4, LR, 4)
    fn_scale = rf(M * 4 * D // 128 if gs else M, 0.02, 0.001)
    up_scale = rf(4 * D * ((LR + 63) // 64) if gs else 4 * D, 0.02, 0.001)
    w = (torch.randn(4 * D, generator = g) * 0.5 + 1).half().cuda()
    dots = torch.zeros((R, M + 1, 4), device = "cuda")
    p = torch.zeros((R, 4), device = "cuda") if post else None
    mixed = torch.zeros((R, D), dtype = torch.half if half else torch.float, device = "cuda")
    ext.gr_mix_q8(streams, fn, fn_scale, upt, up_scale, w, 1e-6, dots, p, mixed)
    out[i] = (mixed.cpu(), None if p is None else p.cpu())
torch.save(out, sys.argv[1])
"""


def _arm(tmp_path, fin2):
    path = tmp_path / f"fin2-{fin2}.pt"
    env = {k: v for k, v in os.environ.items() if k != "EXL3_GR_FIN2"} | ({"EXL3_GR_FIN2": "1"} if fin2 else {})
    subprocess.run([sys.executable, "-c", ARM, str(path), repr(CASES)], env = env, check = True)
    return torch.load(path)


def test_fin2_matches_default_bitwise(tmp_path):
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("gr_mix_q8 is ROCm only here")
    base, fin2 = _arm(tmp_path, False), _arm(tmp_path, True)
    bad = [CASES[i] for i in base if not torch.equal(base[i][0], fin2[i][0])
           or (base[i][1] is not None and not torch.equal(base[i][1], fin2[i][1]))]
    assert not bad, f"(D, LR, R, gs, half, post) differ: {bad}"
    assert all(torch.isfinite(base[i][0].float()).all() and base[i][0].abs().sum() > 0 for i in base)
