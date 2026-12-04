"""
Fused MoE half-layer at the Qwen4-35B-A3B shape (qwen4_moe: D 2048, LR 256, 256 experts, top-8, INTER 512), routed K4 with a K4, K5, K6 or K8 shared expert,
and at the served Qwen3.8-Flash-Next shape (routed K4, shared K6) as the control, on synthetic weights (random trellis words, which are valid EXL3 tensors):

  - the shape is instantiated (exl3_moe_fused_supported)
  - MoE output (workspace ydbg) matches a reference built from weights reconstructed by the separate reconstruct kernel (dense fp32 expert MLPs),
    driven by the kernel's own mixer output, top-k picks and weights (routing-independent: a near-tie in the router cannot flake it)
  - router scores match mixed @ router^T
  - the kernel variants agree bitwise: core5 == mf9 split launches (rows <= 4), one 5..8-row launch == 4 + rest split, mv2 grids == mf9,
    glue2 front end == mf9 (workspace front-end outputs and the final stack), with per-row and with group-scaled mixer weights
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib.compare import rel_err
from testlib.exl3 import dequant, generator, rand_scale, rand_trellis

pytestmark = pytest.mark.rocm_only

SHAPES = {   # (D, H, LR, NEXP, TOPK, INTER, RB, SB)
    "flashnext-k4s6": (2560, 4, 320, 512, 10, 640, 4, 6),
    "qwen4moe-k4s4": (2048, 4, 256, 256, 8, 512, 4, 4),
    "qwen4moe-k4s5": (2048, 4, 256, 256, 8, 512, 4, 5),
    "qwen4moe-k4s6": (2048, 4, 256, 256, 8, 512, 4, 6),
    "qwen4moe-k4s8": (2048, 4, 256, 256, 8, 512, 4, 8),
}
VAR_SPLIT, VAR_MV2, VAR_GLUE2 = 0x160000 | 0x1000, 0x160000 | 0x1000 | 0x200000, 0x160000 | 0x1000 | 0x400000
TOL = 1e-2


def _require():
    if not (torch.version.hip and torch.cuda.is_available() and hasattr(torch.ops, "mf9") and hasattr(torch.ops.mf9, "half")):
        pytest.skip("fused MoE half-layer is ROCm only")


@pytest.fixture(scope = "module", params = [(k, gs) for k in SHAPES for gs in (False, True)], ids = [f"{k}-{'gs' if gs else 'rs'}" for k in SHAPES for gs in (False, True)])
def layer(request):
    _require()
    name, gs = request.param
    shape = SHAPES[name]
    D, H, LR, NEXP, TOPK, INTER, RB, SB = shape
    MR = LR + H
    dev = torch.device("cuda")
    g = generator(7 + SB)
    ri = lambda n: torch.randint(-128, 128, (n,), dtype = torch.int8, generator = g).to(dev)
    L = {
        "shape": shape,
        "fn": ri(MR * H * D), "upt": ri(H * (D // 4) * LR * 4),
        "fn_scale": (torch.rand(MR * H * D // 128 if gs else MR, generator = g) * 0.02 + 0.001).to(dev),
        "up_scale": (torch.rand(H * D * ((LR + 63) // 64) if gs else H * D, generator = g) * 0.02 + 0.001).to(dev),
        "w_h": (torch.randn(H * D, generator = g) * 0.5 + 1).half().to(dev),
        "router": (torch.randn(NEXP * D, generator = g) * 0.1).half().to(dev),
        "sgate": (torch.randn(D, generator = g) * 0.1).half().to(dev),
    }
    units = []
    for u in range(NEXP + 1):
        K = SB if u == NEXP else RB
        units.append({p: (rand_trellis(k, n, K, g, dev), rand_scale(k, g, dev), rand_scale(n, g, dev), K)
                      for p, (k, n) in (("g", (D, INTER)), ("u", (D, INTER)), ("d", (INTER, D)))})
    L["units"] = units
    L["wt"] = torch.tensor([units[u][p][0].data_ptr() for u in range(NEXP + 1) for p in "gud"], dtype = torch.int64, device = dev)
    L["svt"] = torch.tensor([units[u][p][i].data_ptr() for u in range(NEXP + 1) for p in "gud" for i in (1, 2)], dtype = torch.int64, device = dev)
    if not ext.exl3_moe_fused_supported(*shape):
        L["off"] = None
        return L
    L["off"] = ext.exl3_moe_fused_ws_offsets(*shape)
    return L


def _launch(L, x, variant, core5 = False):
    """x (R, H, D) fp32 -> (output stack, workspace copy)"""
    R, (D, H) = x.shape[0], L["shape"][:2]
    ws = torch.zeros((L["off"][-1],), dtype = torch.uint8, device = x.device)
    xv = x.clone().view(1, R, H, D)
    args = (xv, L["fn"], L["fn_scale"], L["upt"], L["up_scale"], L["w_h"], L["router"], L["sgate"], L["wt"], L["svt"], ws, 1e-6, 1)
    if core5:
        ext.exl3_moe_fused_half(*args, *L["shape"])
    else:
        torch.ops.mf9.half(*args, 0, variant, *L["shape"])
    torch.cuda.synchronize()
    return xv.view(R, H, D).clone(), ws


def _view(L, ws, i, dtype, n):
    return ws[L["off"][i]: L["off"][i + 1]].view(dtype)[:n]


def _mlp_ref(unit, m):
    w = lambda p: dequant(unit[p][0], unit[p][1], unit[p][2], unit[p][3]).float()
    gg = (m.float() @ w("g")).half().float()
    uu = (m.float() @ w("u")).half().float()
    a = (torch.nn.functional.silu(gg) * uu).half().float()
    return a @ w("d")


def _x(L, R, seed):
    D, H = L["shape"][:2]
    return torch.randn((R, H, D), generator = generator(seed)).cuda()


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
@torch.inference_mode()
def test_matches_reconstruct_reference(layer, rows):
    assert layer["off"] is not None, f"shape {layer['shape']} is not instantiated"
    D, H, LR, NEXP, TOPK = layer["shape"][:5]
    x = _x(layer, rows, 100 + rows)
    out, ws = _launch(layer, x, VAR_SPLIT)
    assert torch.isfinite(out).all() and not torch.equal(out, x)
    mixed = _view(layer, ws, 3, torch.half, rows * D).view(rows, D)
    scores = _view(layer, ws, 4, torch.half, rows * NEXP).view(rows, NEXP)
    sgl = _view(layer, ws, 5, torch.float, rows)
    seldbg = _view(layer, ws, 9, torch.int32, 1024)
    err = rel_err(scores.float(), mixed.float() @ layer["router"].view(NEXP, D).float().T)
    assert err < TOL, f"rows={rows}: router scores rel err {err:.2e}"
    sel = seldbg[: rows * TOPK].view(rows, TOPK).long().cpu()
    wb = 128 if rows > 4 else 64
    wts = seldbg[wb: wb + rows * TOPK].to(torch.int16).view(torch.half).float().view(rows, TOPK).cpu()
    assert all(len(set(sel[r].tolist())) == TOPK and int(sel[r].min()) >= 0 and int(sel[r].max()) < NEXP for r in range(rows))
    ref = torch.sigmoid(sgl).unsqueeze(1) * _mlp_ref(layer["units"][NEXP], mixed)
    for r in range(rows):
        for k in range(TOPK):
            ref[r] += float(wts[r, k]) * _mlp_ref(layer["units"][int(sel[r, k])], mixed[r: r + 1])[0]
    ydbg = _view(layer, ws, 8, torch.float, rows * D).view(rows, D)
    err = rel_err(ydbg, ref)
    assert err < TOL, f"rows={rows}: fused MoE output vs reconstruct rel err {err:.2e}"


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8])
@torch.inference_mode()
def test_variants_agree_bitwise(layer, rows):
    assert layer["off"] is not None, f"shape {layer['shape']} is not instantiated"
    x = _x(layer, rows, 200 + rows)
    split, _ = _launch(layer, x, VAR_SPLIT)
    mv2, _ = _launch(layer, x, VAR_MV2)
    assert torch.equal(split, mv2), f"rows={rows}: mv2 grids != mf9 split launches"
    _, ws0 = _launch(layer, x, VAR_SPLIT)
    glue2, ws2 = _launch(layer, x, VAR_GLUE2)
    off = layer["off"]
    for i, name in ((1, "dots"), (2, "post"), (3, "mixed"), (4, "scores"), (5, "sgl")):
        assert torch.equal(ws0[off[i]: off[i + 1]], ws2[off[i]: off[i + 1]]), f"rows={rows}: glue2 {name} differs"
    assert torch.equal(split, glue2), f"rows={rows}: glue2 output stack differs"
    if rows <= 4:
        core5, _ = _launch(layer, x, 0, core5 = True)
        assert torch.equal(split, core5), f"rows={rows}: mf9 != core5"
    else:
        parts = torch.cat([_launch(layer, x[lo: lo + 4].contiguous(), VAR_SPLIT)[0] for lo in range(0, rows, 4)])
        assert torch.equal(split, parts), f"rows={rows}: one launch != 4 + {rows - 4} split"
