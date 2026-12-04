"""
qsa_prefill_wmma (4-row union WMMA sparse prefill) against the Triton reference qsa_sparse_attend_rows, at the q head counts
it serves with 2 kv heads (Qwen3.8-Flash-Next 24, Qwen4-35B-A3B 16), and the sparse_attend gate that routes prefill chunks to it.
"""
import pytest
import torch

pytestmark = pytest.mark.rocm_only

HD, NKV, PAGE, KPAD = 256, 2, 256, 2080


def _case(H, R, ctx, seed):
    g = torch.Generator().manual_seed(seed)
    npages = ctx // PAGE
    bt = torch.randperm(npages, generator = g).int()
    k = (torch.randn((npages * PAGE, NKV, HD), generator = g) * 0.5).half()
    v = torch.randn((npages * PAGE, NKV, HD), generator = g).half()
    q = (torch.randn((R, H, HD), generator = g) * 0.5).half()
    idx = torch.full((R, KPAD), -1, dtype = torch.int32)
    for r in range(R):
        pos = ctx - R + r
        nblk = pos // 4 + 1
        blocks = torch.randperm(nblk, generator = g)[:min(nblk, KPAD // 4 - 1)].sort().values
        blocks = torch.unique(torch.cat([blocks, torch.tensor([pos // 4])]))
        tok = (blocks.unsqueeze(1) * 4 + torch.arange(4)).flatten()
        tok = torch.where(tok <= pos, tok, torch.full_like(tok, -1))
        idx[r, :tok.numel()] = tok.int()
    return [t.cuda() for t in (q, k, v, idx, bt)]


@pytest.mark.parametrize("H", [24, 16])
@pytest.mark.parametrize("R", [1, 7, 64, 257])
def test_wmma_matches_triton(H, R):
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP kernel")
    from exllamav3.modules.attention_fn.qsa_prefill_hip import qsa_prefill_wmma
    from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows
    q, k, v, idx, bt = _case(H, R, 8192, H * 1000 + R)
    scale = HD ** -0.5
    ref = qsa_sparse_attend_rows(q, k, v, idx, scale, block_table = bt.unsqueeze(0).expand(R, -1).contiguous(), page_size = PAGE)
    out = qsa_prefill_wmma(q, k, v, idx, scale, bt, PAGE)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    err = (out.float() - ref.float()).abs().max().item()
    assert err < 4e-3, f"max abs err {err}"


@pytest.mark.parametrize("H, ok", [(24, True), (16, True), (32, False), (12, False)])
def test_prefill_gate_takes_served_head_counts(H, ok):
    from exllamav3.modules.attention_fn.qsa_prefill_hip import wmma_shape_ok
    assert wmma_shape_ok(H, NKV, HD, PAGE, KPAD) == ok
    assert not wmma_shape_ok(H, NKV, HD, PAGE, KPAD + 32)
