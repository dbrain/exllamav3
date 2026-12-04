"""
FusedMoEHalf.why_not: the fused half-layer runs one routed and one shared bit width, so a block whose projections mix
widths (auryn's Qwen4 4.05 bpw layer 39: shared gate/up K5, down K6) must fall back instead of running at the gate's K.
Stand-in blocks at the Qwen4-35B-A3B shape, so block_status also checks that routed K4 / shared K5 is instantiated.
"""
from types import SimpleNamespace as NS

import pytest

from exllamav3.modules import moe_fused
from exllamav3.modules.block_sparse_mlp_routing import routing_std

pytestmark = pytest.mark.skipif(not hasattr(moe_fused.ext, "exl3_moe_fused_half"), reason = "fused MoE half-layer is ROCm only")


def _lin(K):
    return NS(inner = NS(K = K, mul1 = True, mcg = False, bias = None))


def _block(routed = (4, 4, 4), shared = (5, 5, 5), n = 256):
    sh = NS(gates = [_lin(shared[0])], ups = [_lin(shared[1])], downs = [_lin(shared[2])])
    mlp = NS(routing_fn = routing_std, routing_gate = _lin(16), shared_gate = _lin(16), shared_experts = sh, shared_experts_post_norm = None,
             num_experts = n, num_experts_per_tok = 8, hidden_size = 2048, intermediate_size = 512, gates = [_lin(routed[0]) for _ in range(n)], ups = [_lin(routed[1]) for _ in range(n)],
             downs = [_lin(routed[2]) for _ in range(n - 1)] + [_lin(routed[2] if len(routed) < 4 else routed[3])])
    return NS(mlp_hc = NS(use_q8 = True, hc_mult = 4, fn_q8 = NS(shape = (256 + 4,))), mlp = mlp, mlp_norm = None)


@pytest.mark.parametrize("routed, shared, ok", [
    ((4, 4, 4), (5, 5, 5), True),
    ((4, 4, 4), (5, 5, 6), False),
    ((4, 4, 4), (6, 5, 5), False),
    ((4, 4, 4, 5), (6, 6, 6), False),
], ids = ["uniform", "shared-down", "shared-gate", "one-routed-down"])
def test_mixed_bit_widths_fall_back(routed, shared, ok):
    why = moe_fused.FusedMoEHalf.why_not(_block(routed, shared))
    assert (why is None) == ok, why
    assert moe_fused.block_status(_block(routed, shared)) == why
