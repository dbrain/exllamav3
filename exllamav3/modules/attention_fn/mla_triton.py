"""
Triton kernels for multi-head latent attention (DeepSeek-V2/V3, Kimi-Linear).

The cache holds the compressed latent and the shared RoPE key, one "kv head" each:

    ckv  (num_pages, page_size, 1, kv_lora_rank)      e.g. 512
    kpe  (num_pages, page_size, 1, qk_rope_head_dim)  e.g. 64

Attention runs in absorbed form throughout: queries are multiplied by W_UK before they get here,
so they live in the latent space and nothing per-head is ever materialized for K or V.

    scores = q_lat @ ckv^T + q_pe @ kpe^T
    o_lat  = softmax(scale * scores) @ ckv

Three differences from the regular paged kernels in triton_paged.py:

  - The QK contraction spans kv_lora_rank + qk_rope_head_dim, which is not a power of two (576 for
    every current model) and so cannot index with a single tl.arange. It runs as two tl.dots
    accumulating into one score tile, which also keeps the RoPE half in its own tensor where it can
    stay fp16 while the latent half is quantized later.
  - V *is* K. In fp16 the latent tile is loaded once in the (BLOCK_N, D_c) orientation and
    transposed for the score dot; the quantized path instead runs the shared plane loaders from
    triton_paged.py once per orientation -- still fewer DRAM bytes than one fp16 load at any width.
  - There is one kv head, so the head axis carries the tl.dot M dimension in the decode kernel and
    BLOCK_H (heads per program) decides whether the kernel is compute- or bandwidth-bound.

The quantized cache (CacheLayer_MLA_quant) reuses the whole MHA cache-quant stack: the packed
format is exactly CacheLayer_quant's (32-value groups, absmax midpoint grid, power-of-two bit
planes, values stored in the H32-rotated domain), written by the same CUDA quantizer
(quant_cache_cont) and read by the same Triton plane loaders (_qc_load_kt/_qc_load_v with one kv
head). The H32 fold works as in the MHA kernels: q_lat is pre-rotated in-kernel (32-blocks never
cross the 512-wide latent's group boundaries), scores come out exact because H32 is orthogonal,
and the PV accumulator lives in the rotated domain until a single post-rotation at the final
normalization (split partials stay rotated; the combine kernel rotates). The RoPE key is small
and shared by every head, so it stays fp16 unconditionally.

Everything else follows triton_paged.py: cache_seqlens is read on the device, the split count and
block-table width are runtime arguments, and the grid derives from allocation-time constants, so
these kernels stay CUDA-graph-safe.
"""

import math
import os

import torch

from ...util.tensor import g_tensor_cache
from .smem import pick_config, shared_bytes, halving_ladder

# Debug aid: synchronize and error-check after every MLA kernel launch, so an async illegal
# memory access is attributed to the kernel that caused it instead of a later sync point
_debug_sync = os.environ.get("EXL3_MLA_DEBUG_SYNC", "0") != "0"

# Temporary debug overrides for the qc decode config (unset = tuned defaults)
_qc_bn_override = int(os.environ.get("EXL3_MLA_QC_BN", "0") or "0")
_qc_trans_override = os.environ.get("EXL3_MLA_QC_TRANS")

def _dbg_sync(tag, device):
    # NOTE: must sync the device the kernel launched on -- torch.cuda.synchronize() without an
    # argument syncs the ambient current device, which in a multi-device layer split is usually
    # NOT the layer's device, and the attribution becomes meaningless
    if _debug_sync:
        try:
            torch.cuda.synchronize(device)
        except Exception as e:
            raise RuntimeError(f"MLA debug sync failed after {tag} on {device}: {e}") from e

import triton
import triton.language as tl

from .triton_paged import _qc_load_kt, _qc_load_v, _rot_h32

@triton.jit(do_not_specialize = ["append_len", "num_pages_per_seq"])
def _mla_kv_quant_scatter_kernel(
    tmp_q,               # (rows, N_G * BITS) int32, packed by quant_cache_cont
    tmp_s,               # (rows, N_G) fp16 group scales
    kpe_new,             # (rows, D_r) fp16
    qk,                  # (pages, page_size, N_G * BITS) int32
    sk,                  # (pages, page_size, N_G) fp16
    kpe_cache,           # (pages, page_size, 1, D_r) fp16
    block_table,
    cache_seqlens,
    num_pages_per_seq,
    append_len,          # runtime: chunk lengths vary freely without recompiling
    page_size: tl.constexpr,
    W_TOT: tl.constexpr,     # N_G * BITS packed words per row
    W_PAD: tl.constexpr,     # next pow2 (tl.arange needs it; W_TOT = 48/80/96/112 for odd widths)
    N_G: tl.constexpr,
    D_r: tl.constexpr,
):
    """Scatter contiguously quantized latent rows plus their fp16 rope keys into the paged
    cache. Quantization itself runs in the CUDA kernel (same packed format as the MHA cache);
    this only places the rows."""
    row = tl.program_id(0)
    batch = row // append_len
    pos = row - batch * append_len

    abs_pos = tl.load(cache_seqlens + batch) + pos
    page = abs_pos // page_size
    page_off = abs_pos - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page)
    tok = phys * page_size + page_off

    w = tl.arange(0, W_PAD)
    mask_w = w < W_TOT
    tl.store(qk + tok * W_TOT + w, tl.load(tmp_q + row * W_TOT + w, mask = mask_w), mask = mask_w)
    g = tl.arange(0, N_G)
    tl.store(sk + tok * N_G + g, tl.load(tmp_s + row * N_G + g))
    if D_r > 0:
        r = tl.arange(0, D_r)
        tl.store(kpe_cache + tok * D_r + r, tl.load(kpe_new + row * D_r + r))


@triton.jit(do_not_specialize = ["append_len", "num_pages_per_seq"])
def _mla_kv_update_kernel(
    ckv_new,             # (bsz, len, D_c)
    kpe_new,             # (bsz, len, D_r)
    ckv_cache,           # (pages, page_size, D_c)
    kpe_cache,           # (pages, page_size, D_r)
    block_table,
    cache_seqlens,
    num_pages_per_seq,
    append_len,          # runtime: chunk lengths vary freely without recompiling
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_r: tl.constexpr,
):
    """Append one chunk of latent + rope rows to the paged cache. Both widths move in one
    launch; the ext fp16 append kernel requires K and V to be the same shape, which they are
    not here."""
    row = tl.program_id(0)
    batch = row // append_len
    pos = row - batch * append_len

    abs_pos = tl.load(cache_seqlens + batch) + pos
    page = abs_pos // page_size
    page_off = abs_pos - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page)
    tok = phys * page_size + page_off

    offs_c = tl.arange(0, D_c)
    tl.store(ckv_cache + tok * D_c + offs_c,
             tl.load(ckv_new + row * D_c + offs_c))
    if D_r > 0:
        offs_r = tl.arange(0, D_r)
        tl.store(kpe_cache + tok * D_r + offs_r,
                 tl.load(kpe_new + row * D_r + offs_r))


@triton.jit(do_not_specialize = ["append_len", "num_pages_per_seq"])
def _mla_plane_update_kernel(
    rows_new,            # (bsz, len, D)
    plane_cache,         # (pages, page_size, DST_D)
    block_table,
    cache_seqlens,
    num_pages_per_seq,
    append_len,
    page_size: tl.constexpr,
    D: tl.constexpr,
    DST_D: tl.constexpr = 0,   # plane row width when packing (0 = D); rows land at DST_OFF
    DST_OFF: tl.constexpr = 0,
):
    """Single-plane variant of _mla_kv_update_kernel, for the per-token indexer-key rows
    of DSA-on-MLA layers (GLM-5.2). The DST_D/DST_OFF variant packs a D-wide source into
    a slice of a wider plane row (GLM5.3 kpool: [k || gate_scores])."""
    row = tl.program_id(0)
    batch = row // append_len
    pos = row - batch * append_len

    abs_pos = tl.load(cache_seqlens + batch) + pos
    page = abs_pos // page_size
    page_off = abs_pos - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page)
    tok = phys * page_size + page_off

    offs = tl.arange(0, D)
    dst_d = DST_D if DST_D > 0 else D
    tl.store(plane_cache + tok * dst_d + DST_OFF + offs, tl.load(rows_new + row * D + offs))


@triton.jit(do_not_specialize = ["R"])
def _mla_idx_norm_kernel(
    k_raw,               # (R, D) fp16
    w,                   # (D,) fp16
    b,                   # (D,) fp16
    k_out,               # (R, D) fp16
    R,
    eps: tl.constexpr,
    D: tl.constexpr,
):
    """Biased LayerNorm for the DSA indexer keys (GLM-5.2 k_norm), fp32 math. One program
    per row; D is a power of two (128)."""
    row = tl.program_id(0)
    offs = tl.arange(0, D)
    x = tl.load(k_raw + row * D + offs).to(tl.float32)
    mean = tl.sum(x, axis = 0) / D
    xc = x - mean
    var = tl.sum(xc * xc, axis = 0) / D
    xn = xc * tl.rsqrt(var + eps)
    y = xn * tl.load(w + offs).to(tl.float32) + tl.load(b + offs).to(tl.float32)
    tl.store(k_out + row * D + offs, y.to(tl.float16))




@triton.jit(do_not_specialize = ["split_len", "num_pages_per_seq", "num_splits", "bsz", "pre_appended_len"])
def _mla_decode_split_kernel(
    q_lat,               # (H, bsz * q_len, D_c) absorbed queries, head-major
    q_pe,                # (H, bsz * q_len, D_r)
    ckv_cache,           # fp16 latent pages, or packed int32 when QC > 0
    kpe_cache,           # always fp16
    ckv_scales,          # fp16 group scales when QC > 0 (dummy otherwise)
    h32,                 # 32x32 Hadamard/sqrt(32) when QC > 0 (dummy otherwise)
    block_table,
    cache_seqlens,
    out,                 # (H, bsz * q_len, D_c) latent output, head-major
    partial_o,
    partial_ml,
    split_len,           # runtime: derived from the block-table bound, changes as it grows
    num_pages_per_seq,   # runtime: block-table width can grow without recompiling
    num_splits,          # runtime: the grid may be launched wider; extra splits idle
    QC: tl.constexpr,    # latent cache bits (2-8), 0 = fp16
    QC_TRANS: tl.constexpr,  # 0: expand both orientations; 1: expand V once, trans for K^T
    Q_PE_TM: tl.constexpr,   # q_pe layout: 0 = head-major (H, R, D_r), 1 = token-major
                             # (R, H, D_r) as staged by the BC graph (no permute stage)
    bsz,                 # runtime on JIT; constexpr on AOT (bc_mla)
    q_len: tl.constexpr,
    pre_appended_len,    # runtime on JIT; constexpr on AOT (bc_mla)
    n_q_heads: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_r: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    FINAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Flash-decoding phase 1: one program per (batch, head block, kv split). Query positions
    and sibling heads share the row axis so the latent tile is read once per program."""
    pid = tl.program_id(0)
    split = tl.program_id(1)

    h_blocks = tl.cdiv(n_q_heads, BLOCK_H)
    h_block = pid % h_blocks
    batch = pid // h_blocks

    rows = tl.arange(0, BLOCK_ROWS)
    total_k_len = tl.load(cache_seqlens + batch) + pre_appended_len
    n_start = split * split_len
    n_end = tl.minimum(n_start + split_len, total_k_len)

    # Idle split: skip Q load, H32 rotation, and partial_o write; combine skips -inf splits
    if not FINAL and n_start >= n_end:
        if split < num_splits:
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, tl.full((BLOCK_ROWS,), -float("inf"), tl.float32))
            tl.store(partial_ml + ml_base + rows * 2 + 1, tl.zeros((BLOCK_ROWS,), tl.float32))
        return

    row_q = rows % BLOCK_M
    row_h = h_block * BLOCK_H + (rows // BLOCK_M)
    valid_row = (row_q < q_len) & (row_h < n_q_heads)

    offs_c = tl.arange(0, D_c)
    offs_r = tl.arange(0, D_r if D_r > 0 else 1)

    # Head-major: the absorbed queries arrive straight from a batched GEMM over heads, and the
    # latent output feeds the next one, so neither D_c-wide tensor is ever permuted
    q_row = row_h * (bsz * q_len) + batch * q_len + row_q
    q_c = tl.load(q_lat + q_row[:, None] * D_c + offs_c[None, :],
                  mask = valid_row[:, None], other = 0.0)
    if Q_PE_TM:
        qpe_row = (batch * q_len + row_q) * n_q_heads + row_h
    else:
        qpe_row = q_row
    if D_r > 0:
        q_r = tl.load(q_pe + qpe_row[:, None] * D_r + offs_r[None, :],
                      mask = valid_row[:, None], other = 0.0)
    if QC > 0:
        # Packed values live in the rotated domain; rotating q here keeps the score dot exact
        # (H32 is orthogonal and block-diagonal per 32, so dot(Hq, Hk) == dot(q, k))
        q_c = _rot_h32(q_c, h32, BLOCK_ROWS, D_c)

    q_abs = total_k_len - q_len + row_q
    qk_scale_log2e = scale * 1.4426950408889634
    offs_n_base = tl.arange(0, BLOCK_N)
    block_table_b = block_table + batch * num_pages_per_seq
    gpt = D_c // 32

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_ROWS, D_c), tl.float32)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + offs_n_base
        in_range = offs_n < n_end
        if page_size % BLOCK_N == 0:
            phys = tl.load(block_table_b + n0 // page_size)
            base_row = phys.to(tl.int64) * page_size + (n0 % page_size)
            if QC > 0:
                ckv_b = ckv_cache + base_row * (gpt * QC)
                sc_b = ckv_scales + base_row * gpt
                if QC_TRANS:
                    v_tile = _qc_load_v(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    kt = tl.trans(v_tile)
                else:
                    kt = _qc_load_kt(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    v_tile = _qc_load_v(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
            else:
                v_tile = tl.load(ckv_cache + base_row * D_c + offs_n_base[:, None] * D_c + offs_c[None, :],
                                 mask = in_range[:, None], other = 0.0)
                kt = tl.trans(v_tile)
            scores = tl.dot(q_c, kt)
            if D_r > 0:
                k_pe = tl.load(kpe_cache + base_row * D_r + offs_n_base[:, None] * D_r + offs_r[None, :],
                               mask = in_range[:, None], other = 0.0)
                scores = tl.dot(q_r, tl.trans(k_pe), acc = scores)
        else:
            page = offs_n // page_size
            page_off = offs_n - page * page_size
            phys = tl.load(block_table_b + page, mask = in_range, other = 0)
            tok = phys * page_size + page_off
            if QC > 0:
                if QC_TRANS:
                    v_tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    kt = tl.trans(v_tile)
                else:
                    kt = _qc_load_kt(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    v_tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
            else:
                v_tile = tl.load(ckv_cache + tok[:, None] * D_c + offs_c[None, :],
                                 mask = in_range[:, None], other = 0.0)
                kt = tl.trans(v_tile)
            scores = tl.dot(q_c, kt)
            if D_r > 0:
                k_pe = tl.load(kpe_cache + tok[:, None] * D_r + offs_r[None, :],
                               mask = in_range[:, None], other = 0.0)
                scores = tl.dot(q_r, tl.trans(k_pe), acc = scores)
        scores = scores * qk_scale_log2e

        valid = valid_row[:, None] & in_range[None, :]
        if CAUSAL and q_len > 1:
            valid = valid & (offs_n[None, :] <= q_abs[:, None])
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)
        acc *= alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m = m_new

    if FINAL:
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        if QC > 0:
            # The accumulator is in the rotated domain (rotated V); one inverse rotation at
            # the end recovers the latent (H32 is symmetric, so the same helper serves)
            out_tile = _rot_h32(out_tile, h32, BLOCK_ROWS, D_c)
        tl.store(out + q_row[:, None] * D_c + offs_c[None, :], out_tile,
                 mask = valid_row[:, None])
    else:
        if split < num_splits:
            po_base = (pid * num_splits + split) * BLOCK_ROWS * D_c
            tl.store(partial_o + po_base + rows[:, None] * D_c + offs_c[None, :], acc)
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, m)
            tl.store(partial_ml + ml_base + rows * 2 + 1, l)


@triton.jit(do_not_specialize = ["num_splits", "bsz"])
def _mla_decode_combine_kernel(
    partial_o,
    partial_ml,
    out,
    h32,
    num_splits,
    QC: tl.constexpr,
    bsz,
    q_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    D_c: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr = 64,
):
    """Flash-decoding phase 2: reduce the per-split partial accumulators, tiled along D_c
    so combine fans out across SMs with low register pressure (BLOCK_D is a multiple of 32
    so the H32 inverse rotation stays strictly local to each tile)."""
    pid = tl.program_id(0)
    pid_d = tl.program_id(1)
    h_blocks = tl.cdiv(n_q_heads, BLOCK_H)
    h_block = pid % h_blocks
    batch = pid // h_blocks

    rows = tl.arange(0, BLOCK_ROWS)
    row_q = rows % BLOCK_M
    row_h = h_block * BLOCK_H + (rows // BLOCK_M)
    valid_row = (row_q < q_len) & (row_h < n_q_heads)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    S_BLK: tl.constexpr = 16
    offs_s = tl.arange(0, S_BLK)
    m_max = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    for s0 in range(0, num_splits, S_BLK):
        sidx = s0 + offs_s
        s_mask = sidx < num_splits
        ml_idx = ((pid * num_splits + sidx)[:, None] * BLOCK_ROWS + rows[None, :]) * 2
        m_s = tl.load(partial_ml + ml_idx, mask = s_mask[:, None], other = -float("inf"))
        m_max = tl.maximum(m_max, tl.max(m_s, axis = 0))

    m_safe = tl.where(m_max == -float("inf"), 0.0, m_max)
    l_sum = tl.zeros((BLOCK_ROWS,), tl.float32)
    acc = tl.zeros((BLOCK_ROWS, BLOCK_D), tl.float32)
    for s0 in range(0, num_splits, S_BLK):
        sidx = s0 + offs_s
        s_mask = sidx < num_splits
        ml_idx = ((pid * num_splits + sidx)[:, None] * BLOCK_ROWS + rows[None, :]) * 2
        m_s = tl.load(partial_ml + ml_idx, mask = s_mask[:, None], other = -float("inf"))
        l_s = tl.load(partial_ml + ml_idx + 1, mask = s_mask[:, None], other = 0.0)
        active = s_mask[:, None] & (m_s != -float("inf"))
        w = tl.where(active, tl.exp2(m_s - m_safe[None, :]), 0.0)
        po_idx = (pid * num_splits + sidx)[:, None, None] * (BLOCK_ROWS * D_c) \
            + rows[None, :, None] * D_c + offs_d[None, None, :]
        o_s = tl.load(partial_o + po_idx, mask = active[:, :, None], other = 0.0)
        acc += tl.sum(o_s * w[:, :, None], axis = 0)
        l_sum += tl.sum(l_s * w, axis = 0)

    out_tile = acc / tl.where(l_sum[:, None] == 0.0, 1.0, l_sum[:, None])
    if QC > 0:
        # Split partials stay in the rotated domain; the single inverse rotation happens here
        out_tile = _rot_h32(out_tile, h32, BLOCK_ROWS, BLOCK_D)
    q_row = row_h * (bsz * q_len) + batch * q_len + row_q
    tl.store(out + q_row[:, None] * D_c + offs_d[None, :], out_tile, mask = valid_row[:, None])


@triton.jit(do_not_specialize = ["num_pages_per_seq", "q_len", "n_rows", "pre_appended_len"])
def _mla_prefill_kernel(
    q_lat,
    q_pe,
    ckv_cache,
    kpe_cache,
    ckv_scales,
    h32,
    block_table,
    cache_seqlens,
    out,
    num_pages_per_seq,
    q_len,
    n_rows,
    QC: tl.constexpr,
    QC_TRANS: tl.constexpr,
    pre_appended_len,
    n_q_heads: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_r: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Long-query MLA attention, still absorbed. One program per (q block, batch, head); the
    accumulator is D_c wide rather than a normal head dim, so BLOCK_M has to stay small."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0) if CAUSAL else tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // n_q_heads
    head = bh - batch * n_q_heads

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_row = offs_m < q_len

    offs_c = tl.arange(0, D_c)
    offs_r = tl.arange(0, D_r if D_r > 0 else 1)

    q_row = head * n_rows + batch * q_len + offs_m
    q_c = tl.load(q_lat + q_row[:, None] * D_c + offs_c[None, :],
                  mask = valid_row[:, None], other = 0.0)
    if D_r > 0:
        q_r = tl.load(q_pe + q_row[:, None] * D_r + offs_r[None, :],
                      mask = valid_row[:, None], other = 0.0)
    if QC > 0:
        q_c = _rot_h32(q_c, h32, BLOCK_M, D_c)

    past = tl.load(cache_seqlens + batch) + pre_appended_len - q_len
    total_k_len = past + q_len
    q_abs = past + offs_m
    qk_scale_log2e = scale * 1.4426950408889634
    offs_n_base = tl.arange(0, BLOCK_N)
    block_table_b = block_table + batch * num_pages_per_seq
    gpt = D_c // 32

    n_end = total_k_len
    if CAUSAL:
        # No kv tile past the last query row of this block can contribute
        n_end = tl.minimum(n_end, past + (pid_m + 1) * BLOCK_M)

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, D_c), tl.float32)

    for n0 in range(0, n_end, BLOCK_N):
        offs_n = n0 + offs_n_base
        in_range = offs_n < n_end
        if page_size % BLOCK_N == 0:
            phys = tl.load(block_table_b + n0 // page_size)
            base_row = phys.to(tl.int64) * page_size + (n0 % page_size)
            if QC > 0:
                ckv_b = ckv_cache + base_row * (gpt * QC)
                sc_b = ckv_scales + base_row * gpt
                if QC_TRANS:
                    v_tile = _qc_load_v(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    kt = tl.trans(v_tile)
                else:
                    kt = _qc_load_kt(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    v_tile = _qc_load_v(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
            else:
                v_tile = tl.load(ckv_cache + base_row * D_c + offs_n_base[:, None] * D_c + offs_c[None, :],
                                 mask = in_range[:, None], other = 0.0)
                kt = tl.trans(v_tile)
            scores = tl.dot(q_c, kt)
            if D_r > 0:
                k_pe = tl.load(kpe_cache + base_row * D_r + offs_n_base[:, None] * D_r + offs_r[None, :],
                               mask = in_range[:, None], other = 0.0)
                scores = tl.dot(q_r, tl.trans(k_pe), acc = scores)
        else:
            page = offs_n // page_size
            page_off = offs_n - page * page_size
            phys = tl.load(block_table_b + page, mask = in_range, other = 0)
            tok = phys * page_size + page_off
            if QC > 0:
                if QC_TRANS:
                    v_tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    kt = tl.trans(v_tile)
                else:
                    kt = _qc_load_kt(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    v_tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
            else:
                v_tile = tl.load(ckv_cache + tok[:, None] * D_c + offs_c[None, :],
                                 mask = in_range[:, None], other = 0.0)
                kt = tl.trans(v_tile)
            scores = tl.dot(q_c, kt)
            if D_r > 0:
                k_pe = tl.load(kpe_cache + tok[:, None] * D_r + offs_r[None, :],
                               mask = in_range[:, None], other = 0.0)
                scores = tl.dot(q_r, tl.trans(k_pe), acc = scores)
        scores = scores * qk_scale_log2e

        valid = valid_row[:, None] & in_range[None, :]
        if CAUSAL:
            valid = valid & (offs_n[None, :] <= q_abs[:, None])
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)
        acc *= alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m = m_new

    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    if QC > 0:
        out_tile = _rot_h32(out_tile, h32, BLOCK_M, D_c)
    tl.store(out + q_row[:, None] * D_c + offs_c[None, :], out_tile, mask = valid_row[:, None])


@triton.jit(do_not_specialize = ["tile_start", "tile_len", "num_pages_per_seq", "batch"])
def _mla_gather_tile_kernel(
    ckv_cache,           # fp16 latent pages, or packed int32 when QC > 0
    kpe_cache,           # fp16 rope pages
    ckv_scales,
    h32,
    block_table,
    out_ckv,             # (tile_len, D_c) fp16, plain latent domain
    out_kpe,             # (tile_len, D_r) fp16
    tile_start,          # runtime: absolute kv index of the tile's first row
    tile_len,            # runtime
    num_pages_per_seq,   # runtime
    batch,               # runtime
    QC: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_r: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Gather one contiguous tile of past latent + rope rows out of the paged cache, with
    online dequantization (and the inverse H32 rotation -- the packed values live in the
    rotated domain) when the cache is quantized. Feeds the up-projection GEMMs of the
    MHA-form prefill path."""
    pid = tl.program_id(0)
    r_base = tl.arange(0, BLOCK_R)
    r = pid * BLOCK_R + r_base
    in_range = r < tile_len
    pos0 = tile_start + pid * BLOCK_R
    offs_c = tl.arange(0, D_c)
    block_table_b = block_table + batch * num_pages_per_seq

    if page_size % BLOCK_R == 0 and (pos0 % BLOCK_R == 0):
        phys_s = tl.load(block_table_b + pos0 // page_size)
        base_row = phys_s.to(tl.int64) * page_size + (pos0 % page_size)
        if QC > 0:
            gpt = D_c // 32
            tile = _qc_load_v(ckv_cache + base_row * (gpt * QC), ckv_scales + base_row * gpt,
                              r_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
            tile = _rot_h32(tile, h32, BLOCK_R, D_c)
        else:
            tile = tl.load(ckv_cache + base_row * D_c + r_base[:, None] * D_c + offs_c[None, :],
                           mask = in_range[:, None], other = 0.0)
        tl.store(out_ckv + r[:, None] * D_c + offs_c[None, :], tile, mask = in_range[:, None])
        if D_r > 0:
            offs_r2 = tl.arange(0, D_r)
            kpe = tl.load(kpe_cache + base_row * D_r + r_base[:, None] * D_r + offs_r2[None, :],
                          mask = in_range[:, None], other = 0.0)
            tl.store(out_kpe + r[:, None] * D_r + offs_r2[None, :], kpe, mask = in_range[:, None])
    else:
        pos = tile_start + r
        page = pos // page_size
        off = pos - page * page_size
        phys_v = tl.load(block_table_b + page, mask = in_range, other = 0)
        tok = phys_v * page_size + off
        if QC > 0:
            tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
            # h32 is symmetric orthonormal, so the same multiply that rotates also unrotates
            tile = _rot_h32(tile, h32, BLOCK_R, D_c)
        else:
            tile = tl.load(ckv_cache + tok[:, None] * D_c + offs_c[None, :],
                           mask = in_range[:, None], other = 0.0)
        tl.store(out_ckv + r[:, None] * D_c + offs_c[None, :], tile, mask = in_range[:, None])
        if D_r > 0:
            offs_r2 = tl.arange(0, D_r)
            kpe = tl.load(kpe_cache + tok[:, None] * D_r + offs_r2[None, :],
                          mask = in_range[:, None], other = 0.0)
            tl.store(out_kpe + r[:, None] * D_r + offs_r2[None, :], kpe, mask = in_range[:, None])


@triton.jit(do_not_specialize = ["R"])
def _mla_absorb_kernel(
    q,                  # (R, H, QK_DIM) fp16 token-major; nope part read per head
    w_uk_flat,          # (D_c, H * D_nope) fp16
    out,                # (H, R, D_c) fp16 head-major (the decode kernels' q layout)
    R,                  # runtime
    n_q_heads: tl.constexpr,
    QK_DIM: tl.constexpr,
    Q_STRIDE: tl.constexpr,   # row stride of q; > H * QK_DIM when the projection is padded
    D_nope: tl.constexpr,
    NOPE_PAD: tl.constexpr,   # kept for AOT signature compatibility; K-loop uses BLOCK_K
    D_c: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr = 64,
):
    """Per-head absorb q_lat_h = q_nope_h @ W_UK_h, reading W_UK straight out of the flat
    (D_c, H*D_nope) layout the MHA prefill uses -- one stored form serves both paths, and no
    cuBLAS batched GEMM (with its contiguity demands and the SM120 nvjet TMA fault) is
    involved anywhere in the MLA module."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    head = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_m = offs_m < R
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for k0 in range(0, D_nope, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        if D_nope % BLOCK_K != 0:
            valid_k = offs_k < D_nope
            q_t = tl.load(q + offs_m[:, None] * Q_STRIDE + head * QK_DIM + offs_k[None, :],
                          mask = valid_m[:, None] & valid_k[None, :], other = 0.0)
            w_t = tl.load(w_uk_flat + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + offs_k[None, :],
                          mask = valid_k[None, :], other = 0.0)
        else:
            q_t = tl.load(q + offs_m[:, None] * Q_STRIDE + head * QK_DIM + offs_k[None, :],
                          mask = valid_m[:, None], other = 0.0)
            w_t = tl.load(w_uk_flat + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + offs_k[None, :])
        acc = tl.dot(q_t, tl.trans(w_t), acc = acc)
    tl.store(out + (head * R + offs_m[:, None]) * D_c + offs_n[None, :],
             acc.to(tl.float16), mask = valid_m[:, None])


@triton.jit(do_not_specialize = ["R"])
def _mla_absorb_kc_kernel(
    q,                  # (R, H, QK_DIM) fp16 token-major
    w_uk_flat,          # (D_c, H * D_nope) fp16
    out,                # (H, R, D_c) fp16 head-major
    R,                  # runtime
    n_q_heads: tl.constexpr,
    QK_DIM: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    D_nope: tl.constexpr,
    D_nope_pad: tl.constexpr,   # next pow2 of D_nope
    D_c: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DC: tl.constexpr,           # QK reduction chunk, divides D_nope_pad
    TRANS: tl.constexpr,        # 1: weight tile (BLOCK_N, DC), k-contiguous, transposed
                                #     in-register (the natural mfma B layout)
                                # 0: weight tile (DC, BLOCK_N), n-contiguous
):
    """Same product as _mla_absorb_kernel with the QK reduction chunked over DC.

    The one-shot dot holds a whole (BLOCK_M, D_nope_pad) q tile and a (BLOCK_N, D_nope_pad)
    weight tile live at once; at the prefill row counts that is 64x256 + 128x256 fp16 on 128
    threads (192 VGPR) on top of a 64x128 fp32 accumulator, which is how the legacy tile ended
    up 8-12x under its byte floor. Chunking K keeps the weight tile at DC x BLOCK_N and lets q
    be re-read from L1/L2 per chunk instead. The accumulator is fp32 either way, so the result
    differs from the one-shot dot only by the k-summation order (0-1 fp16 ulp)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    head = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_m = offs_m < R
    offs_d = tl.arange(0, DC)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    qb = q + offs_m[:, None] * Q_STRIDE + head * QK_DIM
    wb = w_uk_flat + head * D_nope

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for d0 in tl.range(0, D_nope_pad, DC, num_stages = 1):
        dk = d0 + offs_d
        dok = dk < D_nope
        q_t = tl.load(qb + dk[None, :], mask = valid_m[:, None] & dok[None, :], other = 0.0)
        if TRANS:
            w_t = tl.trans(tl.load(wb + offs_n[:, None] * (n_q_heads * D_nope) + dk[None, :],
                                   mask = dok[None, :], other = 0.0))
        else:
            w_t = tl.load(wb + dk[:, None] * (n_q_heads * D_nope) + offs_n[None, :],
                          mask = dok[:, None], other = 0.0)
        acc = tl.dot(q_t, w_t, acc = acc)
    tl.store(out + (head * R + offs_m[:, None]) * D_c + offs_n[None, :],
             acc.to(tl.float16), mask = valid_m[:, None])


@triton.jit(do_not_specialize = ["R"])
def _mla_unfold_kernel(
    o_lat,              # (H, R, D_c) fp16 head-major latent attention output
    w_uv_flat,          # (D_c, H * D_v) fp16
    out,                # (R, H, D_v) fp16 token-major (direct o_proj input)
    R,                  # runtime
    n_q_heads: tl.constexpr,
    D_c: tl.constexpr,
    D_v: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr = 0,     # D_v tile (grid axis 2); 0 = D_v, one tile per head
    OUT_PITCH: tl.constexpr = 0,   # nc2 S1-rest: row pitch of out in elements (0 = dense H * D_v)
):
    """Per-head unfold o_h = o_lat_h @ W_UV_h from the flat layout, emitting token-major
    output so o_proj consumes it without a permute. The V columns are split over grid axis 2
    so a 256-wide v head keeps a full k tile inside 64 KB of LDS (gfx1151)."""
    pid_m = tl.program_id(0)
    head = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_m = offs_m < R
    BN = D_v if BLOCK_N == 0 else BLOCK_N
    offs_v = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BLOCK_M, BN), tl.float32)
    for k0 in range(0, D_c, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        o_t = tl.load(o_lat + (head * R + offs_m[:, None]) * D_c + offs_k[None, :],
                      mask = valid_m[:, None], other = 0.0)
        w_t = tl.load(w_uv_flat + offs_k[:, None] * (n_q_heads * D_v) + head * D_v + offs_v[None, :])
        acc = tl.dot(o_t, w_t, acc = acc)
    if OUT_PITCH:
        tl.store(out + offs_m[:, None] * OUT_PITCH + head * D_v + offs_v[None, :],
                 acc.to(tl.float16), mask = valid_m[:, None])
    else:
        tl.store(out + (offs_m[:, None] * n_q_heads + head) * D_v + offs_v[None, :],
                 acc.to(tl.float16), mask = valid_m[:, None])


@triton.jit
def _mla_stage_kernel(
    q_full,             # (R, >= H * QK_DIM) fp16 q projection output
    ckv_kpe,            # (R, >= D_c + D_r) fp16 kv_a projection output
    kv_norm_w,          # (D_c,) kv_a_layernorm weight
    q_pe,               # out: (R, H, D_r) fp16 token-major rope queries
    ckv,                # out: (R, D_c) fp16 normalized latent (append input)
    kpe,                # out: (R, D_r) fp16 rope key (append input, pre-rope)
    eps: tl.constexpr,
    n_q_heads: tl.constexpr,
    QK_DIM: tl.constexpr,
    Q_STRIDE: tl.constexpr,    # q_full row stride (the projection's padded width)
    CKV_STRIDE: tl.constexpr,  # ckv_kpe row stride (576 pads to 640 in EXL3)
    D_nope: tl.constexpr,
    D_c: tl.constexpr,     # must be a power of 2 (tl.arange)
    D_r: tl.constexpr,
    BLOCK_H: tl.constexpr = 8,
):
    """Staging between the projections and the rope/attention kernels for the graph-captured
    decode path: applies kv_a_layernorm to the latent, splits off the rope key and gathers
    the rope columns of every query head into a dense token-major tensor.
    Grid: (R, 1 + cdiv(H, BLOCK_H) if D_r > 0 else 1); pid_y == 0 handles ckv/kpe, the
    remaining CTAs gather BLOCK_H query heads in parallel."""
    row = tl.program_id(0)
    pid_y = tl.program_id(1)

    if pid_y == 0:
        offs_c = tl.arange(0, D_c)
        x = tl.load(ckv_kpe + row * CKV_STRIDE + offs_c).to(tl.float32)
        rmf = tl.rsqrt(tl.sum(x * x) / D_c + eps)
        w = tl.load(kv_norm_w + offs_c).to(tl.float32)
        tl.store(ckv + row * D_c + offs_c, (x * w * rmf).to(tl.float16))
        if D_r > 0:
            offs_r = tl.arange(0, D_r)
            tl.store(kpe + row * D_r + offs_r,
                     tl.load(ckv_kpe + row * CKV_STRIDE + D_c + offs_r))
    elif D_r > 0:
        offs_h = (pid_y - 1) * BLOCK_H + tl.arange(0, BLOCK_H)
        valid_h = offs_h < n_q_heads
        offs_r = tl.arange(0, D_r)
        v = tl.load(q_full + row * Q_STRIDE + offs_h[:, None] * QK_DIM + D_nope + offs_r[None, :],
                    mask = valid_h[:, None], other = 0.0)
        tl.store(q_pe + (row * n_q_heads + offs_h[:, None]) * D_r + offs_r[None, :],
                 v, mask = valid_h[:, None])


@triton.jit(do_not_specialize = [
    "q_row0", "s_len", "tile_start", "tile_len", "past0",
    "tile_init", "tile_final", "tile_masked",
])
def _mla_prefill_mha_kernel(
    q,                  # (R, H, QK_DIM) fp16, token-major: [nope | pe] per head
    k_nope,             # (TS, H * D_nope) fp16, up-projected tile
    v,                  # (TS, H * D_v) fp16, up-projected tile
    k_pe,               # (TS, D_r) fp16, shared by all heads
    state_m,            # (H, S) fp32 running max, carried across tile launches
    state_l,            # (H, S) fp32 running denominator
    state_acc,          # (H, S, D_v) fp32 running numerator
    out,                # (R, H, D_v) fp16, token-major
    q_row0,             # runtime: first q row of this batch item within R
    s_len,              # runtime: q rows for this batch item
    tile_start,         # runtime: absolute kv index of the tile's first row
    tile_len,           # runtime
    past0,              # runtime: total_kv - s_len (absolute position of q row 0)
    tile_init,          # runtime: first tile -- initialize the running state
    tile_final,         # runtime: last tile -- normalize and emit fp16 output
    tile_masked,        # runtime: tile crosses the causal boundary
    n_q_heads: tl.constexpr,
    QK_DIM: tl.constexpr,
    D_nope: tl.constexpr,
    D_nope_hi: tl.constexpr,    # largest power-of-2 <= D_nope (128 for both 128 and 192)
    D_nope_lo_pad: tl.constexpr,  # next power-of-2 of (D_nope - D_nope_hi), 0 when D_nope is pow2
    D_r: tl.constexpr,
    D_v: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """MHA-form prefill over one up-projected past tile. The compressed cache stays the
    source of truth; each tile of it is expanded to per-head K/V once per chunk, and this
    kernel attends over the expansion -- ~2.8x fewer FLOPs per (query, past token) than
    absorbed-form attention, because the contraction widths are the true head dims rather
    than the latent width. The softmax state lives in global memory between tile launches
    (same-stream ordering makes the read-modify-write safe), so no combine pass is needed.

    The tile-position flags are RUNTIME values, deliberately: one compiled kernel serves
    every tile at every chunk depth, so warming any single-tile prefill warms the whole
    prefill path (perf.py's warmup, and the generator's first long prompt, rely on kernel
    specialization being independent of past_len)."""
    pid_m = tl.program_id(0)
    head = tl.program_id(1)

    if tile_masked != 0:
        n_hi = tl.maximum(
            tl.minimum(tile_len, past0 + tl.minimum((pid_m + 1) * BLOCK_M, s_len) - tile_start),
            0,
        )
    else:
        n_hi = tile_len

    # Queries strictly before this tile have no causal keys here; if this is an intermediate
    # tile their running softmax state is unchanged.
    if n_hi == 0 and tile_init == 0 and tile_final == 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_m = offs_m < s_len
    q_abs = past0 + offs_m

    offs_hi = tl.arange(0, D_nope_hi)
    D_nope_lo: tl.constexpr = D_nope - D_nope_hi
    offs_lo = tl.arange(0, D_nope_lo_pad if D_nope_lo_pad > 0 else 1)
    lo_ok = offs_lo < D_nope_lo
    offs_r = tl.arange(0, D_r if D_r > 0 else 1)
    offs_v = tl.arange(0, D_v)
    qk_scale_log2e = scale * 1.4426950408889634

    sb = head * s_len + offs_m
    if tile_init != 0:
        m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l = tl.full((BLOCK_M,), 0.0, tl.float32)
        acc = tl.zeros((BLOCK_M, D_v), tl.float32)
    else:
        m = tl.load(state_m + sb, mask = valid_m, other = -float("inf"))
        l = tl.load(state_l + sb, mask = valid_m, other = 0.0)
        acc = tl.load(state_acc + sb[:, None] * D_v + offs_v[None, :],
                      mask = valid_m[:, None], other = 0.0)

    if n_hi > 0:
        qb = q + ((q_row0 + offs_m[:, None]) * n_q_heads + head) * QK_DIM
        q_n0 = tl.load(qb + offs_hi[None, :], mask = valid_m[:, None], other = 0.0)
        if D_nope_lo_pad > 0:
            if D_nope_lo_pad > D_nope_lo:
                q_n1 = tl.load(qb + D_nope_hi + offs_lo[None, :],
                               mask = valid_m[:, None] & lo_ok[None, :], other = 0.0)
            else:
                q_n1 = tl.load(qb + D_nope_hi + offs_lo[None, :], mask = valid_m[:, None], other = 0.0)
        if D_r > 0:
            q_p = tl.load(qb + D_nope + offs_r[None, :], mask = valid_m[:, None], other = 0.0)

        for n0 in range(0, n_hi, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            in_r = offs_n < n_hi

            k_n0 = tl.load(k_nope + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + offs_hi[None, :],
                           mask = in_r[:, None], other = 0.0)
            scores = tl.dot(q_n0, tl.trans(k_n0))
            if D_nope_lo_pad > 0:
                if D_nope_lo_pad > D_nope_lo:
                    k_n1 = tl.load(k_nope + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + D_nope_hi + offs_lo[None, :],
                                   mask = in_r[:, None] & lo_ok[None, :], other = 0.0)
                else:
                    k_n1 = tl.load(k_nope + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + D_nope_hi + offs_lo[None, :],
                                   mask = in_r[:, None], other = 0.0)
                scores = tl.dot(q_n1, tl.trans(k_n1), acc = scores)
            if D_r > 0:
                k_p = tl.load(k_pe + offs_n[:, None] * D_r + offs_r[None, :],
                              mask = in_r[:, None], other = 0.0)
                scores = tl.dot(q_p, tl.trans(k_p), acc = scores)
            scores = scores * qk_scale_log2e

            valid = valid_m[:, None] & in_r[None, :]
            if tile_masked != 0:
                valid = valid & ((tile_start + offs_n)[None, :] <= q_abs[:, None])
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis = 1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis = 1)

            v_t = tl.load(v + offs_n[:, None] * (n_q_heads * D_v) + head * D_v + offs_v[None, :],
                          mask = in_r[:, None], other = 0.0)
            acc *= alpha[:, None]
            acc = tl.dot(p.to(v_t.dtype), v_t, acc)
            m = m_new

    if tile_final != 0:
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        ob = out + ((q_row0 + offs_m[:, None]) * n_q_heads + head) * D_v
        tl.store(ob + offs_v[None, :], out_tile, mask = valid_m[:, None])
    else:
        tl.store(state_m + sb, m, mask = valid_m)
        tl.store(state_l + sb, l, mask = valid_m)
        tl.store(state_acc + sb[:, None] * D_v + offs_v[None, :], acc, mask = valid_m[:, None])


@triton.jit(do_not_specialize = [
    "q_row0", "s_len", "tile_start", "tile_len", "past0",
    "tile_init", "tile_final", "zero",
])
def _mla_prefill_mha2_kernel(
    q, k_nope, v, k_pe, state_m, state_l, state_acc, out,
    q_row0, s_len, tile_start, tile_len, past0, tile_init, tile_final,
    zero,               # runtime 0: keeps the per-chunk q loads inside the key loop
    n_q_heads: tl.constexpr,
    QK_DIM: tl.constexpr,
    D_nope: tl.constexpr,
    D_nope_pad: tl.constexpr,
    D_r: tl.constexpr,
    D_v: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DC: tl.constexpr,          # QK reduction chunk (divides D_nope_pad)
    DV: tl.constexpr,          # output columns per program (divides D_v)
    NS: tl.constexpr = 1,      # key-loop software pipelining depth
    KROW: tl.constexpr = 0,    # 1 = load K tiles key-major (BN, DC) and transpose in-register
):
    """Same math and state protocol as _mla_prefill_mha_kernel, rebuilt for gfx1151:
    - the QK dot runs over DC-wide chunks with q re-read from L1/L2 per key tile; the old
      kernel hoists the whole (BLOCK_M, 256) q as a WMMA A operand next to a (BLOCK_M, 256)
      fp32 accumulator and spills;
    - each program owns DV output columns, so the accumulator is (BLOCK_M, DV);
      QK is recomputed per column block;
    - the key loop stops at the causal edge of the q block (the old kernel walked the whole
      tile and masked, ~2x work on the diagonal tile) and only the diagonal key blocks pay
      for the causal mask;
    - q blocks are issued heaviest-first for a better tail."""
    # 1D grid, column block fastest: the D_v // DV programs of one (q block, head) share the
    # same q and K tiles and run side by side, so the QK recompute mostly hits L2
    num_m = tl.cdiv(s_len, BLOCK_M)
    NDV: tl.constexpr = D_v // DV
    pid = tl.program_id(0)
    v0 = (pid % NDV) * DV
    rest = pid // NDV
    pid_m = num_m - 1 - rest % num_m
    head = rest // num_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_m = offs_m < s_len
    q_abs = past0 + offs_m
    offs_d = tl.arange(0, DC)
    offs_r = tl.arange(0, D_r if D_r > 0 else 1)
    offs_v = v0 + tl.arange(0, DV)

    qb = q + ((q_row0 + offs_m[:, None]) * n_q_heads + head) * QK_DIM
    sb = head * s_len + offs_m
    if tile_init != 0:
        m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l = tl.full((BLOCK_M,), 0.0, tl.float32)
        acc = tl.zeros((BLOCK_M, DV), tl.float32)
    else:
        m = tl.load(state_m + sb, mask = valid_m, other = -float("inf"))
        l = tl.load(state_l + sb, mask = valid_m, other = 0.0)
        acc = tl.load(state_acc + sb[:, None] * D_v + offs_v[None, :],
                      mask = valid_m[:, None], other = 0.0)

    # Keys [0, n_full) are visible to every row of the block; [n_full, n_end) need the mask
    q_first = past0 + pid_m * BLOCK_M
    q_last = past0 + tl.minimum(pid_m * BLOCK_M + BLOCK_M, s_len) - 1
    n_end = tl.minimum(tile_len, q_last - tile_start + 1)
    n_full = tl.minimum(tl.maximum(q_first - tile_start + 1, 0), n_end)
    n_full = (n_full // BLOCK_N) * BLOCK_N

    kh = k_nope + head * D_nope
    vh = v + head * D_v
    for n0 in tl.range(0, n_end, BLOCK_N, num_stages = NS):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        in_r = offs_n < n_end
        scores = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for d0 in tl.static_range(0, D_nope_pad, DC):
            dk = d0 + offs_d
            dok = dk < D_nope
            qd = tl.load(qb + (dk + n0 * zero)[None, :], mask = valid_m[:, None] & dok[None, :], other = 0.0)
            if KROW:
                kd = tl.trans(tl.load(kh + offs_n[:, None] * (n_q_heads * D_nope) + dk[None, :],
                                      mask = in_r[:, None] & dok[None, :], other = 0.0))
            else:
                kd = tl.load(kh + offs_n[None, :] * (n_q_heads * D_nope) + dk[:, None],
                             mask = in_r[None, :] & dok[:, None], other = 0.0)
            scores = tl.dot(qd, kd, acc = scores)
        if D_r > 0:
            qp = tl.load(qb + (D_nope + n0 * zero) + offs_r[None, :], mask = valid_m[:, None], other = 0.0)
            kp = tl.load(k_pe + offs_n[None, :] * D_r + offs_r[:, None], mask = in_r[None, :], other = 0.0)
            scores = tl.dot(qp, kp, acc = scores)
        scores = scores * scale
        if n0 >= n_full:
            valid = valid_m[:, None] & in_r[None, :] & ((tile_start + offs_n)[None, :] <= q_abs[:, None])
            scores = tl.where(valid, scores, -float("inf"))
        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)
        vt = tl.load(vh + offs_n[:, None] * (n_q_heads * D_v) + offs_v[None, :],
                     mask = in_r[:, None], other = 0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
        m = m_new

    if tile_final != 0:
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        ob = out + ((q_row0 + offs_m[:, None]) * n_q_heads + head) * D_v
        tl.store(ob + offs_v[None, :], out_tile, mask = valid_m[:, None])
    else:
        tl.store(state_m + sb, m, mask = valid_m)
        tl.store(state_l + sb, l, mask = valid_m)
        tl.store(state_acc + sb[:, None] * D_v + offs_v[None, :], acc, mask = valid_m[:, None])


def _mha2_cfg(D_nope_pad: int, D_v: int):
    """EXL3_MLA_MHA (read per call): 1 = _mla_prefill_mha2_kernel (4.2x faster, same fp32 error,
    NOT bit-exact: greedy smoke 0 flips at token 79; default since mla-prefill step 3: PPL -0.01 %,
    KL ~3.5e-3 vs old, smoke ref logs-r35/both.json), 0 = the old one-shot kernel (bit-exact with
    logs-r28), "BM:BN:NW:DC:DV:NS[:KROW]" = sweep a mha2 tile config. None = old."""
    f = os.environ.get("EXL3_MLA_MHA", "1")
    if f == "0":
        return None
    if ":" in f:
        bm, bn, nw, dc, dv, ns, *kr = (int(x) for x in f.split(":"))
        kr = kr[0] if kr else 0
    else:
        # mlapf1 swept 50 mha2 tiles at the prefill call shape (S 2048, one tile) and the shipped
        # one came first (19.55 vs 20.19 for the runner-up), so there is nothing to freeze here;
        # the flag deliberately leaves mha2 on the shipped tile
        bm, bn, nw, dc, dv, ns, kr = 64, 32, 8, 64, 256, 1, 0
    dc = min(dc, D_nope_pad)
    dv = min(dv, D_v)
    if D_v % dv or D_nope_pad % dc:
        return None
    return bm, bn, nw, dc, dv, ns, kr


_sm_count = {}

# Largest MHA-prefill q tile that fits in shared memory, probed per (device, dims); see
# mla_attn_triton_prefill_mha
_mha_block_m = {}
_unfold_block_k = {}


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if hasattr(device, "index") else device
    if idx not in _sm_count:
        _sm_count[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _sm_count[idx]


def mla_kv_append(
    ckv_new: torch.Tensor,      # (bsz, length, D_c)
    kpe_new: torch.Tensor,      # (bsz, length, D_r)
    ckv_cache: torch.Tensor,    # (pages, page_size, 1, D_c)
    kpe_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
):
    bsz, length, D_c = ckv_new.shape
    D_r = kpe_new.shape[-1]
    page_size = ckv_cache.shape[1]
    if length == 0:
        return
    with torch.cuda.device(ckv_new.device):
        _mla_kv_update_kernel[(bsz * length,)](
            ckv_new, kpe_new, ckv_cache, kpe_cache, block_table, cache_seqlens,
            block_table.shape[1], length, page_size, D_c, D_r,
            num_warps = 4, num_stages = 2,
        )
    _dbg_sync("mla_kv_append", ckv_new.device)


def mla_plane_append(
    rows_new: torch.Tensor,     # (bsz, length, D)
    plane_cache: torch.Tensor,  # (pages, page_size, D) or any layout flattening to that
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
):
    """Append per-token rows to a paged fp16 side plane (DSA indexer keys)."""
    bsz, length, D = rows_new.shape
    page_size = plane_cache.shape[1]
    if length == 0:
        return
    with torch.cuda.device(rows_new.device):
        _mla_plane_update_kernel[(bsz * length,)](
            rows_new.contiguous(), plane_cache, block_table, cache_seqlens,
            block_table.shape[1], length, page_size, D,
            num_warps = 2, num_stages = 2,
        )
    _dbg_sync("mla_plane_append", rows_new.device)


def mla_kv_quant_append(
    ckv_new: torch.Tensor,      # (bsz, length, D_c) fp16
    kpe_new: torch.Tensor,      # (bsz, length, D_r) fp16
    qk: torch.Tensor,           # (pages, page_size, D_c // 32 * bits) int32
    sk: torch.Tensor,           # (pages, page_size, D_c // 32) fp16
    kpe_cache: torch.Tensor,    # (pages, page_size, 1, D_r) fp16
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    bits: int,
    scratch: dict | None = None,
):
    """Quantize new latent rows straight into the paged cache and copy their rope keys.

    The quantization runs through the same CUDA kernel as the MHA quantized cache
    (quant_cache_cont: H32 rotation, absmax midpoint grid, bit-plane packing), into contiguous
    row temporaries that a small Triton kernel then scatters to pages. That keeps the packed
    format bit-identical to CacheLayer_quant's, so the shared plane loaders read it as-is."""
    from ...ext import exllamav3_ext as ext
    bsz, length, D_c = ckv_new.shape
    D_r = kpe_new.shape[-1]
    page_size = qk.shape[1]
    if length == 0:
        return
    rows = bsz * length
    groups = D_c // 32
    w_tot = groups * bits

    tmp_q = g_tensor_cache.get(ckv_new.device, (rows, w_tot), torch.int, "mla_qtmp")
    tmp_s = g_tensor_cache.get(ckv_new.device, (rows, groups), torch.half, "mla_stmp")

    _dbg_sync(f"upstream-of-append rows={rows} (not an MLA kernel)", ckv_new.device)
    ext.quant_cache_cont(ckv_new.reshape(rows, D_c).contiguous(), tmp_q, tmp_s, 0.0)
    _dbg_sync(f"quant_cache_cont rows={rows} bits={bits}", ckv_new.device)
    with torch.cuda.device(ckv_new.device):
        _mla_kv_quant_scatter_kernel[(rows,)](
            tmp_q, tmp_s, kpe_new.reshape(rows, D_r).contiguous(),
            qk, sk, kpe_cache, block_table, cache_seqlens,
            block_table.shape[1], length, page_size,
            w_tot, triton.next_power_of_2(w_tot), groups, D_r,
            num_warps = 2, num_stages = 2,
        )
    _dbg_sync("mla_kv_quant_scatter", ckv_new.device)


def mla_attn_triton_decode(
    q_lat: torch.Tensor,        # (H, bsz * q_len, D_c) fp16, absorbed, head-major
    q_pe: torch.Tensor,         # (H, bsz * q_len, D_r) fp16, head-major
    ckv_cache: torch.Tensor,    # (pages, page_size, 1, D_c)
    kpe_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    bsz: int,
    q_len: int,
    causal: bool = True,
    softmax_scale: float | None = None,
    pre_appended_len: int = 0,
    out: torch.Tensor | None = None,
    block_h: int | None = None,
    block_n: int | None = None,
    num_splits: int | None = None,
    max_kv_len: int | None = None,
    scratch: dict | None = None,
    qc: tuple | None = None,    # (scales, bits): ckv_cache is the packed int32 tensor
    qc_trans: bool = True,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> torch.Tensor:
    n_q_heads, n_rows, D_c = q_lat.shape
    D_r = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    assert n_rows == bsz * q_len

    if qc is not None:
        from .triton_paged import _get_h32
        ckv_scales, qc_bits = qc
        assert ckv_cache.shape[-1] == D_c // 32 * qc_bits
        h32 = _get_h32(q_lat.device)
        if _qc_trans_override is not None:
            qc_trans = _qc_trans_override != "0"
    else:
        ckv_scales, qc_bits, h32 = q_lat, 0, q_lat

    if out is None:
        out = torch.empty_like(q_lat)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D_c + D_r)

    block_m = triton.next_power_of_2(q_len)
    if block_h is None:
        # 16 rows fills the tl.dot M axis; more heads per program means fewer redundant passes
        # over the latent cache, which is what keeps large-head-count models compute-bound
        block_h = max(16 // block_m, 1)
    block_h = min(block_h, max(1, triton.next_power_of_2(n_q_heads)))
    block_rows = block_m * block_h
    if block_n is None:
        # qc: one big expanded tile per iteration, no pipelining (the expansion is ALU work the
        # scheduler overlaps anyway); swept best on Ampere/Ada/Blackwell at 512-wide latents.
        # fp16: smaller tiles, deeper pipeline. Small-smem devices step down the ladder (smem.py)
        bn0 = (32 if D_c <= 512 else 16) if qc is None else (_qc_bn_override or 64)
    else:
        bn0 = block_n
    if num_stages is None:
        num_stages = 3 if qc is None else 1
    if num_warps is None:
        num_warps = 4 if qc is None else 8
    # kv tile first, then head tile, then pipeline depth (smem.py); the stock config leads
    if block_n is None:
        candidates = [(bh, bn, ns) for ns in range(num_stages, 0, -1)
                      for bh in halving_ladder(block_h, 1) for bn in halving_ladder(bn0)]
    else:
        candidates = [(block_h, block_n, num_stages)]
    num_pages_per_seq = block_table.shape[1]

    max_k_len = num_pages_per_seq * page_size
    if max_kv_len is not None:
        max_k_len = min(max_k_len, max_kv_len)

    # Workspace is sized to the device cap, NOT the live split count: num_splits tracks
    # max_k_len (context), and sizing the buffers to it would keep a new tensor-cache entry
    # for every 4*block_n tokens of context growth (hundreds of MB of dead workspace over a
    # long session). The kernels only touch the first programs * num_splits * block_rows
    # rows of the cap-sized buffers
    target = 2 * _get_sm_count(q_lat.device)

    def prepare(cfg):
        """Head-block count, split count, workspace and the split kernel's argument list for
        one (head tile, kv tile, stages) config."""
        block_h, block_n, _ = cfg
        block_rows = block_m * block_h
        h_blocks = triton.cdiv(n_q_heads, block_h)
        programs = bsz * h_blocks
        splits_cap = max(1, min(target // programs, 128))
        splits = num_splits
        if splits is None:
            splits = max(1, min(splits_cap, triton.cdiv(max_k_len, 4 * block_n)))
        else:
            splits_cap = max(splits_cap, splits)
        split_len = triton.cdiv(triton.cdiv(max_k_len, splits), block_n) * block_n
        if splits > 1:
            n_o = programs * splits_cap * block_rows * D_c
            n_ml = programs * splits_cap * block_rows * 2
            if scratch is not None:
                buf = scratch.get(n_o)
                if buf is None:
                    buf = scratch[n_o] = (
                        torch.empty(n_o, dtype = torch.float32, device = q_lat.device),
                        torch.empty(n_ml, dtype = torch.float32, device = q_lat.device),
                    )
                partial_o, partial_ml = buf
            else:
                # Shared across layers on the device (sequential use on one stream)
                partial_o = g_tensor_cache.get(q_lat.device, (n_o,), torch.float, "mla_dec_po")
                partial_ml = g_tensor_cache.get(q_lat.device, (n_ml,), torch.float, "mla_dec_ml")
        else:
            partial_o = partial_ml = q_lat
        args = (
            q_lat, q_pe, ckv_cache, kpe_cache, ckv_scales, h32, block_table, cache_seqlens, out,
            partial_o, partial_ml,
            split_len, num_pages_per_seq, splits,
            qc_bits, bool(qc_trans), False, bsz, q_len, pre_appended_len, n_q_heads, page_size, D_c, D_r, float(softmax_scale),
            bool(causal), splits == 1,
            block_m, block_h, block_rows, block_n,
        )
        return args, splits, split_len, partial_o, partial_ml, programs, block_rows

    with torch.cuda.device(q_lat.device):
        pick_key = (D_c, D_r, qc_bits, bool(qc_trans), q_len, bool(causal), num_warps, candidates[0])
        block_h, block_n, num_stages = pick_config(
            q_lat.device, "mla_attn_decode", pick_key, candidates,
            lambda cfg: shared_bytes(_mla_decode_split_kernel, prepare(cfg)[0], num_warps = num_warps, num_stages = cfg[2]))
    args, num_splits, split_len, partial_o, partial_ml, programs, block_rows = prepare((block_h, block_n, num_stages))

    if _debug_sync:
        _dbg_sync("upstream-of-decode (not an MLA kernel)", q_lat.device)
        _dbg_snap = (cache_seqlens.cpu().tolist(), block_table.cpu())
    with torch.cuda.device(q_lat.device):
        _mla_decode_split_kernel[(programs, num_splits)](
            *args, num_warps = num_warps, num_stages = num_stages,
        )
        try:
            _dbg_sync("mla_decode_split", q_lat.device)
        except RuntimeError:
            print(f" !! mla_decode_split fault: grid=({programs},{num_splits}) bsz={bsz} q_len={q_len} "
                  f"H={n_q_heads} D_c={D_c} D_r={D_r} qc_bits={qc_bits} qc_trans={qc_trans} "
                  f"block m/h/rows/n={block_m}/{block_h}/{block_rows}/{block_n} "
                  f"split_len={split_len} npps={num_pages_per_seq} max_k_len={max_k_len} "
                  f"warps={num_warps} stages={num_stages} dev={q_lat.device} "
                  f"pre_app={pre_appended_len} causal={causal} "
                  f"cache={tuple(ckv_cache.shape)} kpe={tuple(kpe_cache.shape)} "
                  f"bt={tuple(block_table.shape)} out={tuple(out.shape)}")
            # The device context is poisoned, but host-side copies made BEFORE the launch may
            # still be readable on some driver states; try to dump the invariants
            try:
                sl, bt = _dbg_snap
                print(f" !! seqlens={sl} (+pre_app={pre_appended_len}; capacity npps*ps={num_pages_per_seq * page_size})")
                print(f" !! bt min={int(bt.min())} max={int(bt.max())} total_pages={ckv_cache.shape[0]}")
                print(f" !! invariant seqlen: {all(x + pre_appended_len <= num_pages_per_seq * page_size for x in sl)}")
                used = [bt[i, : (sl[i] + pre_appended_len + page_size - 1) // page_size] for i in range(bsz)]
                print(f" !! used-page ids in range: "
                      f"{all(int(u.min()) >= 0 and int(u.max()) < ckv_cache.shape[0] for u in used if u.numel())}")
                print(f" !! used pages per row: {[u.tolist() for u in used]}")
            except Exception as e2:
                print(f" !! dump failed: {e2}")
            raise
        if num_splits > 1:
            block_d = min(64, D_c)
            _mla_decode_combine_kernel[(programs, D_c // block_d)](
                partial_o, partial_ml, out, h32, num_splits,
                qc_bits, bsz, q_len, n_q_heads, D_c, block_m, block_h, block_rows, block_d,
                num_warps = 4, num_stages = 1,
            )
            _dbg_sync("mla_decode_combine", q_lat.device)
    return out


def _absorb_cfg():
    f = os.environ.get("EXL3_MLA_ABSORB_CFG", "")
    if not f or f == "legacy":
        return 128, 4, 2
    v = [int(t) for t in f.split(",")]
    return v[0], v[1], (v[2] if len(v) > 2 else 2)


def _pf_fast() -> bool:
    return os.environ.get("EXL3_MLA_PF_FAST", "0") != "0"


def _row_bucket(R: int) -> str:
    """Row-count bucket for the frozen prefill tiles. The model only ever asks for a handful of
    row counts (255 / 1792 / 2048 / 3840 / 4096 at GLM dims), but the buckets keep an unseen
    shape on a sane tile instead of on the swept one."""
    if R <= 512:
        return "small"
    if R <= 2560:
        return "mid"
    return "big"


# EXL3_MLA_PF_FAST (default 0): frozen per-row-bucket tiles for the prefill MLA kernels,
# swept offline at the GLM prefill row counts (mlapf1: scratch/mlapf1/mb_mla_pf.py, ~250 tile
# configs, log scratch/mlapf1/mb_all.log). Absorb: (BLOCK_M, BLOCK_N, warps, stages, DC, TRANS)
# with DC > 0 selecting the chunked-reduction kernel. Unfold: (BLOCK_M, BLOCK_K, BLOCK_N, stages,
# warps). mha2: unchanged -- a 50-config sweep left the shipped tile first, so it is not listed.
# Every frozen tile is BITWISE against the legacy kernel (max-abs 0.0), so the flag carries no
# numerics change at all; what it removes is spills (absorb 85, unfold 327 VGPRs) and one q
# re-read (absorb BLOCK_N 512 = the whole latent width = one n block, so q is read once).
# "small" (R <= 512) is the legacy tile for both kernels, deliberately: those rows are the
# decode / verify / MTP / 255-row-tail shapes, they run on the served path, and round2 already
# swept the decode tiles. The prefill lever must not touch them.
_PF_ABSORB = {
    "small": (64, 128, 4, 2, 0, 0),
    "mid": (64, 512, 16, 1, 64, 1),
    "big": (64, 512, 16, 1, 64, 1),
}
_PF_UNFOLD = {
    "small": (64, 128, 256, 2, 4),
    "mid": (64, 32, 256, 2, 4),
    "big": (64, 32, 256, 2, 4),
}


def _mla_ext():
    from ...ext import exllamav3_ext
    return exllamav3_ext


_DEC_VALU_WARNED = False


def _dec_valu_on() -> bool:
    """Decode / verify rows (R <= 8) of the MLA absorb and unfold run on the VALU dot2-chain kernels (ext.mla_absorb_dec /
    mla_unfold_dec), bit-identical to the Triton WMMA kernels. On by default (HIP); EXL3_MLA_DEC_VALU=0 turns it off (read per
    call). An extension build without the kernels falls back to the Triton path with one log line."""
    global _DEC_VALU_WARNED
    if os.environ.get("EXL3_MLA_DEC_VALU", "1") == "0" or torch.version.hip is None:
        return False
    ext = _mla_ext()
    if not (hasattr(ext, "mla_absorb_dec") and hasattr(ext, "mla_unfold_dec")):
        if not _DEC_VALU_WARNED:
            _DEC_VALU_WARNED = True
            print(" -- MLA VALU decode kernels not in this extension build: using the Triton path (rebuild the extension to enable them)")
        return False
    return True


def _dec_valu_ok(R, w_uk_flat, H, qk_nope, qk_dim, q) -> bool:
    if R > 8 or not _dec_valu_on() or not hasattr(_mla_ext(), "mla_absorb_dec"):
        return False
    return (qk_nope == 256 and w_uk_flat.dtype == torch.half and w_uk_flat.is_contiguous() and w_uk_flat.shape[1] == H * 256 and
            w_uk_flat.shape[0] % 32 == 0 and q.dtype == torch.half and q.stride(2) == 1 and q.stride(1) == qk_dim and
            qk_dim % 8 == 0 and q.stride(0) % 8 == 0 and q.data_ptr() % 16 == 0 and w_uk_flat.data_ptr() % 16 == 0)


def _dec_valu_unfold_ok(R, o_lat, w_uv_flat, H, v_head_dim) -> bool:
    if R > 8 or not _dec_valu_on() or not hasattr(_mla_ext(), "mla_unfold_dec"):
        return False
    return (v_head_dim == 256 and o_lat.dtype == torch.half and w_uv_flat.dtype == torch.half and o_lat.is_contiguous() and
            w_uv_flat.is_contiguous() and tuple(w_uv_flat.shape) == (o_lat.shape[2], H * 256) and o_lat.shape[2] % 8 == 0 and
            o_lat.data_ptr() % 4 == 0 and w_uv_flat.data_ptr() % 4 == 0)


def mla_absorb(q: torch.Tensor, w_uk_flat: torch.Tensor, n_q_heads: int, qk_nope_head_dim: int):
    """(R, H, qk_head_dim) token-major queries -> (H, R, kv_lora_rank) head-major absorbed
    queries, W_UK read from the flat layout."""
    R, H, qk_dim = q.shape
    D_c = w_uk_flat.shape[0]
    out = torch.empty((H, R, D_c), dtype = torch.half, device = q.device)
    if _dec_valu_ok(R, w_uk_flat, H, qk_nope_head_dim, qk_dim, q):
        _mla_ext().mla_absorb_dec(q, w_uk_flat, out)      # VALU dot2 chain, bitwise equal to the Triton dot
        return out
    block_m = min(64, triton.next_power_of_2(max(R, 16)))
    # EXL3_MLA_ABSORB_CFG="bn,warps[,stages]" (read per call, default "128,4,2" = legacy): the N tile
    # only splits output columns, the K reduction stays one dot over D_nope
    bn, nw, ns = _absorb_cfg()
    # EXL3_MLA_PF_FAST=1: frozen tile per row bucket, unless ABSORB_CFG was set explicitly
    if _pf_fast() and "EXL3_MLA_ABSORB_CFG" not in os.environ:
        block_m, bn, nw, ns, dc, tr = _PF_ABSORB[_row_bucket(R)]
        if dc and bn <= D_c and D_c % bn == 0:
            try:
                with torch.cuda.device(q.device):
                    _mla_absorb_kc_kernel[(triton.cdiv(R, block_m), D_c // bn, H)](
                        q, w_uk_flat, out, R,
                        H, qk_dim, H * qk_dim, qk_nope_head_dim,
                        triton.next_power_of_2(qk_nope_head_dim), D_c,
                        block_m, bn, dc, tr,
                        num_warps = nw, num_stages = 1,
                    )
                _dbg_sync("mla_absorb_kc", q.device)
                return out
            except triton.runtime.errors.OutOfResources:
                # Launch refused before running anything (tile too big for this device's LDS at
                # these dims): fall through to the legacy one-shot dot
                block_m = min(64, triton.next_power_of_2(max(R, 16)))
                bn, nw, ns = 128, 4, 2
    with torch.cuda.device(q.device):
        _mla_absorb_kernel[(triton.cdiv(R, block_m), D_c // bn, H)](
            q, w_uk_flat, out, R,
            H, qk_dim, H * qk_dim, qk_nope_head_dim, triton.next_power_of_2(qk_nope_head_dim), D_c,
            block_m, bn,
            num_warps = nw, num_stages = ns,
        )
    _dbg_sync("mla_absorb", q.device)
    return out


def mla_unfold_block_k(device, n_q_heads: int, D_c: int, v_head_dim: int, block_m: int) -> int:
    """K tile of _mla_unfold_kernel: 128 where it fits the device's shared memory, halved until it does
    otherwise (64 KB parts at D_v 256: the W_UV tile alone is BLOCK_K x D_v halves). A loop tile only: the
    grid and output are unchanged"""
    def probe(bk):
        R = block_m
        o_lat = torch.empty((n_q_heads, R, D_c), dtype = torch.half, device = device)
        w = torch.empty((D_c, n_q_heads * v_head_dim), dtype = torch.half, device = device)
        out = torch.empty((R, n_q_heads, v_head_dim), dtype = torch.half, device = device)
        return shared_bytes(_mla_unfold_kernel, (o_lat, w, out, R, n_q_heads, D_c, v_head_dim, block_m, bk),
                            num_warps = 4, num_stages = 2)
    return pick_config(device, "mla_unfold", (n_q_heads, D_c, v_head_dim, block_m), halving_ladder(128), probe)


def _unfold_cfg(R: int, v_head_dim: int):
    """(block_m, block_k, block_n, num_stages, num_warps) for mla_unfold. EXL3_MLA_UNFOLD_CFG=
    "bk,bn,stages,warps[,bm]" forces one (A/B); EXL3_MLA_PF_FAST=1 takes the frozen per-row-bucket
    tile when UNFOLD_CFG is unset; "legacy" or unset = the default below."""
    block_m = min(64, triton.next_power_of_2(max(R, 16)))
    f = os.environ.get("EXL3_MLA_UNFOLD_CFG", "")
    if f and f != "legacy":
        bk, bn, st, nw, *bm = (int(t) for t in f.split(","))
        return (min(bm[0], block_m) if bm else block_m), bk, min(bn, v_head_dim), st, nw
    if _pf_fast():
        bm, bk, bn, st, nw = _PF_UNFOLD[_row_bucket(R)]
        return min(bm, block_m), bk, min(bn, v_head_dim), st, nw
    # Default = one V tile, 2 stages, k tile halved until it fits. Split-V restores the
    # full 128 k tile at D_v 256 but measured 1.6-1.9x slower; the best decode tile ("64,256,1,8",
    # 99 vs 116 us/call, bit-exact) moved full-model decode by -0.2% (noise), so it is not default
    return block_m, 128, v_head_dim, 2, 4


def mla_unfold(o_lat: torch.Tensor, w_uv_flat: torch.Tensor, v_head_dim: int, out: torch.Tensor = None):
    """(H, R, kv_lora_rank) head-major latent output -> (R, H, v_head_dim) token-major.
    out (nc2 S1-rest): optional (R, H * v_head_dim) fp16 row view with unit column stride and any row pitch."""
    H, R, D_c = o_lat.shape
    out_pitch = 0
    if out is not None:
        assert out.dtype == torch.half and out.dim() == 2 and out.shape == (R, H * v_head_dim) and out.stride(1) == 1 \
            and out.stride(0) >= H * v_head_dim
        out_pitch = out.stride(0) if out.stride(0) != H * v_head_dim else 0
    else:
        out = torch.empty((R, H, v_head_dim), dtype = torch.half, device = o_lat.device)
    if out_pitch == 0 and _dec_valu_unfold_ok(R, o_lat, w_uv_flat, H, v_head_dim):
        _mla_ext().mla_unfold_dec(o_lat, w_uv_flat, out)    # see mla_absorb_dec
        return out
    block_m, block_k, block_n, stages, warps = _unfold_cfg(R, v_head_dim)
    # A forced/default tile that does not fit in shared memory halves its k tile (probed once
    # per (device, dims, tile) and remembered)
    fb_key = (o_lat.device.index, D_c, v_head_dim, block_m, block_n, stages, warps)
    block_k = _unfold_block_k.get(fb_key, block_k or 128)
    grid = (triton.cdiv(R, block_m), H, triton.cdiv(v_head_dim, block_n))
    with torch.cuda.device(o_lat.device):
        while True:
            try:
                _mla_unfold_kernel[grid](
                    o_lat, w_uv_flat, out, R,
                    H, D_c, v_head_dim,
                    block_m, block_k, block_n, out_pitch,
                    num_warps = warps, num_stages = stages,
                )
                _unfold_block_k[fb_key] = block_k
                break
            except triton.runtime.errors.OutOfResources:
                # Launch failed before running anything; a narrower k tile is safe
                assert block_k > 16, "MLA unfold kernel does not fit in shared memory"
                block_k //= 2
    _dbg_sync("mla_unfold", o_lat.device)
    return out


def mla_attn_triton_prefill_mha(
    q: torch.Tensor,            # (R, H, qk_head_dim) fp16, token-major, R = bsz * q_len
    w_uk_flat: torch.Tensor,    # (D_c, H * D_nope) fp16
    w_uv_flat: torch.Tensor,    # (D_c, H * D_v) fp16
    ckv_cache: torch.Tensor,    # fp16 pages or packed int32
    kpe_cache: torch.Tensor,
    block_table: torch.Tensor,
    host_seqlens: list,         # per-batch PRE-append lengths (host ints; prefill is not graphed)
    bsz: int,
    q_len: int,
    v_head_dim: int,
    qk_nope_head_dim: int,
    softmax_scale: float,
    pre_appended_len: int = 0,
    qc: tuple | None = None,
    scratch: dict | None = None,
    tile_size: int = 4096,
    block_m: int = 128,
    block_n: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> torch.Tensor:
    """MHA-form prefill: the past is up-projected from the compressed cache in tiles (gather +
    dequant, then two plain GEMMs against the flattened kv_b halves), and a per-tile kernel
    attends with running softmax state. Returns (R, H, v_head_dim) fp16 token-major, the
    direct o_proj input; neither absorb nor unfold bmm is involved on this path."""
    R, H, qk_dim = q.shape
    assert R == bsz * q_len
    D_c = w_uk_flat.shape[0]
    D_r = qk_dim - qk_nope_head_dim
    page_size = kpe_cache.shape[1]
    dev = q.device

    # 99KB-smem devices (SM120 / consumer Ampere+) cannot hold the default 128-row q tile at
    # these head dims, and 64 KB parts (RDNA, Turing) at head dims of 256 not even the kv tiles
    # beside a 32-row one; pick the largest config that fits once via smem.pick_config
    d_nope_hi = 1 << (qk_nope_head_dim.bit_length() - 1)
    d_nope_lo = qk_nope_head_dim - d_nope_hi
    d_nope_lo_pad = triton.next_power_of_2(d_nope_lo) if d_nope_lo > 0 else 0

    if qc is not None:
        from .triton_paged import _get_h32
        ckv_scales, qc_bits = qc
        h32 = _get_h32(dev)
    else:
        ckv_scales, qc_bits, h32 = q, 0, q

    # Workspace is bounded by (tile_size, chunk length), NOT by context length, and only ONE tile
    # of up-projected K/V ever exists at a time. These are prefill-sized (128 MiB per buffer at a
    # 2048-row tile), so they are allocated per call from the caching allocator rather than kept
    # in g_tensor_cache, which is reserved for small buffers; a caller that runs the same shape
    # repeatedly can pass its own scratch dict
    def sbuf(key, shape, dtype):
        if scratch is not None:
            buf = scratch.get(key)
            if buf is None or buf.shape != torch.Size(shape):
                buf = scratch[key] = torch.empty(shape, dtype = dtype, device = dev)
            return buf
        return torch.empty(shape, dtype = dtype, device = dev)

    ts = tile_size
    ckv_t = sbuf("mha_ckv", (ts, D_c), torch.half)
    kpe_t = sbuf("mha_kpe", (ts, D_r), torch.half)
    k_nope_t = sbuf("mha_kn", (ts, H * qk_nope_head_dim), torch.half)
    v_t = sbuf("mha_v", (ts, H * v_head_dim), torch.half)
    qb = -(-q_len // 2048) * 2048
    state_m = sbuf("mha_m", (H * qb,), torch.float)[: H * q_len].view(H, q_len)
    state_l = sbuf("mha_l", (H * qb,), torch.float)[: H * q_len].view(H, q_len)
    state_acc = sbuf("mha_acc", (H * qb * v_head_dim,), torch.float) \
        [: H * q_len * v_head_dim].view(H, q_len, v_head_dim)
    out = torch.empty((R, H, v_head_dim), dtype = torch.half, device = dev)

    npps = block_table.shape[1]
    ladder = []
    bm_, bn_, ns_ = block_m, block_n, num_stages
    while True:
        ladder.append((bm_, bn_, ns_))
        if bm_ > 32:
            bm_ //= 2
        elif ns_ > 1:
            ns_ = 1
        elif bn_ > 16:
            bn_ //= 2
        else:
            break
    with torch.cuda.device(dev):
        pick_key = (qk_dim, v_head_dim, qk_nope_head_dim, D_r, block_m, block_n, num_warps, num_stages)
        block_m, block_n, num_stages = pick_config(
            dev, "mla_prefill_mha", pick_key, ladder,
            lambda cfg: shared_bytes(
                _mla_prefill_mha_kernel,
                (q, k_nope_t, v_t, kpe_t, state_m, state_l, state_acc, out,
                 0, q_len, 0, ts, 0, 1, 1, 1,
                 H, qk_dim, qk_nope_head_dim, d_nope_hi, d_nope_lo_pad,
                 D_r, v_head_dim, float(softmax_scale), cfg[0], cfg[1]),
                num_warps = num_warps, num_stages = cfg[2],
            ),
        )
        for b in range(bsz):
            total = int(host_seqlens[b]) + pre_appended_len
            past0 = total - q_len
            tiles = [(a, min(a + ts, total)) for a in range(0, total, ts)]
            for ti, (a, e) in enumerate(tiles):
                tl_len = e - a
                _mla_gather_tile_kernel[(triton.cdiv(tl_len, 64),)](
                    ckv_cache, kpe_cache, ckv_scales, h32, block_table,
                    ckv_t, kpe_t, a, tl_len, npps, b,
                    qc_bits, page_size, D_c, D_r, 64,
                    num_warps = 4, num_stages = 2,
                )
                # Up-projection as two plain contiguous GEMMs (never the strided-batched form)
                torch.mm(ckv_t[:tl_len], w_uk_flat, out = k_nope_t[:tl_len])
                torch.mm(ckv_t[:tl_len], w_uv_flat, out = v_t[:tl_len])
                cfg2 = _mha2_cfg(triton.next_power_of_2(qk_nope_head_dim), v_head_dim)
                if cfg2 is not None:
                    bm2, bn2, nw2, dc2, dv2, ns2, kr2 = cfg2
                    _mla_prefill_mha2_kernel[(triton.cdiv(q_len, bm2) * H * (v_head_dim // dv2),)](
                        q, k_nope_t, v_t, kpe_t,
                        state_m, state_l, state_acc, out,
                        b * q_len, q_len, a, tl_len, past0,
                        int(ti == 0), int(ti == len(tiles) - 1), 0,
                        H, qk_dim, qk_nope_head_dim, triton.next_power_of_2(qk_nope_head_dim),
                        D_r, v_head_dim, float(softmax_scale),
                        bm2, bn2, dc2, dv2, ns2, kr2,
                        num_warps = nw2, num_stages = 1,
                    )
                    continue
                _mla_prefill_mha_kernel[(triton.cdiv(q_len, block_m), H)](
                    q, k_nope_t, v_t, kpe_t,
                    state_m, state_l, state_acc, out,
                    b * q_len, q_len, a, tl_len, past0,
                    int(ti == 0), int(ti == len(tiles) - 1), int(e - 1 > past0),
                    H, qk_dim, qk_nope_head_dim, d_nope_hi, d_nope_lo_pad,
                    D_r, v_head_dim, float(softmax_scale),
                    block_m, block_n,
                    num_warps = num_warps, num_stages = num_stages,
                )
    _dbg_sync("mla_prefill_mha", dev)
    return out


def mla_attn_triton_prefill(
    q_lat: torch.Tensor,        # (H, bsz * q_len, D_c) head-major
    q_pe: torch.Tensor,         # (H, bsz * q_len, D_r) head-major
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    bsz: int,
    q_len: int,
    causal: bool = True,
    softmax_scale: float | None = None,
    pre_appended_len: int = 0,
    out: torch.Tensor | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    qc: tuple | None = None,    # (scales, bits): ckv_cache is the packed int32 tensor
    qc_trans: bool = True,
    num_warps: int = 8,
    num_stages: int | None = None,
) -> torch.Tensor:
    n_q_heads, n_rows, D_c = q_lat.shape
    D_r = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    assert n_rows == bsz * q_len

    if qc is not None:
        from .triton_paged import _get_h32
        ckv_scales, qc_bits = qc
        assert ckv_cache.shape[-1] == D_c // 32 * qc_bits
        h32 = _get_h32(q_lat.device)
    else:
        ckv_scales, qc_bits, h32 = q_lat, 0, q_lat

    if block_n is None:
        block_n = 32 if qc is None else 64
    if num_stages is None:
        num_stages = 2 if qc is None else 1
    # q tile, then kv tile, stepped down on small-smem devices (smem.py)
    if block_m is None:
        bm0 = 32 if qc is None else 16
        candidates = [(bm0, block_n, num_stages)] + [
            (bm, bn, ns) for ns in range(num_stages, 0, -1) for bn in halving_ladder(block_n)
            for bm in halving_ladder(bm0) if (bm, bn, ns) != (bm0, block_n, num_stages)]
    else:
        candidates = [(block_m, block_n, num_stages)]

    if out is None:
        out = torch.empty_like(q_lat)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D_c + D_r)

    def args_for(cfg):
        bm, bn, _ = cfg
        return (
            q_lat, q_pe, ckv_cache, kpe_cache, ckv_scales, h32, block_table, cache_seqlens, out,
            block_table.shape[1], q_len, n_rows,
            qc_bits, bool(qc_trans), pre_appended_len, n_q_heads, page_size, D_c, D_r, float(softmax_scale),
            bool(causal), bm, bn,
        )

    with torch.cuda.device(q_lat.device):
        pick_key = (D_c, D_r, qc_bits, bool(qc_trans), bool(causal), num_warps, candidates[0])
        block_m, block_n, num_stages = pick_config(
            q_lat.device, "mla_attn_prefill", pick_key, candidates,
            lambda cfg: shared_bytes(_mla_prefill_kernel, args_for(cfg), num_warps = num_warps, num_stages = cfg[2]))
        _mla_prefill_kernel[(triton.cdiv(q_len, block_m), bsz * n_q_heads)](
            *args_for((block_m, block_n, num_stages)), num_warps = num_warps, num_stages = num_stages,
        )
    _dbg_sync("mla_prefill", q_lat.device)
    return out
