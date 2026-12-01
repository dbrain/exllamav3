from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from .module import Module
from .rmsnorm import RMSNorm
from ..model.config import Config
from ..ext import exllamav3_ext as ext
from ..util.backend import HC_FOLD, HC_FOLD_MAX_R, ROCM
from ..util.tensor import g_tensor_cache
from ..util.device_copy import to_device
from .attention_fn.smem import NoFittingConfig
import os
import math
from .quant.exl3 import PAD_MIN_ROWS as _PAD_MIN_ROWS, PAD_ELEMS as _PAD_ELEMS

def _pad_pitch_for(k: int) -> int:
    # keep in step with exllamav3_ext/pad_pitch.h pad_pitch_for
    return k + _PAD_ELEMS if (k * 2) % 1024 == 0 else k

# EXL3_NC2_HC_YPAD=1 (attention site) / EXL3_NC2_HC_YPAD_MLP=1 (MLP site), read per call: the fused mix_norm writes
# its normed output at the GEMM row pitch when the site accepts a row-padded input (params["hc_pad_ok"], set by the transformer), so the consumers' pad_copy_in disappears.
# Same kernels, only the store address moves: bit-exact.
def _hc_y_out(b: int, s: int, D: int, dev, params: dict) -> torch.Tensor:
    R = b * s
    site = params.get("hc_pad_ok")
    flag = "EXL3_NC2_HC_YPAD_MLP" if site == "mlp" else "EXL3_NC2_HC_YPAD"
    if site and R >= _PAD_MIN_ROWS and os.environ.get(flag, "0") == "1" \
            and os.environ.get("EXL3_OPROJ_PAD", "1") != "0":
        pitch = _pad_pitch_for(D)
        if pitch != D:
            return torch.empty((R, pitch), dtype = torch.half, device = dev)[:, :D].view(b, s, D)
    return torch.empty((b, s, D), dtype = torch.half, device = dev)

# gfx1151: store the GatedResidual mixer weights (the only fp16 bulk in an EXL3 model, 22% of
# decode weight bytes) as per-row int8 and dequantize in the fused kernel. ROCm only; opt out
# with EXL3_HIP_GR_MIX_Q8=0.
_GR_KEEP_ALL = os.environ.get("EXL3_GR_KEEP_ALL", "0") == "1"      # keep fp16 fused weights next to the int8 ones
# optional sidecar with re-derived int8 codes (same format, same absmax scales, GPTQ-style rounding): EXL3_GR_Q8_SIDECAR=file.safetensors,
# keys {site}.fn_q8 (M, H*D) int8 and {site}.up_q8 (H*D, rank) int8. Off (unset) = the plain absmax rounding.
_GR_Q8_SIDECAR = os.environ.get("EXL3_GR_Q8_SIDECAR") or None
_sidecar_cache = {}

def apply_q8_sidecar(key, fn_q8, up_q8_rows, path = None):
    """Return (fn_q8, up_q8_rows) from the sidecar for this site, or the inputs unchanged when there is none."""
    path = path or _GR_Q8_SIDECAR
    if not path:
        return fn_q8, up_q8_rows
    if path not in _sidecar_cache:
        from safetensors import safe_open
        _sidecar_cache[path] = safe_open(path, "pt")
    f = _sidecar_cache[path]
    if f"{key}.fn_q8" not in f.keys():
        return fn_q8, up_q8_rows
    fq = f.get_tensor(f"{key}.fn_q8").to(fn_q8.device)
    uq = f.get_tensor(f"{key}.up_q8").to(up_q8_rows.device)
    assert fq.dtype == torch.int8 and uq.dtype == torch.int8 and fq.shape == fn_q8.shape and uq.shape == up_q8_rows.shape, key
    assert int(fq.min()) >= -127 and int(uq.min()) >= -127, key
    return fq.contiguous(), uq.contiguous()

# group scales for the int8 mixer weights, requantised at load from the stored fp16 weights (no pack change).
# fn: one fp32 scale per 128 consecutive k per row; up: one per 64 consecutive ranks per output column. The kernels read
# weight = half(code * scale) as fp32 (bit-exact twin of the fp16 kernels on dequantised half weights).
# EXL3_GR_GS: "0" off (per-row scales, the old behaviour), "1" group scales replace the per-row ones, "2" both resident
# (measurement harness: GatedResidual.GS_ON switches between them in one load).
_GR_GS = os.environ.get("EXL3_GR_GS", "0")
GS_FN, GS_UP = 128, 64
# EXL3_GR_GS_SIDECAR=file.safetensors: optional re-derived group-int8 codes (GPTQ-style rounding on the same group scales), keys {site}.fn_g8
# (M, H*D) int8 and {site}.up_g8 (H*D, rank) int8. Unset = plain absmax rounding.
_GR_GS_SIDECAR = os.environ.get("EXL3_GR_GS_SIDECAR") or None

GS_STATS = {"sidecar": 0, "plain": 0, "rejected": 0}     # sites by source of the group codes (printed by the Qwen server after load)
GS_SIDECAR_MAX_MEAN_STEPS = 1.0

def apply_gs_sidecar(key, fq, upx, H, Dh, rank, path = None):
    """(fn codes (M, H*D), upx codes (H, Dh/4, rank, 4)) from the sidecar for this site, or the inputs when there is none.
    fq / upx are the plain group-rounded codes on the same scales: a sidecar made for other weights moves the codes by far more
    than GPTQ rounding does (mean |delta| well under one step), so a site whose mean delta exceeds one step is rejected (plain codes)."""
    path = path or os.environ.get("EXL3_GR_GS_SIDECAR") or _GR_GS_SIDECAR     # read at load time: a wrapper may import this module before the server sets the variable
    if not path:
        GS_STATS["plain"] += 1
        return fq, upx
    # a sidecar that cannot be used (missing or unreadable file, wrong dtype or shape, codes outside +-127) never stops the load or
    # changes the weights: the site keeps its plain group rounding and is counted as rejected
    try:
        if path not in _sidecar_cache:
            from safetensors import safe_open
            _sidecar_cache[path] = safe_open(path, "pt")
        f = _sidecar_cache[path]
        if f"{key}.fn_g8" not in f.keys():
            GS_STATS["plain"] += 1
            return fq, upx
        f2 = f.get_tensor(f"{key}.fn_g8").to(fq.device); u2 = f.get_tensor(f"{key}.up_g8").to(fq.device)
        if not (f2.dtype == torch.int8 and u2.dtype == torch.int8 and f2.shape == fq.shape and tuple(u2.shape) == (H * Dh, rank)):
            raise ValueError(f"dtype or shape mismatch (fn {f2.dtype} {tuple(f2.shape)}, up {u2.dtype} {tuple(u2.shape)})")
        if int(f2.min()) < -127 or int(u2.min()) < -127:
            raise ValueError("code outside +-127")
        u2 = u2.reshape(H, Dh // 4, 4, rank).permute(0, 1, 3, 2).contiguous()
    except Exception as e:                                          # noqa: BLE001
        print(f"hyperconnections: sidecar unusable at {key} ({type(e).__name__}: {e}), plain group rounding", flush = True)
        GS_STATS["rejected"] += 1
        return fq, upx
    mf = (f2.int() - fq.int()).abs().float().mean().item(); mu = (u2.int() - upx.int()).abs().float().mean().item()
    if mf > GS_SIDECAR_MAX_MEAN_STEPS or mu > GS_SIDECAR_MAX_MEAN_STEPS:
        print(f"hyperconnections: sidecar codes rejected at {key} (mean step delta fn {mf:.3f} up {mu:.3f}), plain group rounding", flush = True)
        GS_STATS["rejected"] += 1
        return fq, upx
    GS_STATS["sidecar"] += 1
    return f2.contiguous(), u2

def group_quant(fn32, up32, H, Dh, rank):
    """fn32 (M, H*Dh) fp32 folded fn, up32 (H*Dh, rank) fp32 up -> (fn_codes int8 (M, H*Dh), fn_gs f32 (M*H*Dh/128), upx_codes int8 (H, Dh/4, rank, 4), up_gs f32 (H*Dh*ceil(rank/64))).
    Scale = group absmax / 127 (floor 1e-12), code = round(w / scale) clamped to +-127. The last up group may be partial."""
    M = fn32.shape[0]
    g = fn32.view(M, H * Dh // GS_FN, GS_FN)
    fs = g.abs().amax(dim = 2).clamp_min_(1e-12) / 127.0
    fq = torch.round(g / fs[:, :, None]).clamp_(-127, 127).to(torch.int8).view(M, H * Dh).contiguous()
    ng = (rank + GS_UP - 1) // GS_UP
    pad = ng * GS_UP - rank
    u = torch.nn.functional.pad(up32, (0, pad)) if pad else up32
    ug = u.view(H * Dh, ng, GS_UP)
    us = ug.abs().amax(dim = 2).clamp_min_(1e-12) / 127.0
    uq = torch.round(ug / us[:, :, None]).clamp_(-127, 127).to(torch.int8).view(H * Dh, ng * GS_UP)[:, :rank]
    upx = uq.reshape(H, Dh // 4, 4, rank).permute(0, 1, 3, 2).contiguous()
    ups = us.view(H, Dh // 4, 4, ng).permute(0, 1, 3, 2).contiguous().view(-1)
    return fq, fs.contiguous().view(-1), upx, ups

_GR_MIX_Q8 = bool(torch.version.hip) and os.environ.get("EXL3_HIP_GR_MIX_Q8", "1") != "0"

# hc mix fused with the consumer RMSNorm (hc_mix_norm: one finalize+norm launch instead of
# finalize + rms_norm); bit-identical to mix() -> half -> norm.forward(out_dtype = half)
_FUSE_HC_NORM = os.environ.get("EXL3_FUSE_HC_NORM", "1") != "0" and os.environ.get("EXL3_DEC_NORM", "1") != "0"

_hc_mix_support_cache: dict[tuple[object, int], bool] = {}


def _hc_mix_supported(device: torch.device) -> bool:
    """Return whether the fused kernels' fixed 32-lane shuffle layout is valid."""
    support_fn = getattr(ext, "hc_mix_supported", None)
    if support_fn is None or device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (support_fn, index)
    if key not in _hc_mix_support_cache:
        _hc_mix_support_cache[key] = bool(support_fn(index))
    return _hc_mix_support_cache[key]

# Prefill-sized GatedResidual mixes run the tiled deterministic kernel (rank-consistent under
# TP, see hc_mix_tiled.cu); 0 falls back to the cuBLAS GEMM path
_gr_mix_tiled_enable = os.environ.get("EXL3_GR_MIX_TILED", "1") != "0"

# Non-TP prefill-sized GatedResidual mixes run the fp16 Tensor-Core Triton fast path
# (gated_residual_triton.py) and fold the previous site's apply_ into the next mix;
# 0 forces the deterministic int8 gr_mix_tiled path even on single GPU
_gr_mix_fast_enable = os.environ.get("EXL3_GR_MIX_FAST", "1") != "0"

# Decode row counts: launch-count folds for the mHC sites (hc_mix_fused, hc_fuse.cuh). apply_ defers its
# residual update into the next site's mix, and the RMSNorm a block runs after a mix executes inside its
# finalize. Bit-identical to the unfused launches; EXL3_HC_FOLD selects (per-backend default in util/backend.py)
# Kyojin's mHC decode paths take precedence when selected explicitly: EXL3_FUSE_HC_NORM (one-pass hc_mix_norm,
# _mix_norm) or EXL3_BLOCK_GRAPH (a captured block must not leave its last apply_ deferred outside the graph)
_ky_hc_dec = os.environ.get("EXL3_FUSE_HC_NORM", "0") != "0" or os.environ.get("EXL3_BLOCK_GRAPH", "0") == "1"
_hc_fold = HC_FOLD and not _ky_hc_dec
_HC_FOLD_MAX_R = HC_FOLD_MAX_R


def _apply_pending(pending):
    """Run a deferred residual apply (x, y, post, comb) in place on its own x; comb None is the GatedResidual form"""
    x, y, post, comb = pending
    b, s, H, D = x.shape
    R = b * s
    ext.hc_apply(x.view(R, H, D), y.reshape(R, D), post.reshape(R, H),
                 comb.view(R, H, H) if comb is not None else None, None, None)


def hc_flush(params: dict):
    """Run a deferred apply_ (held in params["hc_pending"]: the HC_FOLD decode deferral or a prefill deferral
    of EXL3_PF_HC_FUSE / EXL3_PF_GR_FUSE) before anything other than the next site's mix reads its streams"""
    p = params.pop("hc_pending", None)
    if p is not None:
        _apply_pending(p)

# mHC (manifold-constrained hyper-connections, DeepSeek-V4): the residual is carried as
# hc_mult parallel fp32 streams shaped (bsz, seq, hc_mult, hidden). ExpandStreams broadcasts
# the embedding into the streams, each sublayer site mixes them through a HyperConnection
# (sigmoid pre/post weights + Sinkhorn-normalized combine matrix), and HyperHead collapses
# them before the final norm. TransformerBlock consumes HyperConnection via optional
# attn_hc/mlp_hc parameters.


class ExpandStreams(Module):
    """Broadcast the embedding into hc_mult parallel residual streams, fp32."""

    def __init__(self, config: Config, key: str, hc_mult: int):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult

    @override
    def optimizer_targets(self):
        return []

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        rows = x.shape[0] * x.shape[1]
        if rows > GatedResidual.MAX_FORWARD_ROWS:
            raise ValueError(f"hyperconnection mixer: a forward of {rows} rows exceeds the kernel grid limit of {GatedResidual.MAX_FORWARD_ROWS} rows; use a prefill chunk of at most {GatedResidual.MAX_FORWARD_ROWS} rows")
        return x.float().unsqueeze(2).expand(-1, -1, self.hc_mult, -1).contiguous()

    def tp_export(self, plan, producer):
        # Stateless stream broadcast; the residual (and its stream stack) is replicated
        return {
            "cls": ExpandStreams,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
            },
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        module = ExpandStreams(config = None, **exported["kwargs"])
        module.device = local_context["device"]
        return module


class HyperConnection(Module):
    """mHC mixer for one sublayer site. Owns raw fp32 tensors {key}_fn ((2 + H) * H rows,
    H * hidden cols), {key}_base, {key}_scale. Not a standalone graph module: TransformerBlock
    calls mix() around its attn/mlp sites."""

    def __init__(
        self,
        config: Config | None,
        key: str,                    # e.g. "layers.{idx}.hc_attn"; tensors at "{key}_fn" etc.
        hc_mult: int,
        hidden_size: int,
        sinkhorn_iters: int,
        hc_eps: float,
        rms_norm_eps: float,
        carry_pre: bool = False,
        comb: bool = True,
        post_scale: float = 2.0,
        post_eps: float = 0.0,
    ):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult
        # comb False (Hy4 identity hyper-connections): no stream mixing matrix, the site only adds its
        # output to every stream (x <- x + post (x) y) and {key}_fn holds the 2H pre/post rows.
        # post = post_scale * sigmoid(.) + post_eps
        self.comb = comb
        self.post_scale = post_scale
        self.post_eps = post_eps
        assert comb or not carry_pre
        # V4.1: a site collapses its streams with the PREVIOUS site's pre weights (the first site
        # takes stream 0) and publishes its own through params["hc_pre"] for the next one
        self.carry_pre = carry_pre
        self.hidden_size = hidden_size
        self.sinkhorn_iters = sinkhorn_iters
        self.hc_eps = hc_eps
        self.rms_eps = rms_norm_eps
        self.norm = RMSNorm(config, f"{key}.norm", rms_norm_eps, unweighted = True,
                            out_dtype = torch.float)
        self.register_submodule(self.norm)
        self.fn = None
        self.fn_h = None
        self.base = None
        self.scale = None
        self.ws_cache = None

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.fn = stc.get_tensor(f"{self.key}_fn", device, no_defer = True, arena = False).float().contiguous()
        self.base = stc.get_tensor(f"{self.key}_base", device, no_defer = True, arena = False).float().contiguous()
        self.scale = stc.get_tensor(f"{self.key}_scale", device, no_defer = True, arena = False).float().contiguous()

    @override
    def unload(self):
        super().unload()
        self.fn = self.fn_h = self.base = self.scale = None
        self.ws_cache = None

    @override
    def get_tensors(self):
        return {
            f"{self.key}_fn": self.fn.contiguous(),
            f"{self.key}_base": self.base.contiguous(),
            f"{self.key}_scale": self.scale.contiguous(),
        }

    @override
    def weights_numel(self):
        h = self.hc_mult
        if not self.comb:
            return 2 * h * (h * self.hidden_size + 1) + 2
        return (2 * h + h * h) * (h * self.hidden_size + 1) + 3

    @override
    def optimizer_targets(self):
        return []

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        raise RuntimeError("HyperConnection is not a standalone module; use mix()")

    def _mix_identity(self, streams: torch.Tensor):
        """Comb-less mix: (post (b, s, H), None, collapsed (b, s, D) fp32)"""
        hc = self.hc_mult
        b, s, H, D = streams.shape
        if hc == 4 and streams.dtype == torch.float and D % 4 == 0 and streams.is_contiguous() \
                and self.post_scale == 2.0:
            # Fused pair of launches, as the comb form in _mix_unfused (same workspace policy)
            R = b * s
            dev = streams.device
            # Decode row counts reuse the views of the shared static workspaces from the last call
            ws_key = (R, D) if R <= g_tensor_cache.SCRATCH_STATIC_ROWS else None
            if ws_key is not None and self.ws_cache is not None and self.ws_cache[0] == ws_key:
                partials, post, collapsed = self.ws_cache[1]
            else:
                chunks = ext.hc_mix_num_chunks(R, H * D)
                def ws(numel, dtype, tag):
                    return g_tensor_cache.get_scratch(dev, numel, dtype, tag, R)
                partials = ws(R * chunks * (2 * H + 1), torch.float, "hc_mix_partials").view(R, chunks, 2 * H + 1)
                post = ws(R * H, torch.float, "hc_post").view(R, H)
                collapsed = ws(R * D, torch.float, "hc_coll").view(R, D)
                self.ws_cache = (ws_key, (partials, post, collapsed)) if ws_key is not None else None
            if R <= 32:
                if self.fn_h is None:
                    self.fn_h = self.fn.half()
                fn = self.fn_h
            else:
                fn = self.fn
            ext.hc_mix_nocomb(streams.view(R, H, D), fn, self.base, self.scale, self.rms_eps, self.hc_eps,
                              self.post_eps, partials, post, collapsed)
            return post.view(b, s, H), None, collapsed.view(b, s, D)
        flat = streams.flatten(2)
        inv = torch.rsqrt(flat.square().mean(dim = -1, keepdim = True) + self.rms_eps)
        mix = F.linear(flat, self.fn) * inv
        pre = torch.sigmoid(mix[..., :hc] * self.scale[0] + self.base[:hc]) + self.hc_eps
        post = self.post_scale * torch.sigmoid(mix[..., hc:] * self.scale[1] + self.base[hc:]) + self.post_eps
        collapsed = torch.matmul(pre.unsqueeze(-2), streams).squeeze(-2)
        return post, None, collapsed

    def mix(self, streams: torch.Tensor, params: dict):
        """streams (b, s, H, D) fp32 -> (post (b,s,H), comb (b,s,H,H), collapsed (b,s,D)).
        Fused ext path (2 kernel launches, see benchmarks/hc_mix/) returns collapsed as HALF
        (both block consumers cast it immediately); the torch fallback keeps fp32."""
        post, comb, y, _ = self.mix_norm(streams, params, None)
        return post, comb, y

    def _fold_norm_ok(self, norm, D: int) -> bool:
        from .rmsnorm import RMSNorm
        return isinstance(norm, RMSNorm) and not norm.span_heads and norm.groups == 1 and D // 4 <= 1024 \
            and (norm.weight is None or (norm.weight.dtype in (torch.half, torch.bfloat16) and norm.weight.numel() == D))

    def mix_norm(self, streams: torch.Tensor, params: dict, norm, pending = None):
        """mix() followed by norm (the block's RMSNorm on the collapsed output, half out), returning (post,
        comb, y, normed): y is the normed output when the norm could be folded into the mix (normed True),
        otherwise the collapsed output for the caller to normalize. A deferred apply_ on these streams, from
        params["hc_pending"] or handed over as `pending` (EXL3_PF_HC_FUSE), is consumed here; any other
        pending apply is flushed first.
        Decode rows (R <= 32) fold through hc_mix_fused when EXL3_HC_FOLD applies (_hc_fold); otherwise
        Kyojin's paths: the prefill apply+mix_norm fusion for a handed-over pending apply, then the one-pass
        hc_mix_norm (EXL3_FUSE_HC_NORM), then the unfused mix"""
        hc = self.hc_mult
        b, s, H, D = streams.shape
        if not self.comb:
            hc_flush(params)
            post, comb, y = self._mix_identity(streams)
            return post, comb, y, False
        if pending is None:
            pending = params.pop("hc_pending", None)
        else:
            hc_flush(params)
        if pending is not None and pending[0] is not streams:
            _apply_pending(pending)
            pending = None
        R = b * s
        if _hc_fold and hc == 4 and R <= _HC_FOLD_MAX_R and streams.dtype == torch.float and D % 4 == 0 \
                and streams.is_contiguous() and hasattr(ext, "hc_mix_fused") and _hc_mix_supported(streams.device) \
                and (pending is None or pending[3] is not None) and not self.carry_pre:
            fold_norm = norm is not None and self._fold_norm_ok(norm, D)
            if pending is not None or fold_norm:
                chunks = ext.hc_mix_num_chunks(R, H * D)
                M1 = 2 * H + H * H + 1
                dev = streams.device
                partials = g_tensor_cache.get_bucketed(dev, R * chunks * M1, torch.float, "hc_mix_partials").view(R, chunks, M1)
                post = g_tensor_cache.get_bucketed(dev, R * H, torch.float, "hc_post").view(R, H)
                comb = g_tensor_cache.get_bucketed(dev, R * H * H, torch.float, "hc_comb").view(R, H, H)
                collapsed = g_tensor_cache.get_bucketed(dev, R * D, torch.half, "hc_coll").view(R, D)
                normed = g_tensor_cache.get_bucketed(dev, R * D, torch.half, "hc_normed").view(R, D) if fold_norm else None
                if self.fn_h is None:
                    self.fn_h = self.fn.half()
                pend = pending
                py, ppost, pcomb = (pend[1].view(R, D), pend[2].view(R, H), pend[3].view(R, H, H)) if pend else (None, None, None)
                ext.hc_mix_fused(
                    streams.view(R, H, D), py, ppost, pcomb, self.fn_h, self.base, self.scale,
                    self.rms_eps, self.hc_eps, self.sinkhorn_iters, partials, post, comb, collapsed,
                    norm.weight if fold_norm else None, normed,
                    norm.rms_norm_eps if fold_norm else 0.0,
                    norm.constant_bias if fold_norm else 0.0,
                    norm.constant_scale if fold_norm else 1.0,
                )
                if fold_norm:
                    if norm.key in params.get("export_state_norm_keys", ()):
                        states = params.get("export_states")
                        if states is None:
                            states = params["export_states"] = []
                        states.append(normed.half())
                    return post.view(b, s, H), comb.view(b, s, H, H), normed.view(b, s, D), True
                return post.view(b, s, H), comb.view(b, s, H, H), collapsed.view(b, s, D), False
        if pending is not None:
            fused = self._pf_apply_mix_norm(streams, params, norm, pending) if norm is not None and not self.carry_pre else None
            if fused is not None:
                return *fused, True
            _apply_pending(pending)
        if norm is not None and not self.carry_pre:
            fused = self._mix_norm(streams, params, norm)
            if fused is not None:
                return *fused, True
        post, comb, y = self._mix_unfused(streams, params)
        if self.carry_pre and "quant_preserve" in params:
            # Conversion: the next module's passes start from what this one published
            params["quant_preserve"]["hc_pre"] = params["hc_pre"]
        return post, comb, y, False

    @staticmethod
    def pf_can_defer(x: torch.Tensor, y: torch.Tensor, post: torch.Tensor, comb: torch.Tensor,
                     params: dict) -> bool:
        """EXL3_PF_HC_FUSE (default off, read per call): prefill rows may defer this site's
        residual apply into the next site's mix_norm (ext.hc_pf_apply_mix_norm: the stream
        stack is written once and re-read once instead of twice). True only when the
        in-place ext.hc_apply could also run, so a consumer that cannot fuse flushes with
        flush_pending(). Requires the fused kernel's single-chunk regime (R > 256)."""
        if os.environ.get("EXL3_PF_HC_FUSE", "0") == "0" or not hasattr(ext, "hc_pf_apply_mix_norm"):
            return False
        if "quant_preserve" in params or "capture" in params:
            return False
        if post is None or comb is None:  # GatedResidual-style sites (Qwen) carry no post/comb
            return False
        b, s, H, D = x.shape
        return (b * s > 256 and b * s <= 65536 and H == 4 and D % 4 == 0
                and x.dtype == torch.float and x.is_contiguous()
                and y.dtype in (torch.float, torch.half) and y.is_contiguous() and y.numel() == b * s * D
                and post.dtype == torch.float and post.is_contiguous()
                and comb.dtype == torch.float and comb.is_contiguous() and _hc_mix_supported(x.device))

    @staticmethod
    def flush_pending(x: torch.Tensor, pending) -> torch.Tensor:
        """Run a deferred residual apply (see pf_can_defer) in place on x."""
        if pending[0] is not x:
            raise RuntimeError("EXL3_PF_HC_FUSE: deferred hc apply reached a different stream tensor")
        _apply_pending(pending)
        return x

    def _pf_apply_mix_norm(self, streams: torch.Tensor, params: dict, norm, pending):
        """Fused site-A apply + this site's mix_norm_1pass (bit-identical to the pair)."""
        px, ya, post_a, comb_a = pending
        if px is not streams or not hasattr(ext, "hc_pf_apply_mix_norm"):
            return None
        if not _FUSE_HC_NORM or not isinstance(norm, RMSNorm) or norm.span_heads or norm.groups != 1 \
                or norm.key in params.get("export_state_norm_keys", ()):
            return None
        b, s, H, D = streams.shape
        w = None if norm.unweighted else norm.weight
        if w is not None and not (w.dtype in (torch.half, torch.bfloat16) and w.numel() == D and w.is_contiguous()):
            return None
        if not (self.hc_mult == 4 and H == 4 and streams.dtype == torch.float and D % 4 == 0
                and D <= 8192 and streams.is_contiguous() and _hc_mix_supported(streams.device)):
            return None
        R = b * s
        if R <= 256 or R > 65536:   # = HC_MAX_TICKETS (hc_mix.cu)
            return None
        if ext.hc_mix_num_chunks(R, H * D) != 1:
            return None
        if ya.numel() != R * D:
            return None
        M1 = 2 * H + H * H + 1
        dev = streams.device
        # Same fn choice as _mix_norm: prefill rows read the fp16 copy when enabled.
        if R <= 32 or os.environ.get("EXL3_HC_FN_HALF_PF", "0") != "0":
            if self.fn_h is None:
                self.fn_h = self.fn.half()
            fn = self.fn_h
        else:
            fn = self.fn
        partials = torch.empty((R, 1, M1), dtype = torch.float, device = dev)
        post = torch.empty((R, H), dtype = torch.float, device = dev)
        comb = torch.empty((R, H * H), dtype = torch.float, device = dev).view(R, H, H)
        y = _hc_y_out(b, s, D, dev, params)
        ext.hc_pf_apply_mix_norm(streams.view(R, H, D), ya.contiguous().view(R, D),
                                 post_a.contiguous().view(R, H), comb_a.contiguous().view(R, H, H),
                                 fn, self.base, self.scale, self.rms_eps, self.hc_eps,
                                 self.sinkhorn_iters, partials, post, comb, y.view(R, D), w,
                                 norm.rms_norm_eps, norm.constant_bias, norm.constant_scale)
        return post.view(b, s, H), comb.view(b, s, H, H), y

    def _mix_norm(self, streams: torch.Tensor, params: dict, norm):
        """mix() followed by norm.forward(collapsed.half(), out_dtype = half), fused. Returns
        (post, comb, normed half (b, s, D)), or None when the fused kernel does not apply."""
        if not _FUSE_HC_NORM or not hasattr(ext, "hc_mix_norm") or not isinstance(norm, RMSNorm):
            return None
        if norm.span_heads or norm.groups != 1 or norm.key in params.get("export_state_norm_keys", ()) \
                or "quant_preserve" in params or "capture" in params:
            return None
        b, s, H, D = streams.shape
        w = None if norm.unweighted else norm.weight
        if w is not None and not (w.dtype in (torch.half, torch.bfloat16) and w.numel() == D and w.is_contiguous()):
            return None
        if not (self.hc_mult == 4 and H == 4 and streams.dtype == torch.float and D % 4 == 0 and D <= 8192
                and streams.is_contiguous() and _hc_mix_supported(streams.device)):
            return None
        R = b * s
        chunks = ext.hc_mix_num_chunks(R, H * D)
        M1 = 2 * H + H * H + 1
        dev = streams.device
        def ws(numel, dtype, tag):
            if R <= 32:
                return g_tensor_cache.get_bucketed(dev, numel, dtype, tag)
            return torch.empty((numel,), dtype = dtype, device = dev)
        partials = ws(R * chunks * M1, torch.float, "hc_mix_partials").view(R, chunks, M1)
        post = ws(R * H, torch.float, "hc_post").view(R, H)
        comb = ws(R * H * H, torch.float, "hc_comb").view(R, H, H)
        # EXL3_HC_FN_HALF_PF=1 (default off, read per call for in-process A/B): prefill rows also
        # read the fp16 fn copy decode uses. fp32 fn (2.4 MB) spills L2 on gfx1151; fp16 fits.
        if R <= 32 or os.environ.get("EXL3_HC_FN_HALF_PF", "0") != "0":
            if self.fn_h is None:
                self.fn_h = self.fn.half()
            fn = self.fn_h
        else:
            fn = self.fn
        y = _hc_y_out(b, s, D, dev, params)
        ext.hc_mix_norm(streams.view(R, H, D), fn, self.base, self.scale, self.rms_eps, self.hc_eps,
                        self.sinkhorn_iters, partials, post, comb, y.view(R, D), w,
                        norm.rms_norm_eps, norm.constant_bias, norm.constant_scale)
        return post.view(b, s, H), comb.view(b, s, H, H), y

    def _mix_unfused(self, streams: torch.Tensor, params: dict):
        hc = self.hc_mult
        b, s, H, D = streams.shape
        if hasattr(ext, "hc_mix_num_chunks") and hasattr(ext, "hc_mix") \
                and _hc_mix_supported(streams.device) \
                and hc == 4 and streams.dtype == torch.float and D % 4 == 0 \
                and streams.is_contiguous():
            R = b * s
            st = streams.view(R, H, D)
            chunks = ext.hc_mix_num_chunks(R, H * D)
            M1 = 2 * H + H * H + 1
            dev = streams.device
            # Decode-class row counts take the static workspaces (allocation latency matters and
            # the graphed callers rely on them); prefill chunks allocate per call so the static
            # cache holds only small buffers
            def ws(numel, dtype, tag):
                return g_tensor_cache.get_scratch(dev, numel, dtype, tag, R)
            partials = ws(R * chunks * M1, torch.float, "hc_mix_partials").view(R, chunks, M1)
            post = ws(R * H, torch.float, "hc_post").view(R, H)
            comb = ws(R * H * H, torch.float, "hc_comb").view(R, H, H)
            # The collapse stays fp32 on the carry path: the residual streams can carry values past the
            # fp16 range at a few positions (massive activations), and the block normalizes from here
            collapsed = ws(R * D, torch.float if self.carry_pre else torch.half, "hc_coll").view(R, D)
            # Small R (decode): fn in fp16 -- the (M, H * D) matrix is the partials kernel's
            # dominant traffic and the kernel dots it in fp32 either way
            if R <= 32 or os.environ.get("EXL3_HC_FN_HALF_PF", "0") != "0":
                if self.fn_h is None:
                    self.fn_h = self.fn.half()
                fn = self.fn_h
            else:
                fn = self.fn
            if self.carry_pre:
                # The kernel collapses with the previous site's pre weights (stream 0 at the first site)
                # and hands this site's own on. Conversion keeps what it publishes per row, so it gets a
                # fresh tensor rather than the per-site static
                prev = params.get("hc_pre")
                pre_in = to_device(prev, dev).reshape(R, H).contiguous() if prev is not None else None
                if "capture" in params or "quant_preserve" in params:
                    pre_out = torch.empty((R, H), dtype = torch.float, device = dev)
                else:
                    pre_out = g_tensor_cache.get_scratch(dev, R * H, torch.float, f"hc_pre:{self.key}", R).view(R, H)
                ext.hc_mix_carry(st, fn, self.base, self.scale, self.rms_eps, self.hc_eps,
                                 self.sinkhorn_iters, partials, post, comb, collapsed, pre_in, pre_out)
                params["hc_pre"] = pre_out.view(b, s, H)
                return post.view(b, s, H), comb.view(b, s, H, H), collapsed.view(b, s, D)
            ext.hc_mix(st, fn, self.base, self.scale, self.rms_eps, self.hc_eps,
                       self.sinkhorn_iters, partials, post, comb, collapsed)
            return post.view(b, s, H), comb.view(b, s, H, H), collapsed.view(b, s, D)
        flat = self.norm.forward(streams.flatten(2), params)
        mix = F.linear(flat, self.fn)
        pre_w, post_w, comb_w = mix.split([hc, hc, hc * hc], dim = -1)
        pre_b, post_b, comb_b = self.base.split([hc, hc, hc * hc])
        pre_s, post_s, comb_s = self.scale.unbind(0)

        pre = torch.sigmoid(pre_w * pre_s + pre_b) + self.hc_eps
        post = 2.0 * torch.sigmoid(post_w * post_s + post_b)
        comb = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_s + comb_b.view(hc, hc)
        comb = torch.softmax(comb, dim = -1) + self.hc_eps
        comb = comb / (comb.sum(dim = -2, keepdim = True) + self.hc_eps)
        for _ in range(self.sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim = -1, keepdim = True) + self.hc_eps)
            comb = comb / (comb.sum(dim = -2, keepdim = True) + self.hc_eps)
        collapsed = self._carry(streams, pre, params) if self.carry_pre else (pre.unsqueeze(-1) * streams).sum(dim = 2)
        return post, comb, collapsed

    def _carry(self, streams: torch.Tensor, pre: torch.Tensor, params: dict):
        """Collapse with the previous site's pre weights (stream 0 at the first site) and publish
        this site's for the next"""
        prev, params["hc_pre"] = params.get("hc_pre"), pre
        if prev is None:
            return streams[:, :, 0]
        return torch.matmul(to_device(prev, streams.device).unsqueeze(-2), streams).squeeze(-2)

    def apply_(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        params: dict
    ):
        """Residual update for one sublayer site: x <- post ⊗ y + combᵀ x. Fused ext path
        updates x IN PLACE (each output column depends only on the same column of the H
        stream rows); the torch fallback allocates. Conversion must NOT run the in-place
        path: the capture and advance passes forward the SAME stored input states twice."""
        b, s, H, D = x.shape
        converting = "quant_preserve" in params or "capture" in params
        hc_flush(params)
        if comb is None:
            # Identity form: every stream takes post[h] * y
            if H == 4 and x.dtype == torch.float and x.is_contiguous() and D % 4 == 0 \
                    and y.dtype in (torch.float, torch.half) and y.is_contiguous() \
                    and post.dtype == torch.float and post.is_contiguous():
                if converting:
                    x = x.clone()
                ext.hc_apply(x.view(b * s, H, D), y.view(b * s, D), post.view(b * s, H), None, None, None)
                return x
            return post.unsqueeze(-1) * y.float().unsqueeze(-2) + x
        if hasattr(ext, "hc_apply") and _hc_mix_supported(x.device) \
                and H == 4 and x.dtype == torch.float and x.is_contiguous() and D % 4 == 0 \
                and y.dtype in (torch.float, torch.half) and y.is_contiguous() \
                and post.dtype == torch.float and post.is_contiguous() and comb.is_contiguous():
            R = b * s
            if converting:
                # The stored input state stays as it is: the fused update runs on a copy (one stream-sized
                # allocation, against the three full-width fp32 temporaries of the torch expression below)
                x = x.clone()
            else:
                # ROCm, decode rows: hand the update to the next site's mix (mix_norm), which runs it inside its
                # partials kernel. Not while states are exported or under TP, where other readers see the streams
                if _hc_fold and R <= _HC_FOLD_MAX_R and not params.get("export_state_layers") and "backend" not in params:
                    params["hc_pending"] = (x, y, post, comb)
                    return x
            ext.hc_apply(x.view(R, H, D), y.view(R, D), post.view(R, H), comb.view(R, H, H), None, None)
            return x
        return post.unsqueeze(-1) * y.float().unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), x) ###

    def tp_export(self, plan, producer):
        # Streams are replicated across TP workers (like the residual), so plain replication
        return {
            "cls": HyperConnection,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
                "hidden_size": self.hidden_size,
                "sinkhorn_iters": self.sinkhorn_iters,
                "hc_eps": self.hc_eps,
                "rms_norm_eps": self.rms_eps,
                "carry_pre": self.carry_pre,
                "comb": self.comb,
                "post_scale": self.post_scale,
                "post_eps": self.post_eps,
            },
            "fn": producer.send(self.fn),
            "base": producer.send(self.base),
            "scale": producer.send(self.scale),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = HyperConnection(config = None, **exported["kwargs"])
        module.fn = consumer.recv(exported["fn"], cuda = True)
        module.base = consumer.recv(exported["base"], cuda = True)
        module.scale = consumer.recv(exported["scale"], cuda = True)
        module.device = local_context["device"]
        return module


_GR_PF_MODE = os.environ.get("EXL3_GR_PF_FUSE", "1")  # 1 = norm + gate (default), 2 = norm only, 3 = gate only, 0 = torch
_GR_PF_FUSE = _GR_PF_MODE != "0"
_gr_hip_mod = []


def _gr_hip():
    # hand-written HIP WMMA gated-residual GEMMs (modules/gr_fn/gr_mix_hip.py), opt-in with EXL3_GR_HIP=1; None on failure
    if not _gr_hip_mod:
        try:
            from exllamav3.modules.gr_fn import gr_mix_hip
            _gr_hip_mod.append(gr_mix_hip)
        except Exception as e:
            print(f" ! EXL3_GR_HIP unavailable: {e}")
            _gr_hip_mod.append(None)
    return _gr_hip_mod[0]


class GatedResidual(Module):
    """
    Qwen4Exp-style gated residual: the low-rank, elementwise cousin of mHC. The residual is the
    same (bsz, seq, hc_mult, hidden) fp32 stream stack, but mixing is per-channel instead of a
    stream-mixing matrix: per-stream grouped RMSNorm (zero-init weight, applied as 1 + w), a
    low-rank sigmoid gate over the normed stack picks what each stream contributes to the
    elementwise MEAN that feeds the sublayer, and the sublayer output is injected back into the
    raw streams with a per-stream scalar 2*sigmoid gate. No Sinkhorn, no combine matrix.

    Site form (use_combine = True): TransformerBlock calls mix() / apply_() like HyperConnection,
    with comb = None. Final-mixer form (use_combine = False, HF hyper_connection_mixer): a
    standalone module whose forward() collapses the stack.

    Three compute paths: small R (decode) runs the fused ext.gr_mix pair (per-stream partial
    dots on the unnormalized streams + a finalize that derives the low-rank gate inline); large
    R (prefill) runs the tiled ext.gr_mix_tiled kernels (hc_mix_tiled.cu: int8 tensor-core
    tiles over the row stack with exact integer accumulation and a fixed fp32 combination, so
    replicated TP ranks of any sm_80+ architecture produce identical streams and any
    replicated decision downstream agrees — the tiled int8 kernels need cp.async and
    mma.m16n8k32 s8, both sm_80+, so pre-Ampere devices take the cuBLAS path below
    (device-dependent, but uniform within a single-arch fleet),
    or, where the shape does not fit that kernel or EXL3_GR_MIX_TILED=0, half cuBLAS GEMMs +
    a few elementwise ops. apply_() is ext.hc_apply without a comb (x[h] += post[h] * y),
    shared with mHC. _mix_ref() keeps the fp32 torch reference the parity tests compare
    against.

    One resident table set serves both kernel paths: the fp16 projection (proj_h, unfolded) and
    the repacked up table. The tiled path derives its int8 hi/lo tables from them per call (a
    deterministic per-row split, so the tables are the same bytes every call), and the decode
    kernel takes the norm weight on the stream side instead of folded into the table: apply_()
    of the preceding site writes the next site's weighted stream copy while the updated streams
    are in its registers (link_sites wires the successors), handed over through params; a mix
    that finds no copy for itself (first site after the stream expansion, a PLE layer or device
    boundary in between, MTP drafts) lets the kernel apply the weight in its inner loop.

    Tensors: {key}.hc_norm.weight, {key}.input_mix_weight_down.weight,
    {key}.input_mix_weight_up.weight and, for the site form, {key}.block_inject_weight.weight.
    """

    # Rows at or below this take the fused small-R mixer; 0 forces the prefill path for every row count.
    # EXL3_HC_FUSED_MAX_R overrides at import. Default 8 (beyond this the tiled int8 path is cheaper, flat ~37 us
    # on a PRO 6000 vs 53 us fused at 16 rows), 32 with Kyojin's int8 fused mixer (ROCm, EXL3_HIP_GR_MIX_Q8)
    FUSED_MAX_R = int(os.environ.get("EXL3_HC_FUSED_MAX_R", "32" if _GR_MIX_Q8 else "8"))
    # hc_mix kernels launch dim3(n_chunks, R): grid.y = R is limited to 65535 by HIP/CUDA, so one forward of 65536+ rows fails at its first mix launch
    MAX_FORWARD_ROWS = 65535
    # small-R fused mixer weight format. None = the load-time default (int8 when use_q8, else fp16); "fp16" runs the
    # fused fp16 kernels, "q8" the int8 ones, "q8g" the group-scaled int8 ones (needs EXL3_GR_KEEP_ALL=1 at load so that
    # every format is resident). Class attribute so a harness can flip it between passes in one load.
    MIX_MODE = os.environ.get("EXL3_GR_MIX_MODE") or None
    GS_ON = True        # with EXL3_GR_GS=2 (both formats resident) False selects the per-row int8 weights
    DECODE_FOLD_MAX_R = 2       # decode row counts where folding hc_apply into gr_mix beats the separate launch

    def __init__(
        self,
        config: Config | None,
        key: str,
        hc_mult: int,
        hidden_size: int,
        rms_norm_eps: float,
        use_combine: bool = True,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult
        self.hidden_size = hidden_size
        self.rms_eps = rms_norm_eps
        self.use_combine = use_combine
        self.out_dtype = out_dtype
        self.norm_w_raw = None
        self.norm_w = None          # (hc_mult, hidden) fp32, includes the + 1.0 (reference path)
        self.w_h = None             # (hc_mult * hidden) half, includes the + 1.0
        self.down_h = None          # (rank, hc_mult * hidden) half
        self.up_h = None            # (hc_mult * hidden, rank) half, checkpoint orientation
        self.upx_h = None           # (hc_mult, hidden / 4, rank, 4) half (fused-kernel layout)
        self.inject_h = None        # (hc_mult, hc_mult * hidden) half (site form)
        self.proj_h = None          # cat(down, inject) half, zero-padded to a multiple of 64
                                    # rows for the tiled path (other paths use [:proj_m])
        self.proj_m = 0             # rows of proj_h in use: rank (+ hc_mult in the site form)
        self.rank = 0
        self.tiled = False          # prefill mixes take the tiled deterministic kernel
        self.next_site = None       # GatedResidual whose mix follows this site's apply_ (link_sites)
        self.use_q8 = False         # int8 fused-path weights (ROCm), see _prepare
        self.fn_q8 = self.fn_scale = self.upx_q8 = self.up_scale = None
        self.fn_g8 = self.fn_gs = self.upx_g8 = self.up_gs = None     # group-scaled int8 set (EXL3_GR_GS=2)
        self._ws_cache = None       # cached decode-class workspace views from g_tensor_cache
        self._xw_cache = None       # cached decode-class weighted stream view from g_tensor_cache

    @override
    def load(self, device: torch.device, keep_source_weights: bool = False, **kwargs):
        """keep_source_weights: keep the fp16 projection tables after the kernel-layout copies
        are built. Conversion needs them (get_tensors exports the original weights); inference
        does not, and they are a third copy of 1.3 GB on Qwen3.8-class models."""
        super().load(device, **kwargs)
        stc = self.config.stc
        self.norm_w_raw = stc.get_tensor(f"{self.key}.hc_norm.weight", device, no_defer = True)
        # Sources only: _prepare copies them into the kernel layouts, so keep them out of the
        # loader's slab blocks or the dead copies stay resident
        down = stc.get_tensor(f"{self.key}.input_mix_weight_down.weight", device, no_defer = True, arena = False)
        up = stc.get_tensor(f"{self.key}.input_mix_weight_up.weight", device, no_defer = True, arena = False)
        inject = stc.get_tensor(f"{self.key}.block_inject_weight.weight", device,
                                no_defer = True, arena = False) if self.use_combine else None
        self._prepare(down, up, inject, keep_source_weights)

    def _prepare(self, down, up, inject, keep_source_weights: bool = False):
        # Derived buffers are deduplicated: down/inject live as views of proj_h, up is kept in
        # its checkpoint orientation (the GEMM path transposes by view) only while the sources
        # are wanted, and the fused decode kernel reads the repacked copy
        dev = down.device
        H, Dh = self.hc_mult, self.hidden_size
        self.norm_w = (self.norm_w_raw.float() + 1.0).view(H, Dh).contiguous()
        self.w_h = self.norm_w.flatten().half().contiguous()
        self.rank = down.shape[0]
        M = self.rank + (0 if inject is None else inject.shape[0])
        Mpad = -(-M // 64) * 64
        self.proj_m = M
        self.proj_h = torch.zeros((Mpad, H * Dh), dtype = torch.half, device = dev)
        self.proj_h[: self.rank].copy_(down)
        if inject is None:
            self.inject_h = None
        else:
            self.proj_h[self.rank : M].copy_(inject)
            self.inject_h = self.proj_h[self.rank : M]
        self.down_h = self.proj_h[: self.rank]
        # Tiled kernel constraints (hc_mix_tiled.cu): H = 4, D a multiple of 128, rank of 64,
        # at most 512 padded proj rows. Its int8 tensor-core path takes the projection tables
        # pre-quantized per row (14-bit fixed point split into two int8 slices, det_quant_weight)
        # (the TP loader stages modules on the CPU in the parent process; workers rebuild them
        # on their devices, so the int8 tables are only prepared for CUDA-resident copies)
        # The tiled int8 kernels use cp.async and mma.m16n8k32 s8 — sm_80+
        # instructions — so on CUDA the path is Ampere+ only (ROCm runs it on RDNA's int8
        # WMMA, rocm/det_gemm_rocm.cuh); elsewhere the cuBLAS fallback serves the projection.
        self.tiled = _gr_mix_tiled_enable and H == 4 and Dh % 128 == 0 and self.rank % 64 == 0 \
            and Mpad <= 512 and ext.HAS_GR_MIX_TILED and dev.type == "cuda" \
            and torch.cuda.get_device_capability(dev)[0] >= 8
        self.up_h = up.half().contiguous()          # (H * D, rank), checkpoint orientation
        self.use_q8 = _GR_MIX_Q8 and hasattr(ext, "gr_mix_q8") and dev.type == "cuda"
        if self.use_q8:
            # Symmetric per-row int8 over the norm-folded table: fn row j (the dot product's output) and up
            # output column h*D+d both get one scale, applied once per result inside the kernel. The fold
            # intermediate goes through a reused scratch (per-site transient churn splinters the allocator)
            tmp = g_tensor_cache.get_bucketed(dev, M * H * Dh, torch.float, "gr_prep_tmp").view(M, H * Dh)
            tmp.copy_(self.proj_h[:M])
            tmp *= self.w_h.float()
            sc = tmp.abs().amax(dim = 1).clamp_min_(1e-12) / 127.0
            self.fn_q8 = torch.round(tmp / sc[:, None]).clamp_(-127, 127).to(torch.int8).contiguous()
            self.fn_scale = sc.contiguous()
            up32 = self.up_h.float()
            usc = up32.abs().amax(dim = 1).clamp_min_(1e-12) / 127.0
            upq = torch.round(up32 / usc[:, None]).clamp_(-127, 127).to(torch.int8)
            self.fn_q8, upq = apply_q8_sidecar(self.key, self.fn_q8, upq)
            self.upx_q8 = upq.view(H, Dh // 4, 4, self.rank).permute(0, 1, 3, 2).contiguous()
            self.up_scale = usc.contiguous()
            self.fn_g8 = self.fn_gs = self.upx_g8 = self.up_gs = None
            if _GR_GS != "0" and Dh % GS_FN == 0:
                gq = group_quant(tmp, up32, H, Dh, self.rank)
                gfq, gupx = apply_gs_sidecar(self.key, gq[0], gq[2], H, Dh, self.rank)
                gq = (gfq, gq[1], gupx, gq[3])
                if _GR_GS == "2":
                    self.fn_g8, self.fn_gs, self.upx_g8, self.up_gs = gq
                else:
                    self.fn_q8, self.fn_scale, self.upx_q8, self.up_scale = gq
            # The fp16 fused kernel's repacked up is only resident on request; the tiled path reads up_h
            self.upx_h = self.up_h.view(H, Dh // 4, 4, self.rank).permute(0, 1, 3, 2).contiguous() \
                if _GR_KEEP_ALL else None
            del up32, upq
        else:
            # up repacked (H, D/4, rank, 4) so the fused kernel's rank loop reads lane-contiguous
            self.upx_h = self.up_h.view(H, Dh // 4, 4, self.rank) \
                .permute(0, 1, 3, 2).contiguous()
        # Kyojin's prefill paths (int8 mixer, EXL3_GR_HIP, EXL3_PF_GR_FUSE) read the checkpoint-layout up
        ky_pf = self.use_q8 or os.environ.get("EXL3_GR_HIP", "0") == "1" or os.environ.get("EXL3_PF_GR_FUSE", "0") == "1"
        if self.tiled and not keep_source_weights and not ky_pf and _hc_mix_supported(dev):
            # Every inference consumer reads proj_h directly or the repacked up (the tiled path
            # derives its int8 tables per call, _tiled_tables): release the checkpoint-layout up
            self.up_h = None

    @override
    def unload(self):
        super().unload()
        self.norm_w_raw = self.norm_w = self.w_h = None
        self.down_h = self.up_h = self.upx_h = self.inject_h = self.proj_h = None
        self.fn_q8 = self.fn_scale = self.upx_q8 = self.up_scale = None
        self.fn_g8 = self.fn_gs = self.upx_g8 = self.up_gs = None
        self._ws_cache = self._xw_cache = None

    def q8_set(self):
        """(fn codes, fn scales, up codes, up scales) of the active int8 format. Group scales when resident (mode 2) and GS_ON."""
        if self.fn_g8 is not None and self.GS_ON:
            return self.fn_g8, self.fn_gs, self.upx_g8, self.up_gs
        return self.fn_q8, self.fn_scale, self.upx_q8, self.up_scale

    def _fused_q8(self) -> bool:
        mode = self.MIX_MODE
        return self.use_q8 if mode is None else (mode == "q8")

    @override
    def get_tensors(self):
        self._require_source_weights("get_tensors")
        t = {
            f"{self.key}.hc_norm.weight": self.norm_w_raw.contiguous(),
            f"{self.key}.input_mix_weight_down.weight": self.down_h.contiguous(),
            f"{self.key}.input_mix_weight_up.weight": self.up_h.contiguous(),
        }
        if self.use_combine:
            t[f"{self.key}.block_inject_weight.weight"] = self.inject_h.contiguous()
        return t

    @override
    def weights_numel(self):
        n = self.hc_mult * self.hidden_size
        return n + 2 * self.rank * n + (self.hc_mult * n if self.use_combine else 0)

    @override
    def optimizer_targets(self):
        return []

    def _require_source_weights(self, what):
        assert self.up_h is not None, \
            f"GatedResidual {self.key}: {what} needs the fp16 source weights, released after load " \
            f"(load with keep_source_weights = True, as conversion does)"

    def _mix_ref(self, streams: torch.Tensor):
        """fp32 torch reference of the mix (the parity tests' ground truth): returns
        (post (b, s, H) or None, mixed (b, s, D)), both fp32."""
        self._require_source_weights("the reference path")
        x = streams.float()
        normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + self.rms_eps) * self.norm_w
        flat = normed.flatten(-2)
        t = F.silu(F.linear(flat, self.down_h.float()) / self.hc_mult)
        w = torch.sigmoid(F.linear(t, self.up_h.float()))
        mixed = (w.unflatten(-1, (self.hc_mult, self.hidden_size)) * normed).mean(dim = -2)
        post = 2.0 * torch.sigmoid(F.linear(flat, self.inject_h.float()) / self.hc_mult) \
            if self.use_combine else None
        return post, mixed

    @staticmethod
    def link_sites(modules: list):
        """Wire each site's successor for the weighted-copy handoff (apply_ -> next mix), from
        the model's module list in forward order: the two sites of a block, the mlp site to the
        next block's attn site, the last to the final mixer. Any other module between two sites
        (PLE layers add into the streams in place) breaks the chain, so that site's successor
        falls back to the in-kernel weighting."""
        prev = None
        for m in modules:
            attn_hc, mlp_hc = getattr(m, "attn_hc", None), getattr(m, "mlp_hc", None)
            if isinstance(m, GatedResidual):
                sites = [m]
            elif isinstance(attn_hc, GatedResidual) or isinstance(mlp_hc, GatedResidual):
                sites = [hc for hc in (attn_hc, mlp_hc) if isinstance(hc, GatedResidual)]
            else:
                if prev is not None:
                    prev.next_site = None
                prev = None
                continue
            for site in sites:
                if prev is not None:
                    prev.next_site = site
                prev = site
        if prev is not None:
            prev.next_site = None

    def _weighted_copy(self, s3: torch.Tensor, params: dict | None):
        """The weighted stream copy the previous site's apply_ left for this mix, or None. The
        entry is consumed either way (a mix without its copy would otherwise leave a stale one
        behind) and only honored for the same stream tensor on the same device."""
        if params is None:
            return None
        ent = params.pop("gr_weighted", None)
        if ent is None or ent[0] is not self or ent[1] != s3.data_ptr():
            return None
        xw = ent[2]
        if xw.device != s3.device or xw.shape != s3.shape:
            return None
        return xw

    def _tiled_tables(self, ws):
        """Per-call int8 hi/lo tables (+ per-row fp32 scales) for the tiled kernel, derived from
        the resident fp16 tables: det_quant_weight is a deterministic per-row split, so the
        bytes match a stored copy. up goes back to its checkpoint orientation first."""
        H, Dh = self.hc_mult, self.hidden_size
        Mpad = self.proj_h.shape[0]
        proj_i8 = ws((2, Mpad, H * Dh), torch.int8)
        proj_sb = ws((Mpad,), torch.float)
        ext.det_quant_weight(self.proj_h, proj_i8, proj_sb)
        if self.up_h is not None:
            up = self.up_h
        else:
            up = ws((H * Dh, self.rank), torch.half).view(H, Dh // 4, 4, self.rank)
            up.copy_(self.upx_h.permute(0, 1, 3, 2))
            up = up.view(H * Dh, self.rank)
        up_i8 = ws((2, H * Dh, self.rank), torch.int8)
        up_sb = ws((H * Dh,), torch.float)
        ext.det_quant_weight(up, up_i8, up_sb)
        return proj_i8, proj_sb, up_i8, up_sb

    def _use_fast_mix(self, params: dict | None) -> bool:
        """Non-TP prefill fast path (fp16 Tensor-Core Triton kernels); TP keeps the deterministic
        int8 gr_mix_tiled path so replicated routing stays bit-identical across GPUs."""
        # ROCm serves prefill mixes from the HIP kernels (EXL3_GR_HIP / EXL3_GR_PF_FUSE) instead
        return _gr_mix_fast_enable and not (ROCM and _GR_PF_FUSE) and self.tiled and (params is None or "backend" not in params)

    def _mix(self, streams: torch.Tensor, cached: bool = True, params: dict | None = None,
             pad_ok: bool = False, pending = None):
        """streams (b, s, H, D) fp32 -> (post (R, H) fp32 or None, mixed (R, D) half).
        cached: small-R outputs may come from the per-device static workspaces (see below);
        callers that hold the result across another mix on the device pass False.
        pending: the previous site's deferred apply (EXL3_PF_GR_FUSE, see gr_can_defer), run inside
        the prefill norm pass. pad_ok: the consumer accepts a row-padded mixed (EXL3_GR_HIP path)."""
        H, Dh = self.hc_mult, self.hidden_size
        R = streams.shape[0] * streams.shape[1]
        if R > self.MAX_FORWARD_ROWS:
            raise ValueError(f"hyperconnection mixer: a forward of {R} rows exceeds the kernel grid limit of {self.MAX_FORWARD_ROWS} rows; use a prefill chunk of at most {self.MAX_FORWARD_ROWS} rows")
        s3 = streams.reshape(R, H, Dh)
        if s3.dtype != torch.float:
            s3 = s3.float()          # MTP sample_from_state passes the half draft stack
        if not s3.is_contiguous():
            s3 = s3.contiguous()
        dev = s3.device
        xw = self._weighted_copy(s3, params)
        has_gr_mix = hasattr(ext, "gr_mix")
        native_mix = has_gr_mix and _hc_mix_supported(dev)
        if not has_gr_mix or (R <= self.FUSED_MAX_R and not native_mix):
            assert pending is None
            post, mixed = self._mix_ref(s3.view(1, R, H, Dh))
            return (post.view(R, H) if post is not None else None), mixed.view(R, Dh).half()

        fuse = _GR_PF_FUSE and dev.type == "cuda" and torch.version.hip is not None
        gr_hip_ok = (R > 32 and os.environ.get("EXL3_GR_HIP", "0") == "1" and fuse and self.use_combine and H == 4
                     and self.proj_m == 324 and self.proj_h.shape[1] == 10240
                     and self.up_h is not None and tuple(self.up_h.shape) == (10240, 320)
                     and self.proj_h.dtype == torch.half and self.up_h.dtype == torch.half
                     and self.proj_h.is_contiguous() and self.up_h.is_contiguous())

        pend = params.get("hc_pending") if params is not None else None
        if R > self.FUSED_MAX_R and self._use_fast_mix(params):
            from .gated_residual_triton import gr_mix_triton
            y_prev = post_prev = None
            can_fold = (
                pend is not None and pend[3] is None
                and pend[0].data_ptr() == s3.data_ptr()
                and pend[0].device == dev and pend[0].shape == streams.shape
            )
            if can_fold:
                y_prev, post_prev = pend[1], pend[2]
            elif pend is not None:
                hc_flush(params)
            try:
                post, mixed = gr_mix_triton(
                    s3, self.w_h, self.proj_h, self.upx_h,
                    self.rms_eps, self.rank, self.proj_m, self.use_combine,
                    y_prev = y_prev, post_prev = post_prev,
                )
                if can_fold:
                    params.pop("hc_pending", None)
                return post, mixed
            except NoFittingConfig:
                if can_fold:
                    hc_flush(params)

        if R <= self.FUSED_MAX_R:
            # Decode/MTP-class row counts (the fused path's whole domain) take bucketed
            # workspaces from the per-device static cache, shared by every GatedResidual site
            # on the device: a site's outputs are consumed (block input, apply_) before the
            # next site mixes on the same stream, so one set per device suffices. Cache the
            # sliced views per site (invalidated on cache drop/replacement) to avoid ~380
            # g_tensor_cache string-key lookups per decode token. Two tiny post slots ping-pong
            # so a folded post_prev from the previous site never aliases this site's post out.
            y_prev = post_prev = None
            if pend is not None:
                can_fold = (
                    not ROCM and _gr_mix_fast_enable
                    and R <= self.DECODE_FOLD_MAX_R
                    and self.rank > 0 and self.rank % 2 == 0
                    and xw is None and pend[3] is None
                    and pend[0].data_ptr() == s3.data_ptr()
                    and pend[0].device == dev and pend[0].shape == streams.shape
                )
                if can_fold:
                    y_prev, post_prev = pend[1], pend[2]
                    params.pop("hc_pending", None)
                else:
                    hc_flush(params)
            M = self.proj_m + 1
            if cached:
                ws_key = (g_tensor_cache.gen, id(g_tensor_cache.cache), R, Dh, M, self.use_combine, dev)
                wc = self._ws_cache
                if wc is not None and wc[0] == ws_key:
                    dots, post0, post1, mixed = wc[1]
                else:
                    dots = g_tensor_cache.get_bucketed(dev, R * M * H, torch.float, "gr_mix_dots").view(R, M, H)
                    if self.use_combine:
                        post0 = g_tensor_cache.get_bucketed(dev, R * H, torch.float, "gr_mix_post").view(R, H)
                        post1 = g_tensor_cache.get_bucketed(dev, R * H, torch.float, "gr_mix_post_b").view(R, H)
                    else:
                        post0 = post1 = None
                    mixed = g_tensor_cache.get_bucketed(dev, R * Dh, torch.half, "gr_mix_mixed").view(R, Dh)
                    self._ws_cache = (ws_key, (dots, post0, post1, mixed))
                if post0 is None:
                    post = None
                elif post_prev is not None and post0.data_ptr() == post_prev.data_ptr():
                    post = post1
                else:
                    post = post0
            else:
                dots = torch.empty((R, M, H), dtype = torch.float, device = dev)
                post = torch.empty((R, H), dtype = torch.float, device = dev) if self.use_combine else None
                mixed = torch.empty((R, Dh), dtype = torch.half, device = dev)
            if self._fused_q8():
                fq, fsc, uq, usc = self.q8_set()
                ext.gr_mix_q8(s3, fq, fsc, uq, usc, self.w_h, self.rms_eps, dots, post, mixed)
            else:
                ext.gr_mix(s3, xw, self.proj_h[: self.proj_m], self.upx_h, self.w_h, self.rms_eps, dots, post, mixed,
                           y_prev, post_prev)
        elif self.tiled and pending is None and not gr_hip_ok:
            if pend is not None:
                hc_flush(params)
            # Prefill-shaped workspaces are per-call (pow2-rounded so the caching allocator
            # reuses segments across chunk sizes), never statics
            def ws(shape, dtype):
                numel = math.prod(shape)
                buf = torch.empty((1 << (numel - 1).bit_length(),), dtype = dtype, device = dev)
                return buf[: numel].view(shape)
            Mpad = self.proj_h.shape[0]
            proj_i8, proj_sb, up_i8, up_sb = self._tiled_tables(ws)
            S = ext.gr_mix_tiled_slices(R, Dh, Mpad)
            Rpad = -(-R // 64) * 64
            post = ws((R, H), torch.float) if self.use_combine else None
            mixed = ws((R, Dh), torch.half)
            ext.gr_mix_tiled(
                s3, self.w_h, proj_i8, proj_sb, up_i8, up_sb, self.rms_eps, self.proj_m,
                ws((S, Rpad, Mpad), torch.float), ws((S, Rpad), torch.float), ws((R, H), torch.float),
                ws((2, R, self.rank), torch.int8), ws((R, self.rank // 64), torch.float), post, mixed
            )
        else:
            if pend is not None:
                hc_flush(params)
            self._require_source_weights("the cuBLAS path")
            proj = self.proj_h[: self.proj_m]
            post = torch.empty((R, H), dtype = torch.float, device = dev) \
                if self.use_combine else None
            # gr_g1 reads normed rows of H * Dh fp16 = 20480 B, a pitch the GEMM-style tile loads read at a fraction of
            # the rate; with the hand kernels (gr_g1, gr_g2s) and gr_norm all taking a token pitch, normed is a (R, H*Dh + 64) buffer.
            # Same values, bit-exact. EXL3_OPROJ_PAD=0 turns it off.
            xp = H * Dh
            if (gr_hip_ok and _GR_PF_MODE in ("1", "2") and R >= _PAD_MIN_ROWS and _gr_hip() is not None
                    and os.environ.get("EXL3_OPROJ_PAD", "1") != "0"):
                xp = _pad_pitch_for(H * Dh)
            if xp != H * Dh:
                nbuf = torch.empty((R, xp), dtype = torch.half, device = dev)
                if pending is not None:
                    # EXL3_PF_GR_FUSE: the previous site's residual apply, folded into this norm pass (padded pitch)
                    assert pending[0] is streams and s3.data_ptr() == streams.data_ptr()
                    from .gated_delta_net_fn.gr_pf import gr_apply_norm
                    gr_apply_norm(s3.view(R * H, Dh), pending[1].view(R, Dh), pending[2].view(R * H), self.w_h, nbuf,
                                  self.rms_eps, H, y_pitch = xp)
                else:
                    from .gated_delta_net_fn.gr_pf import gr_norm
                    gr_norm(s3.view(R * H, Dh), self.w_h, nbuf, self.rms_eps, H, xp)
                normed = nbuf[:, : H * Dh]
            else:
                normed = torch.empty((R * H, Dh), dtype = torch.half, device = dev)
                if pending is not None:
                    assert pending[0] is streams and fuse and _GR_PF_MODE in ("1", "2") and s3.data_ptr() == streams.data_ptr()
                    from .gated_delta_net_fn.gr_pf import gr_apply_norm
                    gr_apply_norm(s3.view(R * H, Dh), pending[1].view(R, Dh), pending[2].view(R * H), self.w_h, normed,
                                  self.rms_eps, H)
                elif fuse and _GR_PF_MODE in ("1", "2"):
                    from .gated_delta_net_fn.gr_pf import gr_norm
                    gr_norm(s3.view(R * H, Dh), self.w_h, normed, self.rms_eps, H)
                else:
                    ext.rms_norm(s3.view(R * H, Dh), self.w_h, normed,
                                 self.rms_eps, 0.0, 1.0, False, False, H)
            if gr_hip_ok:
                gr_hip = _gr_hip()
                if gr_hip is not None:
                    t = torch.empty((R, self.rank), dtype = torch.half, device = dev)
                    gr_hip.gr_g1(normed.view(R, H * Dh), proj, t, post)
                    # the block input feeds qkv / z / q|gate; at a 5120 B row pitch their GEMMs read it ~7 % slower
                    # than at a padded pitch. gr_g2s writes mixed at row pitch Dh + 64 when the consumer accepts a padded view
                    # (pad_ok, set by the transformer for the attention site only). EXL3_OPROJ_PAD=0 turns it off.
                    pitch = _pad_pitch_for(Dh) if (pad_ok and R >= _PAD_MIN_ROWS and os.environ.get("EXL3_OPROJ_PAD", "1") != "0") else Dh
                    if pitch != Dh:
                        mixed = torch.empty((R, pitch), dtype = torch.half, device = dev)[:, :Dh]
                    else:
                        mixed = torch.empty((R, Dh), dtype = torch.half, device = dev)
                    gr_hip.gr_g2s(t, self.up_h, normed, mixed)
                    return post, mixed
            assert xp == H * Dh
            dm = torch.matmul(normed.view(R, H * Dh), proj.t())            # (R, rank [+ H])
            t = F.silu(dm[:, : self.rank] / H)
            if self.use_combine:
                post.copy_(2.0 * torch.sigmoid(dm[:, self.rank :].float() / H))
            g = torch.matmul(t, self.up_h.t())                             # (R, H * Dh)
            if fuse and _GR_PF_MODE in ("1", "3") and g.dtype == torch.half and g.is_contiguous():
                from .gated_delta_net_fn.gr_pf import gr_gate
                mixed = torch.empty((R, Dh), dtype = torch.half, device = dev)
                gr_gate(g, normed, mixed, H)
            else:
                mixed = (torch.sigmoid(g.float()).view(R, H, Dh)
                         * normed.float().view(R, H, Dh)).mean(dim = -2).half()
        return post, mixed

    def gr_can_defer(self, x: torch.Tensor, y: torch.Tensor, post: torch.Tensor, params: dict) -> bool:
        """EXL3_PF_GR_FUSE (default off, read per call): the next GatedResidual site may run this site's
        residual apply inside its norm pass (gr_pf.gr_apply_norm). Only the prefill-size Triton norm path
        takes a pending apply; anything else flushes it with HyperConnection.flush_pending."""
        if os.environ.get("EXL3_PF_GR_FUSE", "0") != "1" or not _GR_PF_FUSE or _GR_PF_MODE not in ("1", "2"):
            return False
        if "quant_preserve" in params or "capture" in params or not self.use_combine or post is None:
            return False
        if not hasattr(ext, "gr_mix") or not _hc_mix_supported(x.device) or torch.version.hip is None \
                or self.up_h is None:
            return False
        if x.dim() != 4 or x.shape[2] != self.hc_mult or x.shape[3] != self.hidden_size:
            return False
        R = x.shape[0] * x.shape[1]
        return (R > self.FUSED_MAX_R and x.dtype == torch.float and x.is_contiguous()
                and y.dtype in (torch.half, torch.float) and y.is_contiguous() and y.numel() == R * self.hidden_size
                and post.dtype == torch.float and post.is_contiguous() and post.numel() == R * self.hc_mult)

    def mix(self, streams: torch.Tensor, params: dict, pending = None):
        """(b, s, H, D) fp32 -> (inject gates (b, s, H) fp32, None, collapsed (b, s, D) half)."""
        b, s = streams.shape[:2]
        if pending is not None and not (self.gr_can_defer(streams, pending[1], pending[2], params)
                                        and pending[0] is streams):
            HyperConnection.flush_pending(streams, pending)
            pending = None
        post, mixed = self._mix(streams, params = params, pending = pending,
                                # attention site only (hc_pad_ok True): the MLP site ("mlp") feeds the router and
                                # expert tiers, which read the block input as contiguous rows
                                pad_ok = params.get("hc_pad_ok") is True and "capture" not in params
                                and "quant_preserve" not in params and "ovr" not in params and "reconstruct" not in params)
        return post.view(b, s, self.hc_mult), None, mixed.view(b, s, self.hidden_size)

    def mix_norm(self, streams: torch.Tensor, params: dict, norm, pending = None):
        """HyperConnection.mix_norm interface: the norm is never folded here (normed False)"""
        post, comb, y = self.mix(streams, params, pending)
        return post, comb, y, False

    def apply_(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor | None,
        params: dict
    ):
        """Residual update for one sublayer site, in place: x <- x + post (x) y (comb unused).
        Conversion must NOT run the in-place path: the capture and advance passes forward the
        SAME stored input states twice (mHC apply_ has the same guard)."""
        if "hc_pending" in params:
            hc_flush(params)
        b, s, H, D = x.shape
        if not hasattr(ext, "hc_apply") or "quant_preserve" in params or "capture" in params \
                or not _hc_mix_supported(x.device) or H != 4 or D % 4 != 0 \
                or x.dtype != torch.float or not x.is_contiguous() \
                or y.dtype not in (torch.half, torch.float) or not y.is_contiguous() \
                or post.dtype != torch.float or not post.is_contiguous():
            return x + post.unsqueeze(-1) * y.float().unsqueeze(-2)
        R = b * s
        y2 = y.reshape(R, self.hidden_size)
        x3 = x.view(R, self.hc_mult, self.hidden_size)
        nxt = self.next_site
        # Non-TP prefill (Triton) and non-TP CUDA decode (R <= DECODE_FOLD_MAX_R): defer the
        # residual update into the next linked GatedResidual site's mix so hc_apply is fused
        # (no separate launch or xw copy). Any non-GatedResidual reader, device boundary, or MTP
        # state tap flushes params["hc_pending"] via hc_flush().
        can_defer_prefill = (
            R > self.FUSED_MAX_R
            and nxt is not None and nxt.w_h is not None and nxt.w_h.device == x.device
            and nxt._use_fast_mix(params)
        )
        can_defer_decode = (
            not ROCM and _gr_mix_fast_enable
            and R <= self.DECODE_FOLD_MAX_R
            and nxt is not None and nxt.w_h is not None and nxt.w_h.device == x.device
            and nxt.rank > 0 and nxt.rank % 2 == 0
            and "backend" not in params
        )
        if (
            (can_defer_prefill or can_defer_decode)
            and not params.get("export_state_layers")
            and x.is_contiguous() and x.dtype == torch.float
        ):
            params["hc_pending"] = (x, y2.contiguous(), post.reshape(R, self.hc_mult).contiguous(), None)
            return x
        # Decode-class rows: also emit the successor's weighted stream copy for its fused mix
        # (the prefill path applies the weight itself). Same static bucket for every site on
        # the device: the copy is consumed by the very next mix on the stream.
        xw = None
        if nxt is not None and R <= nxt.FUSED_MAX_R and not nxt._fused_q8() and nxt.w_h is not None \
                and nxt.w_h.device == x.device:
            xw_key = (g_tensor_cache.gen, id(g_tensor_cache.cache), R, self.hc_mult, self.hidden_size, x.device)
            xc = self._xw_cache
            if xc is not None and xc[0] == xw_key:
                xw = xc[1]
            else:
                xw = g_tensor_cache.get_bucketed(x.device, x3.numel(), torch.float, "gr_apply_xw").view(x3.shape)
                self._xw_cache = (xw_key, xw)
        ext.hc_apply(
            x3,
            y2.contiguous(),
            post.reshape(R, self.hc_mult).contiguous(),
            None,
            nxt.w_h if xw is not None else None,
            xw,
        )
        if xw is not None:
            params["gr_weighted"] = (nxt, x3.data_ptr(), xw)
        return x

    @override
    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        if "hc_pending" in params and x.device != self.device:
            hc_flush(params)
        return super().prepare_for_device(x, params)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        """Final-mixer form only: collapse the stream stack."""
        assert not self.use_combine, "site-form GatedResidual is consumed via mix()/apply_()"
        hc_flush(params)
        # MTP trunk tap: models without a final norm export the PRE-collapse stream stack here
        # (flattened), the analog of the RMSNorm export hook
        if self.key in params.get("export_state_norm_keys", ()):
            hc_flush(params)
            states = params.get("export_states")
            if states is None:
                states = params["export_states"] = []
            states.append(x.flatten(-2).half())
        b, s = x.shape[:2]
        # Conversion passes hold this output while other modules run; give them fresh tensors
        _, mixed = self._mix(x, cached = "capture" not in params and "quant_preserve" not in params, params = params)
        mixed = mixed.view(b, s, self.hidden_size)
        dt = out_dtype or self.out_dtype
        return mixed if dt is None else mixed.to(dt)

    def tp_export(self, plan, producer):
        # Streams are replicated across TP workers (like the residual), so plain replication
        # The parent loads on the CPU (no kernel tables built there), so the sources are present
        self._require_source_weights("tp_export")
        return {
            "cls": GatedResidual,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
                "hidden_size": self.hidden_size,
                "rms_norm_eps": self.rms_eps,
                "use_combine": self.use_combine,
                "out_dtype": self.out_dtype,
            },
            "norm_w_raw": producer.send(self.norm_w_raw),
            "down": producer.send(self.down_h),
            "up": producer.send(self.up_h),
            "inject": producer.send(self.inject_h) if self.use_combine else None,
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = GatedResidual(config = None, **exported["kwargs"])
        module.norm_w_raw = consumer.recv(exported["norm_w_raw"], cuda = True)
        down = consumer.recv(exported["down"], cuda = True)
        up = consumer.recv(exported["up"], cuda = True)
        inject = consumer.recv(exported["inject"], cuda = True) if module.use_combine else None
        module._prepare(down, up, inject)
        module.device = local_context["device"]
        return module


class HyperHead(Module):
    """Final mHC stream collapse before the model norm. Top-level raw tensors {key}_fn etc.
    mean = True (GLM5.3): parameterless unweighted mean over the streams, no tensors."""

    def __init__(self, config: Config, key: str, hc_mult: int, rms_norm_eps: float, hc_eps: float,
                 mean: bool = False, carry_pre: bool = False):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult
        self.rms_eps = rms_norm_eps
        self.hc_eps = hc_eps
        # carry_pre (V4.1): collapse with the last site's pre weights, no tensors of its own (as mean)
        self.mean = mean or carry_pre
        self.carry_pre = carry_pre
        self.norm = RMSNorm(config, f"{key}.norm", rms_norm_eps, unweighted = True,
                            out_dtype = torch.float)
        self.register_submodule(self.norm)
        self.fn = None
        self.fn_h = None
        self.base = None
        self.scale = None

    def _tensor_names(self):
        return [f"{self.key}_fn", f"{self.key}_base", f"{self.key}_scale"]

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        if self.mean:
            return
        stc = self.config.stc
        self.fn = stc.get_tensor(f"{self.key}_fn", device, no_defer = True, arena = False).float().contiguous()
        self.base = stc.get_tensor(f"{self.key}_base", device, no_defer = True, arena = False).float().contiguous()
        self.scale = stc.get_tensor(f"{self.key}_scale", device, no_defer = True, arena = False).float().contiguous()

    @override
    def unload(self):
        super().unload()
        self.fn = self.fn_h = self.base = self.scale = None

    @override
    def get_tensors(self):
        if self.mean:
            return {}
        return {
            f"{self.key}_fn": self.fn,
            f"{self.key}_base": self.base,
            f"{self.key}_scale": self.scale,
        }

    # The compile step enumerates a module's output tensors by "{key}." prefix; this module's
    # tensor names are underscore-joined at the top level (hc_head_fn etc.), so the prefix trie
    # never matches them and they would be silently dropped from the compiled shards
    @override
    def get_compile_sizes(self, stc):
        if self.mean:
            return []
        return [stc.get_tensor_size(k) for k in self._tensor_names()]

    @override
    def get_compile_tensors(self, stc):
        if self.mean:
            return {}
        return {k: stc.get_tensor(k, allow_bf16 = True) for k in self._tensor_names()}

    @override
    def optimizer_targets(self):
        return []

    def tp_export(self, plan, producer):
        # Stream collapse runs on the replicated stream stack: plain replication
        return {
            "cls": HyperHead,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
                "rms_norm_eps": self.rms_eps,
                "hc_eps": self.hc_eps,
                # GLM5.3: parameterless mean over the streams (fn/base/scale are None)
                "mean": self.mean,
                "carry_pre": self.carry_pre,
            },
            "fn": producer.send(self.fn),
            "base": producer.send(self.base),
            "scale": producer.send(self.scale),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = HyperHead(config = None, **exported["kwargs"])
        module.fn = consumer.recv(exported["fn"], cuda = True)
        module.base = consumer.recv(exported["base"], cuda = True)
        module.scale = consumer.recv(exported["scale"], cuda = True)
        module.device = local_context["device"]
        return module

    @override
    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        hc_flush(params)
        return super().prepare_for_device(x, params)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        hc_flush(params)
        if self.carry_pre:
            return torch.matmul(to_device(params["hc_pre"], x.device).unsqueeze(-2), x).squeeze(-2)
        if self.mean:
            # MTP tap (EXL3_MTP_PRENORM_H, default OFF): the reference feeds the MTP head the
            # mean-collapsed streams BEFORE model.norm, not the post-norm state. Keyed on the
            # head's own norm key so it rides the same export_state_norm_keys plumbing.
            if self.norm.key in params.get("export_state_norm_keys", ()):
                states = params.get("export_states")
                if states is None:
                    states = params["export_states"] = []
                states.append(x.mean(dim = 2).half())
            return x.mean(dim = 2)
        b, s, H, D = x.shape
        if hasattr(ext, "hc_mix_num_chunks") and hasattr(ext, "hc_head") \
                and _hc_mix_supported(x.device) \
                and H == 4 and x.dtype == torch.float and D % 4 == 0 and x.is_contiguous():
            R = b * s
            chunks = ext.hc_mix_num_chunks(R, H * D)
            # Decode-class row counts take the static workspaces (same rule as _mix); prefill
            # chunks allocate per call, or the collapsed rows alone would pin 64 MiB per device
            def ws(numel, tag):
                return g_tensor_cache.get_scratch(x.device, numel, torch.float, tag, R)
            partials = ws(R * chunks * (H + 1), "hc_head_partials").view(R, chunks, H + 1)
            collapsed = ws(R * D, "hc_head_coll").view(R, D)
            if R <= 32:
                if self.fn_h is None:
                    self.fn_h = self.fn.half()
                fn = self.fn_h
            else:
                fn = self.fn
            ext.hc_head(x.view(R, H, D), fn, self.base, self.scale,
                        self.rms_eps, self.hc_eps, partials, collapsed)
            return collapsed.view(b, s, D)
        flat = self.norm.forward(x.flatten(2), params)
        mixes = F.linear(flat, self.fn)
        pre = torch.sigmoid(mixes * self.scale + self.base) + self.hc_eps
        return (pre.unsqueeze(-1) * x).sum(dim = 2)
