#pragma once

#include <ATen/Tensor.h>

class Graph;

// Fused mHC HyperConnection mix / HyperHead collapse

bool hc_mix_supported(int device);
int hc_mix_num_chunks(int R, int row_len);

void hc_mix
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed
);

void hc_mix_set_onepass(int64_t on);

void hc_mix_norm
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor y,
    const c10::optional<at::Tensor>& w,
    double norm_eps,
    double constant_bias,
    double constant_scale
);
void hc_mix_nocomb
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    double post_eps,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor collapsed
);

void hc_mix_carry
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    const c10::optional<at::Tensor>& pre_in,
    at::Tensor pre_out
);

void hc_mix_fused
(
    at::Tensor x,
    const c10::optional<at::Tensor>& y,
    const c10::optional<at::Tensor>& post_a,
    const c10::optional<at::Tensor>& comb_a,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    const c10::optional<at::Tensor>& norm_w,
    const c10::optional<at::Tensor>& norm_y,
    double norm_eps,
    double norm_bias,
    double norm_scale
);

void hc_head
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    at::Tensor partials,
    at::Tensor collapsed
);

void hc_apply
(
    at::Tensor x,
    const at::Tensor& y,
    const at::Tensor& post,
    const c10::optional<at::Tensor>& comb,
    const c10::optional<at::Tensor>& wn,
    c10::optional<at::Tensor> xw
);

// Prefill apply+mix_norm fusion (EXL3_PF_HC_FUSE, default off)
void hc_pf_apply_mix_norm
(
    at::Tensor x,
    const at::Tensor& ya,
    const at::Tensor& post_a,
    const at::Tensor& comb_a,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor y,
    const c10::optional<at::Tensor>& w,
    double norm_eps,
    double constant_bias,
    double constant_scale
);

void gr_mix
(
    at::Tensor streams,
    const c10::optional<at::Tensor>& wstreams,
    const at::Tensor& fn,
    const at::Tensor& upt,
    const at::Tensor& w,
    double rms_eps,
    at::Tensor dots,
    c10::optional<at::Tensor> post,
    at::Tensor mixed,
    const c10::optional<at::Tensor>& y_prev = c10::nullopt,
    const c10::optional<at::Tensor>& post_prev = c10::nullopt
);

// Int8 variant (per-row fn scale, per-output-column up scale); see hc_mix.cu
void gr_mix_q8
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& fn_scale,
    const at::Tensor& upt,
    const at::Tensor& up_scale,
    const at::Tensor& w,
    double rms_eps,
    at::Tensor dots,
    c10::optional<at::Tensor> post,
    at::Tensor mixed,
    const c10::optional<at::Tensor>& y_prev = c10::nullopt,
    const c10::optional<at::Tensor>& post_prev = c10::nullopt
);

// Tiled deterministic GatedResidual mix for prefill row counts (hc_mix_tiled.cu)

int gr_mix_tiled_slices(int R, int D, int Mpad);

void gr_mix_tiled
(
    const at::Tensor& streams,
    const at::Tensor& w,
    const at::Tensor& proj_i8,
    const at::Tensor& proj_sb,
    const at::Tensor& up_i8,
    const at::Tensor& up_sb,
    double rms_eps,
    int M,
    at::Tensor dm_part,
    at::Tensor ss_part,
    at::Tensor rmr,
    at::Tensor t_i8,
    at::Tensor t_s,
    c10::optional<at::Tensor> post,
    at::Tensor mixed
);
