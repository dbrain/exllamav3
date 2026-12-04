#pragma once
// glue2 (variant bit 0x400000, EXL3_MOE_GLUE2=1): the HC dots phase of the split launches restructured for latency at 1 and 2 rows,
// arithmetic unchanged (byte-identical to ph_dots9). Rows are a template argument of separate kernels (the MAXR-sized activation array
// spilled 42 VGPRs whose reloads drained every in-flight weight load), a team's activations are loaded once per stream h instead of once
// per group, and the next group's int8 rows and group scales are issued before the current group's arithmetic (the scale loads were one
// dependent round trip each). At 3 and 4 rows the same kernel still spills and a wide launch's two windows lose to the one-kernel window
// loop, so the launcher keeps stage 0 there.
#if defined(USE_ROCM) || defined(__HIPCC__)
namespace mf9 {

template <class S, int RT>
__device__ __forceinline__ void ph_dots9b(const Params& p, Smem<S>& s, int vm, uint32_t& sink)
{
    MF_DIMS
    using namespace mf7;
    constexpr int D4 = DM::D4, NIT = (D4 / 2 + 127) / 128, NIT2 = (D4 + 127) / 128, MR1 = MR + 1;
    constexpr bool PF = RT <= 2;   // the next group's loads in flight during this group's arithmetic (registers allow it up to 2 rows)
    const int team = threadIdx.x >> 7, tid = threadIdx.x & 127, lane = tid & 31, warp = tid >> 5;
    const int NT = p.G * 4, tg = blockIdx.x * 4 + team;
    const int total = H * MR1;
    const int lo = dots_lo(total, NT, tg), hi = dots_lo(total, NT, tg + 1);
    float* scr = s.u.g.red;
    const bool gs = p.gs != 0;

    auto group_n = [&](int c0) { const int j = c0 % MR1; return j < MR ? min(min(DOTS_GRP, hi - c0), MR - j) : 1; };
    auto load_group = [&](int c0, int2 (&pk)[DOTS_GRP][NIT], float (&gsc)[DOTS_GRP][NIT])
    {
        const int h = c0 / MR1, j = c0 % MR1;
        if (j >= MR) return;
        const int n = group_n(c0);
        #pragma unroll
        for (int q = 0; q < DOTS_GRP; ++q)
            #pragma unroll
            for (int it = 0; it < NIT; ++it)
            {
                const int c = tid + 128 * it;
                const bool on = q < n && c < D4 / 2;
                pk[q][it] = on ? ((const int2*) (p.fn + fn_row<S>(j + q, h)))[c] : make_int2(0, 0);
                gsc[q][it] = (on && gs) ? p.fn_scale[fngs_idx<S>(j + q, h, c)] : 0.0f;
            }
    };

    float4 xs[NIT][2][RT];
    int xh = -1;
    bool touched = false;
    int2 pk[DOTS_GRP][NIT], pkn[DOTS_GRP][NIT];
    float gsc[DOTS_GRP][NIT], gsn[DOTS_GRP][NIT];
    if (lo < hi) load_group(lo, pk, gsc);
    int cur = lo;
    while (cur < hi)
    {
        const int h = cur / MR1, j = cur % MR1;
        const int m0 = cur - lo;
        const int n = group_n(cur);
        const int next = cur + n;
        if (PF && next < hi) load_group(next, pkn, gsn);
        if (j < MR)
        {
            if (h != xh)
            {
                #pragma unroll
                for (int it = 0; it < NIT; ++it)
                {
                    const int c = tid + 128 * it;
                    #pragma unroll
                    for (int r = 0; r < RT; ++r)
                    {
                        xs[it][0][r] = make_float4(0.f, 0.f, 0.f, 0.f); xs[it][1][r] = xs[it][0][r];
                        if (c < D4 / 2)
                        {
                            const float4* s4 = (const float4*) (p.xin + xin_row<S>(r, 0));
                            xs[it][0][r] = s4[(size_t) h * D4 + 2 * c]; xs[it][1][r] = s4[(size_t) h * D4 + 2 * c + 1];
                        }
                    }
                }
                xh = h;
            }
            if ((vm & V_TMID) && !touched) { touch_static<S>(p, vm, sink); touched = true; }
            float a[DOTS_GRP][RT];
            #pragma unroll
            for (int q = 0; q < DOTS_GRP; ++q)
                #pragma unroll
                for (int r = 0; r < RT; ++r) a[q][r] = 0.0f;
            #pragma unroll
            for (int it = 0; it < NIT; ++it)
            {
                const int c = tid + 128 * it;
                if (c < D4 / 2)
                {
                    #pragma unroll
                    for (int q = 0; q < DOTS_GRP; ++q)
                    {
                        if (q < n)
                        {
                            float w0, w1, w2, w3, w4, w5, w6, w7;
                            if (gs)
                            {
                                gs_unpack_s8x4((uint32_t) pk[q][it].x, gsc[q][it], w0, w1, w2, w3);
                                gs_unpack_s8x4((uint32_t) pk[q][it].y, gsc[q][it], w4, w5, w6, w7);
                            }
                            else
                            {
                                unpack_s8x4((uint32_t) pk[q][it].x, w0, w1, w2, w3);
                                unpack_s8x4((uint32_t) pk[q][it].y, w4, w5, w6, w7);
                            }
                            #pragma unroll
                            for (int r = 0; r < RT; ++r)
                            {
                                const float4 s0 = xs[it][0][r], s1 = xs[it][1][r];
                                float x = a[q][r];
                                x = fmaf(s0.x, w0, x); x = fmaf(s0.y, w1, x); x = fmaf(s0.z, w2, x); x = fmaf(s0.w, w3, x);
                                x = fmaf(s1.x, w4, x); x = fmaf(s1.y, w5, x); x = fmaf(s1.z, w6, x); x = fmaf(s1.w, w7, x);
                                a[q][r] = x;
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < DOTS_GRP; ++q)
                if (q < n)
                    #pragma unroll
                    for (int r = 0; r < RT; ++r)
                    {
                        float v = a[q][r];
                        for (int o = 16; o > 0; o >>= 1) v += __shfl_down(v, o, 32);
                        if (lane == 0) scr[dots_scratch(team, m0 + q, r, warp)] = v;
                    }
        }
        else
        {
            float4 sv[NIT2][RT];
            #pragma unroll
            for (int it = 0; it < NIT2; ++it)
            {
                const int c = tid + 128 * it;
                #pragma unroll
                for (int r = 0; r < RT; ++r)
                {
                    sv[it][r] = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (c < D4) sv[it][r] = ((const float4*) (p.xin + xin_row<S>(r, 0)))[(size_t) h * D4 + c];
                }
            }
            float a[RT];
            #pragma unroll
            for (int r = 0; r < RT; ++r) a[r] = 0.0f;
            #pragma unroll
            for (int it = 0; it < NIT2; ++it)
                if (tid + 128 * it < D4)
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) a[r] = fmaf(sv[it][r].x, sv[it][r].x, fmaf(sv[it][r].y, sv[it][r].y, fmaf(sv[it][r].z, sv[it][r].z, fmaf(sv[it][r].w, sv[it][r].w, a[r]))));
            #pragma unroll
            for (int r = 0; r < RT; ++r)
            {
                float v = a[r];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down(v, o, 32);
                if (lane == 0) scr[dots_scratch(team, m0, r, warp)] = v;
            }
        }
        if constexpr (PF)
        {
            #pragma unroll
            for (int q = 0; q < DOTS_GRP; ++q)
                #pragma unroll
                for (int it = 0; it < NIT; ++it) { pk[q][it] = pkn[q][it]; gsc[q][it] = gsn[q][it]; }
        }
        else if (next < hi) load_group(next, pk, gsc);
        cur = next;
    }
    if ((vm & V_TMID) && !touched) touch_static<S>(p, vm, sink);
    __syncthreads();
    const int R = RT;
    for (int idx = threadIdx.x; idx < 4 * DOTS_MAXIT * R; idx += THREADS)
    {
        const int tm = idx / (DOTS_MAXIT * R), rem = idx % (DOTS_MAXIT * R), m = rem / R, r = rem % R;
        const int tgx = blockIdx.x * 4 + tm;
        const int it = dots_lo(total, NT, tgx) + m;
        if (it >= dots_lo(total, NT, tgx + 1)) continue;
        const int hh = it / MR1, jj = it % MR1;
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) v += scr[dots_scratch(tm, m, r, w)];
        if (jj < MR && !p.gs) v *= p.fn_scale[jj];
        p.dots[dots_idx<S>(r, jj, hh)] = v;
    }
}

// Finalize at 1..4 rows. rmr and t depend on the row only, so the block computes them once (behind two barriers) instead of once per round
// behind three; after that each warp owns its column quads and runs its rounds without barriers. Per-element arithmetic and order as ph_finalize9.
template <class S, int RT, bool GS>
__device__ __forceinline__ void ph_fin9c(const Params& p, Smem<S>& s)
{
    MF_DIMS
    using namespace mf7;
    constexpr int CH = 32, NI = LR / 32, NTB = (LR * RT + THREADS - 1) / THREADS, D4 = D / 4;
    static_assert(LR % 32 == 0 && D % CH == 0 && H == 4, "finalize shape");
    const int team = threadIdx.x >> 8, tid = threadIdx.x & 255, lane = tid & 31, warp = tid >> 5;
    const int total = DM::FIN_CHUNKS, stride = p.G * 2;
    float* t_s = s.u.h.t[0];
    float* rmr_s = s.u.h.rmr[0];
    const float inv_h = 1.0f / (float) H;

    auto load_up = [&](int cidx, uint32_t (&u)[H][NI])
    {
        const int c = cidx * (CH / 4) + warp;
        #pragma unroll
        for (int h = 0; h < H; ++h)
            #pragma unroll
            for (int i = 0; i < NI; ++i) u[h][i] = *(const uint32_t*) (p.upt + upt_u32<S>(h, c, lane + 32 * i) * 4);
    };

    float dsum = 0.0f;
    float4 dd[NTB];
    if (threadIdx.x < H * RT) { const int r = threadIdx.x / H, h = threadIdx.x % H; dsum = p.dots[dots_idx<S>(r, MR, h)]; }
    #pragma unroll
    for (int q = 0; q < NTB; ++q)
    {
        const int idx = threadIdx.x + THREADS * q;
        dd[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (idx < LR * RT) { const int r = idx / LR, ii = idx % LR; dd[q] = *(const float4*) (p.dots + dots_idx<S>(r, 0, 0) + (size_t) ii * H); }
    }
    int cidx = blockIdx.x * 2 + team;
    if (threadIdx.x < H * RT) rmr_s[threadIdx.x] = rsqrtf(dsum / (float) D + p.rms_eps);
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < NTB; ++q)
    {
        const int idx = threadIdx.x + THREADS * q;
        if (idx < LR * RT)
        {
            const int r = idx / LR, ii = idx % LR;
            float v = 0.0f;
            v = fmaf(rmr_s[r * 4 + 0], dd[q].x, v); v = fmaf(rmr_s[r * 4 + 1], dd[q].y, v); v = fmaf(rmr_s[r * 4 + 2], dd[q].z, v); v = fmaf(rmr_s[r * 4 + 3], dd[q].w, v);
            v *= inv_h;
            t_s[r * LR + ii] = v * sigmoidf_(v);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < H)
    {
        #pragma unroll
        for (int r = 0; r < RT; ++r)
        {
            const float* dr = p.dots + dots_idx<S>(r, 0, 0);
            float v = 0.0f;
            #pragma unroll
            for (int h = 0; h < H; ++h) v = fmaf(rmr_s[r * 4 + h], dr[(size_t) (LR + threadIdx.x) * H + h], v);
            p.post[(size_t) r * H + threadIdx.x] = 2.0f * sigmoidf_(v * inv_h);
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (; cidx < total; cidx += stride)
    {
        const int c = cidx * (CH / 4) + warp;
        uint32_t up[H][NI];
        load_up(cidx, up);
        float4 g[RT][H];
        #pragma unroll
        for (int r = 0; r < RT; ++r)
            #pragma unroll
            for (int h = 0; h < H; ++h) g[r][h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 gsc[H];
        #pragma unroll
        for (int i = 0; i < NI; ++i)
        {
            const int ii = lane + 32 * i;
            float ti[RT];
            #pragma unroll
            for (int r = 0; r < RT; ++r) ti[r] = t_s[r * LR + ii];
            if (GS && (i & 1) == 0)
            {
                #pragma unroll
                for (int h = 0; h < H; ++h) gsc[h] = *(const float4*) (p.up_scale + upgs_idx<S>(h, c, ii));
            }
            #pragma unroll
            for (int h = 0; h < H; ++h)
            {
                float u0, u1, u2, u3;
                unpack_s8x4(up[h][i], u0, u1, u2, u3);
                if (GS) { u0 = gs_dq(u0, gsc[h].x); u1 = gs_dq(u1, gsc[h].y); u2 = gs_dq(u2, gsc[h].z); u3 = gs_dq(u3, gsc[h].w); }
                #pragma unroll
                for (int r = 0; r < RT; ++r)
                {
                    g[r][h].x = fmaf(ti[r], u0, g[r][h].x); g[r][h].y = fmaf(ti[r], u1, g[r][h].y);
                    g[r][h].z = fmaf(ti[r], u2, g[r][h].z); g[r][h].w = fmaf(ti[r], u3, g[r][h].w);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RT; ++r)
            #pragma unroll
            for (int h = 0; h < H; ++h)
                for (int o = 16; o > 0; o >>= 1)
                {
                    g[r][h].x += __shfl_xor(g[r][h].x, o, 32); g[r][h].y += __shfl_xor(g[r][h].y, o, 32);
                    g[r][h].z += __shfl_xor(g[r][h].z, o, 32); g[r][h].w += __shfl_xor(g[r][h].w, o, 32);
                }
        if (lane == 0)
        {
            #pragma unroll
            for (int r = 0; r < RT; ++r)
            {
                const float4* s4 = (const float4*) (p.xin + xin_row<S>(r, 0));
                float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int h = 0; h < H; ++h)
                {
                    const float4 sc = GS ? make_float4(1.0f, 1.0f, 1.0f, 1.0f) : *(const float4*) (p.up_scale + upsc_idx<S>(h, c));
                    float4 sv = s4[(size_t) h * D4 + c];
                    half4 wq = *(const half4*) (p.w + upsc_idx<S>(h, c));
                    float coef = rmr_s[r * 4 + h] * inv_h;
                    o.x = fmaf(sigmoidf_(g[r][h].x * sc.x) * coef * __low2float(wq.x),  sv.x, o.x);
                    o.y = fmaf(sigmoidf_(g[r][h].y * sc.y) * coef * __high2float(wq.x), sv.y, o.y);
                    o.z = fmaf(sigmoidf_(g[r][h].z * sc.z) * coef * __low2float(wq.y),  sv.z, o.z);
                    o.w = fmaf(sigmoidf_(g[r][h].w * sc.w) * coef * __high2float(wq.y), sv.w, o.w);
                }
                half2* out2 = (half2*) (p.mixed + mixed_row<S>(r));
                out2[c * 2] = __floats2half2_rn(o.x, o.y);
                out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
            }
        }
    }
}

// the gs and per-row scale paths as separate instantiations: one kernel holding both (a runtime branch) spills 26-82 VGPRs at the 192 cap
template <class S, int RT>
__device__ __forceinline__ void ph_fin9b(const Params& p, Smem<S>& s)
{
    if (p.gs) ph_fin9c<S, RT, true>(p, s);
    else ph_fin9c<S, RT, false>(p, s);
}

// Router at 1..4 rows. A wave's router rows are issued before the mixed rows are staged into LDS (they do not depend on them), and the shared
// gate logit runs on its own extra block (blockIdx.x == p.G) instead of after block G-1's last wave's experts. Arithmetic and order as ph_router9.
template <class S, int RT>
__device__ __forceinline__ void ph_router9b(const Params& p, Smem<S>& s)
{
    MF_DIMS
    using namespace mf7;
    constexpr int NIT = D / 64, NE = 2;
    static_assert(D % 64 == 0, "router7 shape");
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int step = NE * 16 * p.G;
    half* mx = s.u.g.A;
    const bool sgl_block = blockIdx.x == p.G;
    int eb = wave * p.G + blockIdx.x;
    uint32_t g[NE][NIT];
    auto load = [&](int eb)
    {
        #pragma unroll
        for (int k = 0; k < NE; ++k)
        {
            const int e = eb + k * 16 * p.G;
            const uint32_t* g2 = (const uint32_t*) (p.router + router_row<S>(e < NEXP ? e : eb));
            #pragma unroll
            for (int i = 0; i < NIT; ++i) g[k][i] = g2[lane + 32 * i];
        }
    };
    if (!sgl_block && eb < NEXP) load(eb);
    for (int i = threadIdx.x; i < RT * D / 8; i += THREADS) ((uint4*) mx)[i] = ((const uint4*) p.mixed)[i];
    __syncthreads();
    if (sgl_block)
    {
        if (wave != 0) return;
        constexpr int NT3 = (D + 1023) / 1024;
        #pragma unroll 1
        for (int r = 0; r < RT; ++r)
        {
            float pt[32];
            #pragma unroll
            for (int j = 0; j < 32; ++j)
            {
                float a = 0.0f;
                #pragma unroll
                for (int t = 0; t < NT3; ++t)
                {
                    const int i = lane + 32 * j + 1024 * t;
                    if (i < D) a = fmaf(__half2float(p.sgate_w[i]), __half2float(mx[(size_t) r * D + i]), a);
                }
                pt[j] = a;
            }
            #pragma unroll
            for (int w = 16; w >= 1; w >>= 1)
            {
                #pragma unroll
                for (int j = 0; j < w; ++j) pt[j] += pt[j + w];
            }
            const float v = wave_sum_down(pt[0]);
            if (lane == 0) p.sgl[r] = v;
        }
        return;
    }
    for (bool first = true; eb < NEXP; eb += step, first = false)
    {
        if (!first) load(eb);
        #pragma unroll
        for (int k = 0; k < NE; ++k)
        {
            const int e = eb + k * 16 * p.G;
            if (e < NEXP)
            {
                #pragma unroll 1
                for (int r = 0; r < RT; ++r)
                {
                    const half2* h2 = (const half2*) (mx + (size_t) r * D);
                    float sum = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < NIT; ++i)
                    {
                        const half2 gg = __builtin_bit_cast(half2, g[k][i]);
                        const half2 hh = h2[lane + 32 * i];
                        sum = fmaf(__half2float(__low2half(hh)), __half2float(__low2half(gg)), sum);
                        sum = fmaf(__half2float(__high2half(hh)), __half2float(__high2half(gg)), sum);
                    }
                    const float v = wave_sum_down(sum);
                    if (lane == 0) p.scores[scores_idx<S>(r, e)] = __float2half_rn(v);
                }
            }
        }
    }
}

}  // namespace mf9
#endif
