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

}  // namespace mf9
#endif
