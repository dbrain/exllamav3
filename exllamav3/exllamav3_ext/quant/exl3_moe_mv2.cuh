#pragma once
// mv2: gate/up and down of the split launches as small-block streaming grids (variant bit 0x200000, EXL3_MOE_MV2=1).
// The 16 persistent blocks of stages 3 / 4 walk contiguous tile ranges with block-wide barriers and activation staging between segment pairs,
// so the memory stream stalls while a block stages; here every block owns WPB tiles of ONE segment, stages that segment's activation once,
// and the hardware scheduler streams the whole tile list. Per-tile arithmetic is mf7_tile's and the activation prep is ph_gateup9 / ph_down9's
// (same code, same order): outputs are byte-identical to the stage 3 / 4 kernels.
#include "exl3_moe_fused9_inl.cuh"

#if defined(USE_ROCM) || defined(__HIPCC__)
namespace mf9 {
namespace mv2 {
constexpr int WPB = 4;   // waves per block; TPW (tiles per wave, a template argument) trades the per-block prep against the tail of long blocks

// the activation rows live in dynamic LDS sized by the launch's rows (min(R, MAXR) x K halves): at R = 1 a block needs 5 KB, not 20 KB
extern __shared__ __align__(16) half dyn_a[];
template <class S>
struct Sm
{
    static constexpr int TR = TRows<S>::v, TA = TR * S::TOPK;
    float red[WPB * 4 * 16 * 4];
    int sel[TA];
    half wt[TA];
    int sorted_e[TA], sorted_a[TA], tok[TA], gstart[TA + 2], head[TA];
    int urows[TA + (TR > MAXR ? 2 : 1)];
    int ngroups;
};

template <class S, class SM>
__device__ __forceinline__ void units(const Params& p, SM& s)
{
    if (threadIdx.x < p.R * S::TOPK)
    {
        s.sel[threadIdx.x] = p.seldbg[threadIdx.x];
        s.wt[threadIdx.x] = __ushort_as_half((unsigned short) p.seldbg[sel_wt_base(TRows<S>::v) + threadIdx.x]);
    }
    __syncthreads();
    ph_topk_tail9<S>(p, s);
}

template <class S>
__host__ __device__ inline int max_units(int R) { return R * S::TOPK + (TRows<S>::v > MAXR ? units_shared(R) : 1); }

template <class S, int ABL, int TPW_GU>
__global__ __launch_bounds__(WPB * 32) __attribute__((amdgpu_num_vgpr(192))) void gateup_kernel(Params p)
{
    MF_DIMS
    constexpr int TPP = DM::TPP, BPS = TPP / (WPB * TPW_GU);
    static_assert(TPP % (WPB * TPW_GU) == 0, "mv2: tiles per segment must split evenly into blocks");
    __shared__ Sm<S> s;
    half* A = dyn_a;
    units<S>(p, s);
    const int R = p.R, NA = R * TOPK, NAR = NA + R;
    const int NU = s.ngroups + (TRows<S>::v > MAXR ? units_shared(R) : 1);
    const int seg = blockIdx.x / BPS;
    if (seg >= 2 * NU) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const Seg g = seginfo<S>(p, s, seg, true);
    const half* suh = g.sv[g.proj == 0 ? 0 : 2];
    for (int task = wave; task < g.rows * DM::CMB_BLOCKS; task += WPB)
    {
        const int row = task / DM::CMB_BLOCKS, blk = task % DM::CMB_BLOCKS;
        const int token = g.shared ? (TRows<S>::v > MAXR ? g.p0 - NA + row : row) : s.tok[g.p0 + row];
        half4 v = ((const half4*) (p.mixed + mixed_row<S>(token) + blk * 128))[lane];
        v = had_regs_h<true, false>(v, suh + blk * 128, lane);
        ((half4*) (A + a_row_gu<S>(row, blk)))[lane] = v;
    }
    __syncthreads();
    const bool nat = p.native != 0;
    half* C = p.gu + gu_out<S>(g.proj, NAR, g.p0);
    const uint32_t* Wm = p.wt[3 * (g.shared ? DM::NEXP : g.e) + g.proj];
    #pragma unroll 1
    for (int j = 0; j < TPW_GU; ++j)
    {
        const int tile = (blockIdx.x % BPS) * WPB * TPW_GU + j * WPB + wave;
        if (g.shared)
            mf7_tile_rows<DM::SB, false, DM::KSG, ABL>(g.rows, (const uint32_t*) A, Wm + tile_off(nat, DM::SB, DM::KSG, TPP, tile), tile_ss(nat, DM::SB, TPP), C, INTER, tile, s.red, wave, lane);
        else
            mf7_tile_rows<DM::RB, false, DM::KSG, ABL>(g.rows, (const uint32_t*) A, Wm + tile_off(nat, DM::RB, DM::KSG, TPP, tile), tile_ss(nat, DM::RB, TPP), C, INTER, tile, s.red, wave, lane);
    }
}

template <class S, int ABL, int TPW_DN>
__global__ __launch_bounds__(WPB * 32) __attribute__((amdgpu_num_vgpr(192))) void down_kernel(Params p)
{
    MF_DIMS
    constexpr int TPU = DM::TPU, BPS = TPU / (WPB * TPW_DN);
    static_assert(TPU % (WPB * TPW_DN) == 0, "mv2: tiles per unit must split evenly into blocks");
    __shared__ Sm<S> s;
    half* A = dyn_a;
    units<S>(p, s);
    const int R = p.R, NA = R * TOPK, NAR = NA + R;
    const int NU = s.ngroups + (TRows<S>::v > MAXR ? units_shared(R) : 1);
    const int seg = blockIdx.x / BPS;
    if (seg >= NU) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const Seg g = seginfo<S>(p, s, seg, false);
    const half* const* sv = g.sv;
    for (int task = wave; task < g.rows * DM::INT_BLOCKS; task += WPB)
    {
        const int row = task / DM::INT_BLOCKS, blk = task % DM::INT_BLOCKS;
        half4 gg = ((const half4*) (p.gu + gu_read<S>(NAR, g.p0 + row, blk, 0)))[lane];
        half4 uu = ((const half4*) (p.gu + gu_read<S>(NAR, g.p0 + row, blk, 1)))[lane];
        gg = had_regs_h<false, true>(gg, sv[1] + blk * 128, lane);
        uu = had_regs_h<false, true>(uu, sv[3] + blk * 128, lane);
        half4 a;
        {
            float f0 = __half2float(__low2half(gg.x)), f1 = __half2float(__high2half(gg.x));
            float f2 = __half2float(__low2half(gg.y)), f3 = __half2float(__high2half(gg.y));
            half h0 = __float2half_rn(f0 / (1.0f + expf(-f0))), h1 = __float2half_rn(f1 / (1.0f + expf(-f1)));
            half h2 = __float2half_rn(f2 / (1.0f + expf(-f2))), h3 = __float2half_rn(f3 / (1.0f + expf(-f3)));
            a.x = __halves2half2(__hmul(h0, __low2half(uu.x)), __hmul(h1, __high2half(uu.x)));
            a.y = __halves2half2(__hmul(h2, __low2half(uu.y)), __hmul(h3, __high2half(uu.y)));
        }
        a = had_regs_h<true, false>(a, sv[4] + blk * 128, lane);
        ((half4*) (A + a_row_dn<S>(row, blk)))[lane] = a;
    }
    __syncthreads();
    const bool nat = p.native != 0;
    float* C = p.dn + dn_row<S>(g.p0);
    const uint32_t* Wm = p.wt[3 * (g.shared ? DM::NEXP : g.e) + 2];
    #pragma unroll 1
    for (int j = 0; j < TPW_DN; ++j)
    {
        const int tile = (blockIdx.x % BPS) * WPB * TPW_DN + j * WPB + wave;
        if (g.shared)
            mf7_tile_rows<DM::SB, true, DM::KSD, ABL>(g.rows, (const uint32_t*) A, Wm + tile_off(nat, DM::SB, DM::KSD, TPU, tile), tile_ss(nat, DM::SB, TPU), C, D, tile, s.red, wave, lane);
        else
            mf7_tile_rows<DM::RB, true, DM::KSD, ABL>(g.rows, (const uint32_t*) A, Wm + tile_off(nat, DM::RB, DM::KSD, TPU, tile), tile_ss(nat, DM::RB, TPU), C, D, tile, s.red, wave, lane);
    }
}

// grids for R rows (the units of R rows: R * TOPK routed at most, plus the shared ones), dynamic LDS for the activation rows
template <class S> inline int gateup_grid(int R, int tpw) { return 2 * max_units<S>(R) * (Dm<S>::TPP / (WPB * tpw)); }
template <class S> inline int down_grid(int R, int tpw) { return max_units<S>(R) * (Dm<S>::TPU / (WPB * tpw)); }
template <class S> inline size_t gateup_lds(int R) { return (size_t) (R < MAXR ? R : MAXR) * S::D * sizeof(half); }
template <class S> inline size_t down_lds(int R) { return (size_t) (R < MAXR ? R : MAXR) * S::INTER * sizeof(half); }
}  // namespace mv2
}  // namespace mf9
#endif
