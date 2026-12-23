// ncx_expert_grouped_hip.inc - Cleanroom AMD HIP grouped prefill routed-expert kernels (ncx/hip-multiarch).
// Included by ncx_expert_grouped.inc (inside namespace ncx).
//
// Paths:
//   1. Native Wave32 INT8 WMMA (RDNA4 gfx120x & RDNA3/3.5 gfx11xx):
//      - Work items of 32 (NT_M=2) or 64 (NT_M=4) pairs per expert sharing every weight load & decode.
//      - XOR-swizzled int8 activation LDS (zero bank conflicts on uint2/ds_read_b64 on gfx12 & uint4/ds_read_b128 on gfx11).
//      - Direct register decode to packed int8 (MXFP4 via mx4_i8, S3_K via carry-free SWAR with zero LDS LUT, E8P via neg_bytes).
//      - __builtin_amdgcn_s_setprio(1/0) on gfx12; #pragma unroll 1/2 on gfx11 to keep VGPRs <= 128 (zero spills).
//   2. Legacy FP16 WMMA fallback (gfx11/gfx12, selected when NCX_GROUPED_I8=0 for A/B).
//   3. Zero-spill RDNA2 (gfx1030/1031/1032) grouped prefill using __builtin_amdgcn_fdot2 (v_dot2_f32_f16), 64x16 tile, 4 acc/thread.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

static int g_grouped_i8 = 0;

// Bucketed work-item builder for HIP INT8 WMMA grouped prefill:
// routes small experts (<=16 pairs) -> bucket 0 (NT_M=1), medium (17..32) -> bucket 1 (NT_M=2),
// and large (>32, split in chunks of 64 with tail routed to its tightest bucket) -> bucket 2 (NT_M=4).
__global__ void k_group_pairs_bucket_hip(
    const ExpDesc* __restrict__ tab,
    const int* __restrict__ ids, const int* __restrict__ pl, int np,
    int* __restrict__ order,
    int* __restrict__ wl_e, int* __restrict__ wl_s, int* __restrict__ wl_c,
    int stride, int* __restrict__ ng3) {
    __shared__ int cnt[512], start[512], fill[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[pl ? pl[i] : i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        int n0 = 0, n1 = 0, n2 = 0;
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            int off = s;
            int rem = c;
            while (rem > 32) {
                const int take = min(64, rem);
                const int idx = 2 * stride + n2++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = take;
                off += take; rem -= take;
            }
            if (rem > 16) {
                const int idx = stride + n1++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = rem;
            } else if (rem > 0) {
                const int idx = n0++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = rem;
            }
            s += c;
        }
        ng3[0] = n0;
        ng3[1] = n1;
        ng3[2] = n2;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

static int hip_grouped_arch_gen() {
    static int gen = 0;
    if (gen != 0) return gen;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        const char* g = p.gcnArchName;
        if (std::strncmp(g, "gfx120", 6) == 0) gen = 12;
        else if (std::strncmp(g, "gfx11", 5) == 0) gen = 11;
        else if (std::strncmp(g, "gfx103", 6) == 0) gen = 10;
        else if (std::strncmp(g, "gfx906", 6) == 0) gen = 9;
        else gen = -1;
    } else {
        gen = -1;
    }
    return gen;
}

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX12__) || defined(__GFX11__))
#define NCX_HAVE_WMMA 1
typedef _Float16 ncx_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 ncx_h16 __attribute__((ext_vector_type(16)));
typedef float ncx_f8 __attribute__((ext_vector_type(8)));
typedef int32_t ncx_i2 __attribute__((ext_vector_type(2)));
typedef int32_t ncx_i4 __attribute__((ext_vector_type(4)));
typedef int32_t ncx_i8 __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
typedef ncx_h8 ncx_frag;
typedef ncx_i2 ncx_ifrag;
constexpr int NCX_CPT = 1;  // codec chunks (8 weights) a lane supplies per 16 x 16 tile
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
__device__ __forceinline__ ncx_i8 ncx_wmma_i8(const ncx_ifrag& a, const ncx_ifrag& b, const ncx_i8& c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
__device__ __forceinline__ int ncx_tok(int i, int h) { return 8 * h + i; }
#else
typedef ncx_h16 ncx_frag;
typedef ncx_i4 ncx_ifrag;
constexpr int NCX_CPT = 2;
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ ncx_i8 ncx_wmma_i8(const ncx_ifrag& a, const ncx_ifrag& b, const ncx_i8& c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ int ncx_tok(int i, int h) { return 2 * i + h; }
#endif
#endif

constexpr int NCX_WXS1 = 768 + 8;    // halves per activation row in shared memory (f16 w1)
constexpr int NCX_WXS2 = 1024 + 8;   // halves per activation row in shared memory (f16 w2)

// Carry-free SWAR unpack of 4 S3_K weights: lo_b = 4 x 2-bit low fields, hi_n = 4 x 1-bit high bits -> 4 signed int8 (2q - 7)
__device__ __forceinline__ int ncx_s3_unpack4(uint32_t lo_b, uint32_t hi_n) {
    const uint32_t e = lo_b & 0x33u;
    const uint32_t o = lo_b & 0xCCu;
    const uint32_t lo2 = ((e * 0x00002002u) & 0x00060006u) | ((o * 0x00080080u) & 0x06000600u);
    const uint32_t hi2 = ((hi_n & 0xFu) * 0x01020408u) & 0x08080808u;
    return (int)(((lo2 | hi2) + 0x79797979u) ^ 0x80808080u);
}

#if defined(NCX_HAVE_WMMA)
__device__ __forceinline__ ncx_frag ncx_load_a(const _Float16* xs, int stride, int m, int k0, int h) {
#if defined(__GFX12__)
    return *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8 * h);
#else
    (void)h;
    const ncx_h8 lo = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0), hi = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8);
    ncx_frag f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { f[j] = lo[j]; f[8 + j] = hi[j]; }
    return f;
#endif
}
__device__ __forceinline__ void ncx_pack8(ncx_frag& b, int off, const float (&w)[8]) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) b[off + j] = (_Float16)w[j];
}

// XOR-swizzled LDS indexing for int8 activation rows of width STRIDE (multiple of 256):
//   gfx12: 8-byte (uint2) chunks, swz = c8 ^ (row & 15) -> zero bank conflicts on ds_read_b64 across 16 rows
//   gfx11: 16-byte (uint4) chunks, swz = c16 ^ (row & 7) -> zero bank conflicts on ds_read_b128 across 8 rows
__device__ __forceinline__ int ncx_swz_u32_off(int row, int byte_col) {
#if defined(__GFX12__)
    const int c8 = byte_col >> 3;
    return ((c8 ^ (row & 15)) << 3) | (byte_col & 4);
#else
    const int c16 = byte_col >> 4;
    return ((c16 ^ (row & 7)) << 4) | (byte_col & 12);
#endif
}

__device__ __forceinline__ ncx_ifrag ncx_load_a_i8_swz(const int8_t* xs, int row_stride, int row, int k_tile_off, int hh) {
#if defined(__GFX12__)
    const int c8 = (k_tile_off + 8 * hh) >> 3;
    return *reinterpret_cast<const ncx_i2*>(xs + row * row_stride + ((c8 ^ (row & 15)) << 3));
#else
    (void)hh;
    const int c16 = k_tile_off >> 4;
    return *reinterpret_cast<const ncx_i4*>(xs + row * row_stride + ((c16 ^ (row & 7)) << 4));
#endif
}

// Decode one 8-weight codec chunk (E8P or S3_K) directly into 2 packed signed int32 words (8 int8 weights)
__device__ __forceinline__ void ncx_dec8_i8_sk(int code, const SbRaw& r, int& w0, int& w1) {
    if (code == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        w0 = (int)neg_bytes(r.b, sign_mask4(sg & 0xFu));
        w1 = (int)neg_bytes(r.c, sign_mask4((sg >> 4) & 0xFu));
    } else {
        w0 = ncx_s3_unpack4(r.a & 0xFFu, r.b & 0xFu);
        w1 = ncx_s3_unpack4((r.a >> 8) & 0xFFu, (r.b >> 4) & 0xFu);
    }
}

// Decode 16 (gfx11) or 8 (gfx12) MXFP4 weights into ncx_ifrag directly from packed nibble bytes
__device__ __forceinline__ ncx_ifrag ncx_load_mx_ifrag(const uint8_t* wb, int cols, int row, int k_off, int hh) {
#if defined(__GFX12__)
    const uint32_t w = *reinterpret_cast<const uint32_t*>(wb + (size_t)row * (cols >> 1) + ((k_off + 8 * hh) >> 1));
    return ncx_i2{sm86q::mx4_i8(w & 0xFFFFu), sm86q::mx4_i8(w >> 16)};
#else
    (void)hh;
    const uint2 w = *reinterpret_cast<const uint2*>(wb + (size_t)row * (cols >> 1) + (k_off >> 1));
    return ncx_i4{sm86q::mx4_i8(w.x & 0xFFFFu), sm86q::mx4_i8(w.x >> 16),
                  sm86q::mx4_i8(w.y & 0xFFFFu), sm86q::mx4_i8(w.y >> 16)};
#endif
}
#endif

// ------------------------------------------------------------------------------------------------
// 1. Native Wave32 INT8 WMMA Grouped Prefill W1: NT_M in {1, 2, 4} (16, 32, or 64 pairs per expert item)
//    Grid: (4096 / 128, work_items), Block: 256 (8 warps x 16 weight rows).
// ------------------------------------------------------------------------------------------------
template <int NT_M>
__global__ void __launch_bounds__(256) k_expert_w1_i8w(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
    float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768, GM = 16 * NT_M;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * COLS];
    __shared__ float xsc[GM * (COLS / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;

    // Prologue: 6 warps quantize the 6 x 128 latent chunks of all GM token rows into XOR-swizzled int8 LDS
    if (warp < COLS / 128) {
        const int col0 = warp * 128 + lane * 4;
        #pragma unroll 1
        for (int q = 0; q < GM; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            float sc = 0.f;
            uint32_t wh = 0u, wl = 0u;
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + col0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
                sm86q::quant128<false>(v, sc, wh, wl);
            }
            *reinterpret_cast<uint32_t*>(xs + q * COLS + ncx_swz_u32_off(q, col0)) = wh;
            if (lane == 0) xsc[q * 6 + warp] = sc;
        }
    }
    __syncthreads();

    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    if (d.c1 == DC_MX) {
        const uint8_t* wb = d.base;
        const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
        #pragma unroll 1
        for (int k32 = 0; k32 < COLS; k32 += 32) {
            const uint32_t e = sb[(size_t)row * (COLS >> 5) + (k32 >> 5)];
            const float wsc = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
            ncx_i8 itile[NT_M];
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int k_off = k32 + 16 * t;
                const ncx_ifrag b = ncx_load_mx_ifrag(wb, COLS, row, k_off, hh);
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(1);
#endif
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                    itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                }
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(0);
#endif
            }
            const int ch = k32 >> 7;
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q = mi * 16 + ncx_tok(i, hh);
                    facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 6 + ch], facc[mi][i]);
                }
            }
        }
    } else {
        // E8P / S3_K: 1 scale per 64 weights (4 WMMA k-steps of 16)
        const int code = d.c1;
        #pragma unroll 1
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
            #pragma unroll 1
            for (int sb64 = 0; sb64 < 4; ++sb64) {
                const int k64 = sbi * 256 + sb64 * 64;
                SbRaw rr[4 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u)
                        sb_load1(code, d.base, ROWS, COLS, row, sbi, sb64 * 8 + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                if (code == DC_E8P) {
                    #pragma unroll
                    for (int i = 0; i < 4 * NCX_CPT; ++i) sb_load2(DC_E8P, rr[i], e8p);
                }
                const float wsc = (code == DC_S3) ? (0.5f * rr[0].eff) : rr[0].eff;
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__GFX11__)
                #pragma unroll 2
#else
                #pragma unroll
#endif
                for (int t = 0; t < 4; ++t) {
                    const int k_off = k64 + 16 * t;
#if defined(__GFX12__)
                    int w0, w1;
                    ncx_dec8_i8_sk(code, rr[t], w0, w1);
                    const ncx_ifrag b = {w0, w1};
                    __builtin_amdgcn_s_setprio(1);
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
                    __builtin_amdgcn_s_setprio(0);
#else
                    int w0, w1, w2, w3;
                    ncx_dec8_i8_sk(code, rr[2 * t], w0, w1);
                    ncx_dec8_i8_sk(code, rr[2 * t + 1], w2, w3);
                    const ncx_ifrag b = {w0, w1, w2, w3};
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#endif
                }
                const int ch = k64 >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 6 + ch], facc[mi][i]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = facc[mi][i];
        }
    }
#endif
}

// Fused activation + optional FWHT128 + symmetric int8 quantize for INT8 WMMA grouped W2:
// reads float h[p][4096], writes int8 aq[p][4096] (stride 4096 or 8192 via aq_stride) + float asc[p][32].
// Grid: (4096 / 1024 = 4, np), Block: 256 (8 warps x 128 elements). Zero shared memory.
__global__ void __launch_bounds__(256) k_expert_act_q8_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const float* __restrict__ h, float clamp_scale, int8_t* __restrict__ aq, float* __restrict__ asc) {
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ch = blockIdx.x * 8 + warp;  // 0..31
    const bool fw = (d.flags & 2) != 0;
    const float4 hv = *reinterpret_cast<const float4*>(h + (size_t)p * 4096 + ch * 128 + lane * 4);
    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
    if (fw) warp_fwht128(v, lane);
    float sc;
    uint32_t wh, wl;
    sm86q::quant128<false>(v, sc, wh, wl);
    *reinterpret_cast<uint32_t*>(aq + (size_t)p * 4096 + ch * 128 + lane * 4) = wh;
    if (lane == 0) asc[(size_t)p * 32 + ch] = sc;
}

// ------------------------------------------------------------------------------------------------
// 2. Native Wave32 INT8 WMMA Grouped Prefill W2: NT_M in {1, 2, 4} (16, 32, or 64 pairs per expert item)
//    K = 4096 tiled in 8 stages of 512 bytes -> 16 KiB (NT_M=2) or 32 KiB (NT_M=4) XOR-swizzled LDS!
//    Grid: (768 / 128 = 6, work_items), Block: 256 (8 warps x 16 weight rows).
// ------------------------------------------------------------------------------------------------
template <int NT_M>
__global__ void __launch_bounds__(256) k_expert_w2_i8w(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
    float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 16 * NT_M;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * KT];
    __shared__ float xsc[GM * (KT / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        __syncthreads();
        // 256 threads load GM * 512 bytes = GM * 32 uint4 chunks into XOR-swizzled xs
        for (int idx = tid; idx < GM * (KT / 16); idx += 256) {
            const int q = idx >> 5;            // 0..GM-1
            const int c16 = idx & 31;          // 0..31 (16-byte chunks)
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(aq + (size_t)order[s0 + q] * COLS + kt * KT + c16 * 16);
#if defined(__GFX12__)
            const int c8_0 = c16 * 2, c8_1 = c16 * 2 + 1;
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_0 ^ (q & 15)) << 3)) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_1 ^ (q & 15)) << 3)) = make_uint2(v.z, v.w);
#else
            *reinterpret_cast<uint4*>(xs + q * KT + ((c16 ^ (q & 7)) << 4)) = v;
#endif
        }
        for (int idx = tid; idx < GM * 4; idx += 256) {
            const int q = idx >> 2, c4 = idx & 3;
            xsc[q * 4 + c4] = (q < cnt) ? asc[(size_t)order[s0 + q] * 32 + kt * 4 + c4] : 0.f;
        }
        __syncthreads();

        if (d.c2 == DC_MX) {
            const uint8_t* wb = base;
            const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
            #pragma unroll 1
            for (int lk32 = 0; lk32 < KT; lk32 += 32) {
                const int gk32 = kt * KT + lk32;
                const uint32_t e = sb[(size_t)row * (COLS >> 5) + (gk32 >> 5)];
                const float wsc = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const ncx_ifrag b = ncx_load_mx_ifrag(wb, COLS, row, gk32 + 16 * t, hh);
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(1);
#endif
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk32 + 16 * t, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(0);
#endif
                }
                const int c4 = lk32 >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 4 + c4], facc[mi][i]);
                    }
                }
            }
        } else {
            const int code = d.c2;
            #pragma unroll 1
            for (int sl = 0; sl < 2; ++sl) {
                const int sbi = kt * 2 + sl;
                #pragma unroll 1
                for (int sb64 = 0; sb64 < 4; ++sb64) {
                    const int lk64 = sl * 256 + sb64 * 64;
                    SbRaw rr[4 * NCX_CPT];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        #pragma unroll
                        for (int u = 0; u < NCX_CPT; ++u)
                            sb_load1(code, base, ROWS, COLS, row, sbi, sb64 * 8 + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                    if (code == DC_E8P) {
                        #pragma unroll
                        for (int i = 0; i < 4 * NCX_CPT; ++i) sb_load2(DC_E8P, rr[i], e8p);
                    }
                    const float wsc = (code == DC_S3) ? (0.5f * rr[0].eff) : rr[0].eff;
                    ncx_i8 itile[NT_M];
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__GFX11__)
                    #pragma unroll 2
#else
                    #pragma unroll
#endif
                    for (int t = 0; t < 4; ++t) {
                        const int lk_off = lk64 + 16 * t;
#if defined(__GFX12__)
                        int w0, w1;
                        ncx_dec8_i8_sk(code, rr[t], w0, w1);
                        const ncx_ifrag b = {w0, w1};
                        __builtin_amdgcn_s_setprio(1);
                        #pragma unroll
                        for (int mi = 0; mi < NT_M; ++mi) {
                            const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                            itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                        }
                        __builtin_amdgcn_s_setprio(0);
#else
                        int w0, w1, w2, w3;
                        ncx_dec8_i8_sk(code, rr[2 * t], w0, w1);
                        ncx_dec8_i8_sk(code, rr[2 * t + 1], w2, w3);
                        const ncx_ifrag b = {w0, w1, w2, w3};
                        #pragma unroll
                        for (int mi = 0; mi < NT_M; ++mi) {
                            const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                            itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                        }
#endif
                    }
                    const int c4 = lk64 >> 7;
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int q = mi * 16 + ncx_tok(i, hh);
                            facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 4 + c4], facc[mi][i]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = facc[mi][i];
        }
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 3. Legacy FP16 WMMA Grouped Prefill (kept for NCX_GROUPED_I8=0 A/B comparison)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_expert_w1_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                                                      float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) _Float16 xs[NCX_GPC * NCX_WXS1];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    if (warp < COLS / 128) {
        for (int q = 0; q < NCX_GPC; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            _Float16* xp = &xs[q * NCX_WXS1 + warp * 128 + lane * 4];
            xp[0] = (_Float16)v[0]; xp[1] = (_Float16)v[1]; xp[2] = (_Float16)v[2]; xp[3] = (_Float16)v[3];
        }
    }
    __syncthreads();
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        #pragma unroll 1
        for (int kg = 0; kg < 2; ++kg) {
            SbRaw rr[8 * NCX_CPT];
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
            #pragma unroll
            for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c1, rr[i], e8p);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                ncx_frag b;
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) { float w[8]; sb_decode8(d.c1, rr[t * NCX_CPT + u], w); ncx_pack8(b, 8 * u, w); }
                const ncx_frag a = ncx_load_a(xs, NCX_WXS1, n, sbi * 256 + kg * 128 + 16 * t, hh);
                c = ncx_wmma(a, b, c);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#endif
}

__global__ void __launch_bounds__(256) k_expert_w2_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) _Float16 xs[NCX_GPC * NCX_WXS2];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < NCX_GPC * 256; i += 256) {
            const int q = i >> 8, c4 = i & 255;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 1024 + c4 * 4);
            _Float16* xp = &xs[q * NCX_WXS2 + c4 * 4];
            xp[0] = (_Float16)v.x; xp[1] = (_Float16)v.y; xp[2] = (_Float16)v.z; xp[3] = (_Float16)v.w;
        }
        __syncthreads();
        #pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            #pragma unroll 1
            for (int kg = 0; kg < 2; ++kg) {
                SbRaw rr[8 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 8; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                #pragma unroll
                for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c2, rr[i], e8p);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    ncx_frag b;
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) { float w[8]; sb_decode8(d.c2, rr[t * NCX_CPT + u], w); ncx_pack8(b, 8 * u, w); }
                    const ncx_frag a = ncx_load_a(xs, NCX_WXS2, n, sl * 256 + kg * 128 + 16 * t, hh);
                    c = ncx_wmma(a, b, c);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 4. RDNA2 (gfx1030/1031/1032) Zero-Spill Grouped Prefill Experts using v_dot2_f32_f16
//    Work items of 16 pairs per expert (GM=16), block = 256 threads (16 tokens x 16 row groups of 4 rows -> 64x16 tile).
//    Only 4 FP32 accumulators per thread -> zero VGPR spills, high occupancy!
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) k_expert_w1_r2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
    float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx906__))
    using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ uint32_t xa[16][COLS / 2 + 4];   // [16 tokens][384 v2f16] = 24.8 KiB
    alignas(16) __shared__ uint32_t xw[64][16 + 4];          // [64 rows][16 v2f16 = 32 weights] = 5.1 KiB
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (warp < COLS / 128) {
        #pragma unroll 1
        for (int q = 0; q < 16; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            v2f16 h0 = {(_Float16)v[0], (_Float16)v[1]};
            v2f16 h1 = {(_Float16)v[2], (_Float16)v[3]};
            uint32_t u0, u1;
            __builtin_memcpy(&u0, &h0, 4);
            __builtin_memcpy(&u1, &h1, 4);
            xa[q][warp * 64 + lane * 2 + 0] = u0;
            xa[q][warp * 64 + lane * 2 + 1] = u1;
        }
    }
    __syncthreads();

    const int r0 = blockIdx.x * 64;
    const int tm = tid & 15;   // 0..15 token
    const int tn = tid >> 4;   // 0..15 (owns rows 4*tn .. 4*tn+3)
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    // 256 threads decode 64 rows x 32 weights per k32 tile (each thread decodes 1 chunk of 8 weights: lr = tid >> 2, lc = tid & 3)
    const int lr = tid >> 2, lc = tid & 3;
    #pragma unroll 1
    for (int k32 = 0; k32 < COLS; k32 += 32) {
        SbRaw rr;
        const int sbi = k32 >> 8;
        const int chunk = ((k32 & 255) >> 3) + lc;
        sb_load1(d.c1, d.base, ROWS, COLS, r0 + lr, sbi, chunk, rr);
        sb_load2(d.c1, rr, e8p);
        float w[8];
        sb_decode8(d.c1, rr, w);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            v2f16 hp = {(_Float16)w[2 * p], (_Float16)w[2 * p + 1]};
            uint32_t up;
            __builtin_memcpy(&up, &hp, 4);
            xw[lr][lc * 4 + p] = up;
        }
        __syncthreads();

        #pragma unroll 2
        for (int kp = 0; kp < 16; ++kp) {
            const uint32_t ua = xa[tm][(k32 >> 1) + kp];
            v2f16 va;
            __builtin_memcpy(&va, &ua, 4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t ub = xw[tn * 4 + j][kp];
                v2f16 vb;
                __builtin_memcpy(&vb, &ub, 4);
                acc[j] = __builtin_amdgcn_fdot2(va, vb, acc[j], false);
            }
        }
        __syncthreads();
    }

    if (tm < cnt) {
        const int p = order[s0 + tm];
        #pragma unroll
        for (int j = 0; j < 4; ++j) h[(size_t)p * ROWS + r0 + tn * 4 + j] = acc[j];
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_w2_r2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx906__))
    using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
    constexpr int ROWS = 768, COLS = 4096, KT = 512;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ uint32_t xa[16][KT / 2 + 4];   // [16 tokens][256 v2f16] = 16.6 KiB
    alignas(16) __shared__ uint32_t xw[64][16 + 4];       // [64 rows][16 v2f16] = 5.1 KiB
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x;
    const int r0 = blockIdx.x * 64;
    const int tm = tid & 15;
    const int tn = tid >> 4;
    const int lr = tid >> 2, lc = tid & 3;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        for (int i = tid; i < 16 * (KT / 4); i += 256) {
            const int q = i >> 7, c4 = i & 127;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * KT + c4 * 4);
            v2f16 h0 = {(_Float16)v.x, (_Float16)v.y};
            v2f16 h1 = {(_Float16)v.z, (_Float16)v.w};
            uint32_t u0, u1;
            __builtin_memcpy(&u0, &h0, 4);
            __builtin_memcpy(&u1, &h1, 4);
            xa[q][c4 * 2 + 0] = u0;
            xa[q][c4 * 2 + 1] = u1;
        }
        __syncthreads();

        #pragma unroll 1
        for (int lk32 = 0; lk32 < KT; lk32 += 32) {
            const int gk32 = kt * KT + lk32;
            SbRaw rr;
            sb_load1(d.c2, base, ROWS, COLS, r0 + lr, gk32 >> 8, ((gk32 & 255) >> 3) + lc, rr);
            sb_load2(d.c2, rr, e8p);
            float w[8];
            sb_decode8(d.c2, rr, w);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                v2f16 hp = {(_Float16)w[2 * p], (_Float16)w[2 * p + 1]};
                uint32_t up;
                __builtin_memcpy(&up, &hp, 4);
                xw[lr][lc * 4 + p] = up;
            }
            __syncthreads();

            #pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                const uint32_t ua = xa[tm][(lk32 >> 1) + kp];
                v2f16 va;
                __builtin_memcpy(&va, &ua, 4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t ub = xw[tn * 4 + j][kp];
                    v2f16 vb;
                    __builtin_memcpy(&vb, &ub, 4);
                    acc[j] = __builtin_amdgcn_fdot2(va, vb, acc[j], false);
                }
            }
            __syncthreads();
        }
    }

    if (tm < cnt) {
        const int p = order[s0 + tm];
        #pragma unroll
        for (int j = 0; j < 4; ++j) y[(size_t)p * ROWS + r0 + tn * 4 + j] = acc[j];
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 5. RDNA2 (gfx1030/1031/1032) Zero-Spill v_dot4_i32_i8 (sdot4) 8-Row Grouped Prefill
//    4 MACs/instr (2x MAC throughput vs fdot2), direct register decode (MXFP4/S3_K/E8P -> int8),
//    2 rows/warp x 8 tokens = 16 FP32 accumulators -> zero VGPR spills, <= 6 KiB LDS!
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) k_expert_w1_r2_sdot4(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
    float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx906__))
    constexpr int ROWS = 4096, COLS = 768, GM = 8, RW = 2;
    const int it = (int)blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][COLS];
    __shared__ float xsc[GM][6];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (warp < COLS / 128) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = order[s0 + q] / K10;
            float v[4];
            const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
            if (d.flags & 1) warp_fwht128(v, lane);
            float sc;
            uint32_t wh, wl;
            sm86q::quant128<false>(v, sc, wh, wl);
            *reinterpret_cast<uint32_t*>(&xs[q][warp * 128 + lane * 4]) = wh;
            if (lane == 0) xsc[q][warp] = sc;
        }
    }
    __syncthreads();

    const int r0 = (int)blockIdx.x * (8 * RW) + warp * RW;
    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.f;

    if (d.c1 == DC_MX) {
        const uint8_t* wb = d.base;
        const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
        #pragma unroll 1
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint32_t nb = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + j) * (COLS >> 1) + sbi * 128 + lane * 4);
                const uint32_t e = sb[(size_t)(r0 + j) * (COLS >> 5) + sbi * 8 + (lane >> 2)];
                w0[j] = sm86q::mx4_i8(nb & 0xFFFFu);
                w1[j] = sm86q::mx4_i8(nb >> 16);
                wsc[j] = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
            }
            const int ch = sbi * 2 + (lane >> 4);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                const int2 xh = *reinterpret_cast<const int2*>(&xs[q][sbi * 256 + lane * 8]);
                const float xl = xsc[q][ch];
                #pragma unroll
                for (int j = 0; j < RW; ++j) {
                    int s = __dp4a(w0[j], xh.x, 0);
                    s = __dp4a(w1[j], xh.y, s);
                    acc[j][q] = fmaf((float)s, wsc[j] * xl, acc[j][q]);
                }
            }
        }
    } else {
        const int code = d.c1;
        #pragma unroll 1
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                SbRaw rr;
                sb_load1(code, d.base, ROWS, COLS, r0 + j, sbi, lane, rr);
                if (code == DC_E8P) {
                    sb_load2(DC_E8P, rr, e8p);
                    const uint32_t sg = rr.a >> 8;
                    w0[j] = (int)neg_bytes(rr.b, sign_mask4(sg & 0xFu));
                    w1[j] = (int)neg_bytes(rr.c, sign_mask4((sg >> 4) & 0xFu));
                    wsc[j] = rr.eff;
                } else {
                    w0[j] = ncx_s3_unpack4(rr.a & 0xFFu, rr.b & 0xFu);
                    w1[j] = ncx_s3_unpack4((rr.a >> 8) & 0xFFu, (rr.b >> 4) & 0xFu);
                    wsc[j] = 0.5f * rr.eff;
                }
            }
            const int ch = sbi * 2 + (lane >> 4);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                const int2 xh = *reinterpret_cast<const int2*>(&xs[q][sbi * 256 + lane * 8]);
                const float xl = xsc[q][ch];
                #pragma unroll
                for (int j = 0; j < RW; ++j) {
                    int s = __dp4a(w0[j], xh.x, 0);
                    s = __dp4a(w1[j], xh.y, s);
                    acc[j][q] = fmaf((float)s, wsc[j] * xl, acc[j][q]);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = sm86q::warp_sum(acc[j][q]);
            if (lane == 0) h[(size_t)order[s0 + q] * ROWS + r0 + j] = v;
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_w2_r2_sdot4(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
    float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx906__))
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 8, RW = 2;
    const int it = (int)blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][KT];
    __shared__ float xsc[GM][4];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = (int)blockIdx.x * (8 * RW) + warp * RW;

    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        // 256 threads load cnt * 32 uint4 chunks (<= 256 total -> 1 load/thread!)
        if (tid < cnt * 32) {
            const int q = tid >> 5, c16 = tid & 31;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(aq + (size_t)order[s0 + q] * COLS + kt * KT + c16 * 16);
        }
        if (tid < cnt * 4) {
            const int q = tid >> 2, c4 = tid & 3;
            xsc[q][c4] = asc[(size_t)order[s0 + q] * 32 + kt * 4 + c4];
        }
        __syncthreads();

        if (d.c2 == DC_MX) {
            const uint8_t* sb = base + (size_t)ROWS * (COLS >> 1);
            #pragma unroll 1
            for (int sl = 0; sl < 2; ++sl) {
                const int sbi = kt * 2 + sl;
                int w0[RW], w1[RW];
                float wsc[RW];
                #pragma unroll
                for (int j = 0; j < RW; ++j) {
                    const uint32_t nb = *reinterpret_cast<const uint32_t*>(base + (size_t)(r0 + j) * (COLS >> 1) + sbi * 128 + lane * 4);
                    const uint32_t e = sb[(size_t)(r0 + j) * (COLS >> 5) + sbi * 8 + (lane >> 2)];
                    w0[j] = sm86q::mx4_i8(nb & 0xFFFFu);
                    w1[j] = sm86q::mx4_i8(nb >> 16);
                    wsc[j] = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
                }
                const int c4 = sl * 2 + (lane >> 4);
                #pragma unroll 1
                for (int q = 0; q < cnt; ++q) {
                    const int2 xh = *reinterpret_cast<const int2*>(&xs[q][sl * 256 + lane * 8]);
                    const float xl = xsc[q][c4];
                    #pragma unroll
                    for (int j = 0; j < RW; ++j) {
                        int s = __dp4a(w0[j], xh.x, 0);
                        s = __dp4a(w1[j], xh.y, s);
                        acc[j][q] = fmaf((float)s, wsc[j] * xl, acc[j][q]);
                    }
                }
            }
        } else {
            const int code = d.c2;
            #pragma unroll 1
            for (int sl = 0; sl < 2; ++sl) {
                const int sbi = kt * 2 + sl;
                int w0[RW], w1[RW];
                float wsc[RW];
                #pragma unroll
                for (int j = 0; j < RW; ++j) {
                    SbRaw rr;
                    sb_load1(code, base, ROWS, COLS, r0 + j, sbi, lane, rr);
                    if (code == DC_E8P) {
                        sb_load2(DC_E8P, rr, e8p);
                        const uint32_t sg = rr.a >> 8;
                        w0[j] = (int)neg_bytes(rr.b, sign_mask4(sg & 0xFu));
                        w1[j] = (int)neg_bytes(rr.c, sign_mask4((sg >> 4) & 0xFu));
                        wsc[j] = rr.eff;
                    } else {
                        w0[j] = ncx_s3_unpack4(rr.a & 0xFFu, rr.b & 0xFu);
                        w1[j] = ncx_s3_unpack4((rr.a >> 8) & 0xFFu, (rr.b >> 4) & 0xFu);
                        wsc[j] = 0.5f * rr.eff;
                    }
                }
                const int c4 = sl * 2 + (lane >> 4);
                #pragma unroll 1
                for (int q = 0; q < cnt; ++q) {
                    const int2 xh = *reinterpret_cast<const int2*>(&xs[q][sl * 256 + lane * 8]);
                    const float xl = xsc[q][c4];
                    #pragma unroll
                    for (int j = 0; j < RW; ++j) {
                        int s = __dp4a(w0[j], xh.x, 0);
                        s = __dp4a(w1[j], xh.y, s);
                        acc[j][q] = fmaf((float)s, wsc[j] * xl, acc[j][q]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = sm86q::warp_sum(acc[j][q]);
            if (lane == 0) y[(size_t)order[s0 + q] * ROWS + r0 + j] = v;
        }
    }
#endif
}


// ------------------------------------------------------------------------------------------------
// 6. Vega 20 (gfx906) Bucketed 2D-Tiled sdot4 (v_dot4_i32_i8, 53 TOPS) Grouped Prefill Experts
//    - k_zq_g906: quantizes sc.z[T, 768] ONCE per token (both raw & FWHT128) -> eliminates 256x
//      redundant W1 quantization work.
//    - k_expert_w1/w2_g906_2d<BM>: BM in {16, 32, 64} pairs x BN=64 weight rows x KT=64 weights,
//      0-bank-conflict LDS (A_STRIDE=BM+2, W_STRIDE=66, 2x ds_read_b64), global_load via
//      readfirstlane + address_space(1), 0-LDS v_perm_b32 S3_K & MX4 unpack, zero warp_sum.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ const uint8_t* g906_exp_blob(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u & 0xffffffffull)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32)));
    const uint64_t su = (static_cast<uint64_t>(hi) << 32) | lo;
    return (const uint8_t*)(const __attribute__((address_space(1))) uint8_t*)su;
#else
    return p;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
__device__ __forceinline__ int g906_s3_unpack4(uint32_t lo8, uint32_t hi4) {
    const uint32_t q0 = (lo8 & 3u) | ((hi4 & 1u) << 2);
    const uint32_t q1 = ((lo8 >> 2) & 3u) | ((hi4 & 2u) << 1);
    const uint32_t q2 = ((lo8 >> 4) & 3u) | (hi4 & 4u);
    const uint32_t q3 = ((lo8 >> 6) & 3u) | ((hi4 & 8u) >> 1);
    const uint32_t sel = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    return static_cast<int>(__builtin_amdgcn_perm(0x07050301u, 0xFFFDFBF9u, sel));
}
#endif

// Grid: g_cur_T, Block: 192 (3 full Wave64s = 6 logical warps covering 768 = 6 x 128)
__global__ void __launch_bounds__(192) k_zq_g906(
    const __nv_bfloat16* __restrict__ zb, int8_t* __restrict__ zq, float* __restrict__ zs) {
    const int tok = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t in_off = (size_t)tok * 768 + warp * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(zb + in_off);
    float v[4];
    v[0] = __uint_as_float(raw.x << 16);
    v[1] = __uint_as_float(raw.x & 0xffff0000u);
    v[2] = __uint_as_float(raw.y << 16);
    v[3] = __uint_as_float(raw.y & 0xffff0000u);
    float sc0, sc1;
    uint32_t wh0, wl0, wh1, wl1;
    sm86q::quant128<false>(v, sc0, wh0, wl0);
    const size_t base0 = (size_t)(tok * 2) * 768 + warp * 128 + lane * 4;
    *reinterpret_cast<uint32_t*>(zq + base0) = wh0;
    if (lane == 0) zs[(size_t)(tok * 2) * 6 + warp] = sc0;
    warp_fwht128(v, lane);
    sm86q::quant128<false>(v, sc1, wh1, wl1);
    *reinterpret_cast<uint32_t*>(zq + base0 + 768) = wh1;
    if (lane == 0) zs[(size_t)(tok * 2 + 1) * 6 + warp] = sc1;
}

template <int BM, bool W1>
__device__ __forceinline__ void g906_expert_2d_body(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ xq, const float* __restrict__ xsc, const uint8_t* __restrict__ e8p,
    int K10, float* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    constexpr int ROWS = W1 ? 4096 : 768;
    constexpr int COLS = W1 ? 768 : 4096;
    constexpr int NCH  = COLS >> 7;
    constexpr int RM   = BM / 16;
    constexpr int A_STRIDE = BM + 2;
    constexpr int W_STRIDE = 66;

    const int it = (int)blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int cnt = wl_c[it];
    const int s0 = wl_s[it];
    const int code = W1 ? d.c1 : d.c2;
    const uint8_t* base = g906_exp_blob(W1 ? d.base : (d.base + d.w2off));

    const int tid = (int)threadIdx.x;
    const int ty = tid >> 4;        // 0..15
    const int tx = tid & 15;        // 0..15
    const int lr = tid >> 2;        // 0..63
    const int lg = tid & 3;         // 0..3
    const int lc = lg * 16;         // 0, 16, 32, 48
    const int kp0 = lg * 4;         // 0, 4, 8, 12
    constexpr int R_SUBS = W1 ? 2 : 1;

    alignas(16) __shared__ int32_t sa[2][16][A_STRIDE];
    alignas(16) __shared__ int32_t sw[2][16][W_STRIDE];
    __shared__ float sxa[2][BM];
    __shared__ float sxw[2][2][64];
    __shared__ int s_pair[BM];
    __shared__ int s_aidx[BM];

    if (tid < BM) {
        if (tid < cnt) {
            const int p = order[s0 + tid];
            s_pair[tid] = p;
            if constexpr (W1) s_aidx[tid] = (p / K10) * 2 + (d.flags & 1);
            else s_aidx[tid] = p;
        } else {
            s_pair[tid] = 0;
            s_aidx[tid] = 0;
        }
    }
    __syncthreads();

    int rm[RM];
    if constexpr (BM == 64) {
        rm[0] = ty * 2; rm[1] = ty * 2 + 1; rm[2] = ty * 2 + 32; rm[3] = ty * 2 + 33;
    } else if constexpr (BM == 32) {
        rm[0] = ty; rm[1] = ty + 16;
    } else {
        rm[0] = ty;
    }
    for (int r_sub = 0; r_sub < R_SUBS; ++r_sub) {
    if constexpr (R_SUBS > 1) { if (r_sub > 0) __syncthreads(); }
    const int r0 = ((int)blockIdx.x * R_SUBS + r_sub) * 64;
    const int wrow = r0 + lr;
    float acc[RM][4];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    auto compute_tile = [&](int buf) {
        float sa_r[RM];
        if constexpr (BM == 64) {
            sa_r[0] = sxa[buf][ty * 2]; sa_r[1] = sxa[buf][ty * 2 + 1]; sa_r[2] = sxa[buf][ty * 2 + 32]; sa_r[3] = sxa[buf][ty * 2 + 33];
        } else if constexpr (BM == 32) {
            sa_r[0] = sxa[buf][ty]; sa_r[1] = sxa[buf][ty + 16];
        } else {
            sa_r[0] = sxa[buf][ty];
        }

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int dot[RM][4];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) dot[i][j] = 0;

            #pragma unroll 2
            for (int kp = h * 8; kp < h * 8 + 8; ++kp) {
                int av[RM];
                if constexpr (BM == 64) {
                    const int2 a0 = *reinterpret_cast<const int2*>(&sa[buf][kp][ty * 2]);
                    const int2 a1 = *reinterpret_cast<const int2*>(&sa[buf][kp][ty * 2 + 32]);
                    av[0] = a0.x; av[1] = a0.y; av[2] = a1.x; av[3] = a1.y;
                } else if constexpr (BM == 32) {
                    av[0] = sa[buf][kp][ty];
                    av[1] = sa[buf][kp][ty + 16];
                } else {
                    av[0] = sa[buf][kp][ty];
                }
                const int2 b0 = *reinterpret_cast<const int2*>(&sw[buf][kp][tx * 2]);
                const int2 b1 = *reinterpret_cast<const int2*>(&sw[buf][kp][tx * 2 + 32]);
                const int bv[4] = {b0.x, b0.y, b1.x, b1.y};
                #pragma unroll
                for (int i = 0; i < RM; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dot[i][j] = __dp4a(av[i], bv[j], dot[i][j]);
            }

            const float sw4[4] = {sxw[buf][h][tx * 2], sxw[buf][h][tx * 2 + 1], sxw[buf][h][tx * 2 + 32], sxw[buf][h][tx * 2 + 33]};
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), sa_r[i] * sw4[j], acc[i][j]);
        }
    };

    if (code == DC_MX) {
        // Hoisted double-buffered MX4 fast loop (84.3% of Ultra matrices): 1 __syncthreads()/tile, raw uint2 prefetch
        const uint8_t* mx_sb = base + (size_t)ROWS * (COLS >> 1);
        const uint8_t* w_row_ptr = base + (size_t)wrow * (COLS >> 1) + (lc >> 1);
        const uint8_t* s_row_ptr = mx_sb + (size_t)wrow * (COLS >> 5);
        const int a_row_idx = (lr < cnt) ? s_aidx[lr] : 0;
        const int sc_row_idx = (tid < cnt) ? s_aidx[tid] : 0;

        auto load_a_mx = [&](int k0) -> uint4 {
            return (lr < cnt) ? *reinterpret_cast<const uint4*>(xq + (size_t)a_row_idx * COLS + k0 + lc) : make_uint4(0u, 0u, 0u, 0u);
        };
        auto load_w_mx = [&](int k0) -> uint2 {
            return *reinterpret_cast<const uint2*>(w_row_ptr + (k0 >> 1));
        };
        auto load_sc_mx = [&](int k0) -> float {
            if (lg >= 2) return 0.f;
            const uint32_t e = s_row_ptr[(k0 >> 5) + lg];
            return (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
        };
        auto store_mx_stage = [&](int b, uint4 va, uint2 uw, float xa_v, float xw_v) {
            if (lr < BM) {
                sa[b][kp0 + 0][lr] = static_cast<int32_t>(va.x);
                sa[b][kp0 + 1][lr] = static_cast<int32_t>(va.y);
                sa[b][kp0 + 2][lr] = static_cast<int32_t>(va.z);
                sa[b][kp0 + 3][lr] = static_cast<int32_t>(va.w);
            }
            if (tid < BM) sxa[b][tid] = xa_v;
            sw[b][kp0 + 0][lr] = sm86q::mx4_i8(uw.x & 0xFFFFu);
            sw[b][kp0 + 1][lr] = sm86q::mx4_i8(uw.x >> 16);
            sw[b][kp0 + 2][lr] = sm86q::mx4_i8(uw.y & 0xFFFFu);
            sw[b][kp0 + 3][lr] = sm86q::mx4_i8(uw.y >> 16);
            if (lg < 2) sxw[b][lg][lr] = xw_v;
        };

        uint4 va_nxt = load_a_mx(0);
        uint2 uw_nxt = load_w_mx(0);
        float xa_nxt = (tid < cnt) ? xsc[(size_t)sc_row_idx * NCH] : 0.f;
        float xw_nxt = load_sc_mx(0);
        store_mx_stage(0, va_nxt, uw_nxt, xa_nxt, xw_nxt);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < COLS; k0 += 64, buf ^= 1) {
            const bool has_nxt = (k0 + 64 < COLS);
            if (has_nxt) {
                va_nxt = load_a_mx(k0 + 64);
                uw_nxt = load_w_mx(k0 + 64);
                xa_nxt = (tid < cnt) ? xsc[(size_t)sc_row_idx * NCH + ((k0 + 64) >> 7)] : 0.f;
                xw_nxt = load_sc_mx(k0 + 64);
            }
            compute_tile(buf);
            if (has_nxt) {
                store_mx_stage(buf ^ 1, va_nxt, uw_nxt, xa_nxt, xw_nxt);
                __syncthreads();
            }
        }
    } else {
        #pragma unroll 1
        for (int k0 = 0; k0 < COLS; k0 += 64) {
            if (lr < BM) {
                uint4 va = make_uint4(0u, 0u, 0u, 0u);
                if (lr < cnt) va = *reinterpret_cast<const uint4*>(xq + (size_t)s_aidx[lr] * COLS + k0 + lc);
                sa[0][kp0 + 0][lr] = static_cast<int32_t>(va.x);
                sa[0][kp0 + 1][lr] = static_cast<int32_t>(va.y);
                sa[0][kp0 + 2][lr] = static_cast<int32_t>(va.z);
                sa[0][kp0 + 3][lr] = static_cast<int32_t>(va.w);
            }
            if (tid < BM) {
                sxa[0][tid] = (tid < cnt) ? xsc[(size_t)s_aidx[tid] * NCH + (k0 >> 7)] : 0.f;
            }
            const int sbi = k0 >> 8;
            const int l0 = ((k0 & 255) >> 3) + lg * 2;
            SbRaw ra, rb;
            sb_load1(code, base, ROWS, COLS, wrow, sbi, l0, ra);
            sb_load1(code, base, ROWS, COLS, wrow, sbi, l0 + 1, rb);
            int w0, w1, w2, w3;
            float ws;
            if (code == DC_E8P) {
                sb_load2(DC_E8P, ra, e8p);
                sb_load2(DC_E8P, rb, e8p);
                const uint32_t sga = ra.a >> 8;
                const uint32_t sgb = rb.a >> 8;
                w0 = static_cast<int>(neg_bytes(ra.b, sign_mask4(sga & 0xFu)));
                w1 = static_cast<int>(neg_bytes(ra.c, sign_mask4((sga >> 4) & 0xFu)));
                w2 = static_cast<int>(neg_bytes(rb.b, sign_mask4(sgb & 0xFu)));
                w3 = static_cast<int>(neg_bytes(rb.c, sign_mask4((sgb >> 4) & 0xFu)));
                ws = ra.eff;
            } else {
                w0 = g906_s3_unpack4(ra.a & 0xFFu, ra.b & 0xFu);
                w1 = g906_s3_unpack4((ra.a >> 8) & 0xFFu, (ra.b >> 4) & 0xFu);
                w2 = g906_s3_unpack4(rb.a & 0xFFu, rb.b & 0xFu);
                w3 = g906_s3_unpack4((rb.a >> 8) & 0xFFu, (rb.b >> 4) & 0xFu);
                ws = 0.5f * ra.eff;
            }
            sw[0][kp0 + 0][lr] = w0;
            sw[0][kp0 + 1][lr] = w1;
            sw[0][kp0 + 2][lr] = w2;
            sw[0][kp0 + 3][lr] = w3;
            if (lg == 0) {
                sxw[0][0][lr] = ws;
                sxw[0][1][lr] = ws;
            }
            __syncthreads();
            compute_tile(0);
            __syncthreads();
        }
    }
    const int rn[4] = {r0 + tx * 2, r0 + tx * 2 + 1, r0 + tx * 2 + 32, r0 + tx * 2 + 33};
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        if (rm[i] >= cnt) continue;
        const size_t base_out = (size_t)s_pair[rm[i]] * ROWS;
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[base_out + rn[j]] = acc[i][j];
    }
    }
#endif
}

template <int BM>
__global__ void __launch_bounds__(256) k_expert_w1_g906_2d(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float* __restrict__ zs, const uint8_t* __restrict__ e8p,
    int K10, float* __restrict__ h) {
    g906_expert_2d_body<BM, true>(tab, order, wl_e, wl_s, wl_c, ng, zq, zs, e8p, K10, h);
}

template <int BM>
__global__ void __launch_bounds__(256) k_expert_w2_g906_2d(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
    float* __restrict__ y) {
    g906_expert_2d_body<BM, false>(tab, order, wl_e, wl_s, wl_c, ng, aq, asc, e8p, 1, y);
}
