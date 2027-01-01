// MIT
// Copyright (c) 2026 ElohimElElyon
//
#pragma once

// Optional WLoader adapters connecting no-bf16, no-fp8, no-fp4, and no-intq directly
// into no_wmma::gemm<Loader>, no_wmma::gemv_shfl<Loader>, and no_wmma::gemm_grouped<Loader>.
//
// Each loader stages 16 weights/thread into registers via LDG.128/64/32 and implements BOTH:
//   - store<SW_STRIDE>(sW_wr_ptr)  : 2D GEMM & Grouped-MoE (32x16 / 64x32 / 64x64)
//   - unpack_h2(half2 out[8])      : 1D SHFL_X GEMV (N=1..8, 0 SMEM, 0 barriers)
//
// Auto-detects available no-* headers via __has_include (pass -I<repo>/include).

#include "no_wmma.cuh"

#if __has_include("no_bf16.cuh")
#include "no_bf16.cuh"
#define NO_WMMA_HAS_NO_BF16 1
#endif

#if __has_include("no_fp8.cuh")
#include "no_fp8.cuh"
#define NO_WMMA_HAS_NO_FP8 1
#endif

#if __has_include("no_fp4.cuh")
#include "no_fp4.cuh"
#define NO_WMMA_HAS_NO_FP4 1
#endif

#if __has_include("no_intq.cuh")
#include "no_intq.cuh"
#define NO_WMMA_HAS_NO_INTQ 1
#endif

namespace no_wmma {

// ----------------------------------------------------------------------------
// 1. BF16 (row-major uint16_t W[M, K], ldw multiple of 8) -> 7-ALU noclamp
// ----------------------------------------------------------------------------
#if defined(NO_WMMA_HAS_NO_BF16)
struct Bf16WLoader {
    struct Params {
        const uint16_t * W;
        int              ldw;
    };
    const uint4 * cur_ptr;
    bool          valid;
    uint4         q0, q1;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        cur_ptr = valid ? reinterpret_cast<const uint4 *>(p.W + int64_t(row) * p.ldw + k0) : nullptr;
        q0      = make_uint4(0u, 0u, 0u, 0u);
        q1      = make_uint4(0u, 0u, 0u, 0u);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            q0 = __ldg(cur_ptr + 0);
            q1 = __ldg(cur_ptr + 1);
            cur_ptr += (bk >> 3);
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        out[0] = no_bf16x2_to_half2_noclamp(q0.x);
        out[1] = no_bf16x2_to_half2_noclamp(q0.y);
        out[2] = no_bf16x2_to_half2_noclamp(q0.z);
        out[3] = no_bf16x2_to_half2_noclamp(q0.w);
        out[4] = no_bf16x2_to_half2_noclamp(q1.x);
        out[5] = no_bf16x2_to_half2_noclamp(q1.y);
        out[6] = no_bf16x2_to_half2_noclamp(q1.z);
        out[7] = no_bf16x2_to_half2_noclamp(q1.w);
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * sW_wr_ptr) const {
        uint16_t * dst = reinterpret_cast<uint16_t *>(sW_wr_ptr);
        const uint32_t raw[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const half2 h = no_bf16x2_to_half2_noclamp(raw[i]);
            const uint32_t u = *reinterpret_cast<const uint32_t *>(&h);
            dst[(i * 2 + 0) * SW_STRIDE] = (uint16_t) (u);
            dst[(i * 2 + 1) * SW_STRIDE] = (uint16_t) (u >> 16);
        }
    }
};
#endif

// ----------------------------------------------------------------------------
// 2. FP8 E4M3FN (row-major uint8_t W[M, K], optional per-row float scales[M])
//    Fuses (row_scale * 256.0f) in init() -> 8 HMUL2/step instead of 16
//    (requires |row_scales[r]| <= 255.0f).
// ----------------------------------------------------------------------------
#if defined(NO_WMMA_HAS_NO_FP8)
struct Fp8RowWLoader {
    struct Params {
        const uint8_t * W;
        const float   * row_scales; // nullptr => unit scale 1.0f
        int             ldw;        // multiple of 16
    };
    const uint4 * cur_ptr;
    bool          valid;
    half2         sc256_h2;
    uint4         q;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid    = (row < M);
        cur_ptr  = valid ? reinterpret_cast<const uint4 *>(p.W + int64_t(row) * p.ldw + k0) : nullptr;
        const float sc = (valid && p.row_scales) ? __ldg(&p.row_scales[row]) : 1.0f;
        sc256_h2 = __float2half2_rn(sc * 256.0f);
        q        = make_uint4(0u, 0u, 0u, 0u);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            q = __ldg(cur_ptr);
            cur_ptr += (bk >> 4); // 16 bytes per uint4
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 lo, hi;
            no_fp8_e4m3x4_to_half2x2_raw_finite(w[i], lo, hi);
            out[i * 2 + 0] = __hmul2(lo, sc256_h2);
            out[i * 2 + 1] = __hmul2(hi, sc256_h2);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * sW_wr_ptr) const {
        uint16_t * dst = reinterpret_cast<uint16_t *>(sW_wr_ptr);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w[i], ev, od);
            ev = __hmul2(ev, sc256_h2);
            od = __hmul2(od, sc256_h2);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            dst[(i * 4 + 0) * SW_STRIDE] = (uint16_t) (ue);
            dst[(i * 4 + 1) * SW_STRIDE] = (uint16_t) (uo);
            dst[(i * 4 + 2) * SW_STRIDE] = (uint16_t) (ue >> 16);
            dst[(i * 4 + 3) * SW_STRIDE] = (uint16_t) (uo >> 16);
        }
    }
};

// ----------------------------------------------------------------------------
// 2b. OCP MXFP8 SoA (16B-aligned E4M3FN W[M, K] + E8M0 scales[M, K/32])
//     16 consecutive K elements always lie inside one 32-elem block (1 LDG.128 + 1 LDG.U8).
// ----------------------------------------------------------------------------
struct Mxfp8SoaWLoader {
    struct Params {
        const uint8_t * W;      // [M, K] row-major E4M3FN (16B-aligned rows)
        const uint8_t * scales; // [M, K/32] row-major E8M0 scales
        int             ldw;    // K (multiple of 32)
        int             lds;    // K / 32
    };
    const uint4   * cur_ptr;
    const uint8_t * sc_row;
    int             cur_k;
    bool            valid;
    uint8_t         e_sc;
    uint4           q;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        cur_ptr = valid ? reinterpret_cast<const uint4 *>(p.W + int64_t(row) * p.ldw + k0) : nullptr;
        sc_row  = valid ? (p.scales + int64_t(row) * p.lds) : nullptr;
        cur_k   = k0;
        e_sc    = 0u;
        q       = make_uint4(0u, 0u, 0u, 0u);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            q    = __ldg(cur_ptr);
            e_sc = __ldg(sc_row + (cur_k >> 5));
            cur_ptr += (bk >> 4);
            cur_k   += bk;
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        const half2 sc256 = no_fp8_e8m0_to_half2_mul256(e_sc);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            no_fp8_mxfp8x4_to_half2x2_finite(w[i], sc256, out[i * 2 + 0], out[i * 2 + 1]);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * sW_wr_ptr) const {
        const half2 sc256 = no_fp8_e8m0_to_half2_mul256(e_sc);
        uint16_t * dst = reinterpret_cast<uint16_t *>(sW_wr_ptr);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_fp8_mxfp8x4_to_half2x2_eo_finite(w[i], sc256, ev, od);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            dst[(i * 4 + 0) * SW_STRIDE] = (uint16_t) (ue);
            dst[(i * 4 + 1) * SW_STRIDE] = (uint16_t) (uo);
            dst[(i * 4 + 2) * SW_STRIDE] = (uint16_t) (ue >> 16);
            dst[(i * 4 + 3) * SW_STRIDE] = (uint16_t) (uo >> 16);
        }
    }
};

// ----------------------------------------------------------------------------
// 2c. OCP MXFP8 Zero-VRAM Super4 (super_mxfp8_x4: 132 B / 128 weights, 0% extra VRAM)
//     Groups 4 consecutive 33B blocks into 4B-aligned [e[4] + qs[128]] -> 4x LDG.32, 0 SHF.R.
// ----------------------------------------------------------------------------
struct alignas(4) super_mxfp8_x4 {
    uint8_t e[4];    // 4x E8M0 block scales (32 weights/block)
    uint8_t qs[128]; // 4x 32 E4M3FN weights
};
static_assert(sizeof(super_mxfp8_x4) == 132, "super_mxfp8_x4 size mismatch");

struct Mxfp8Super4WLoader {
    static constexpr bool kPrefer256x128 = false;
    struct Params {
        const super_mxfp8_x4 * W;   // [M, K/128] row-major super_mxfp8_x4
        int                    lds; // superblocks per row (K / 128)
    };
    const super_mxfp8_x4 * row_ptr;
    int                    cur_k;
    bool                   valid;
    uint8_t                e_sc;
    uint4                  q;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        row_ptr = valid ? (p.W + int64_t(row) * p.lds) : nullptr;
        cur_k   = k0;
        e_sc    = 0u;
        q       = make_uint4(0u, 0u, 0u, 0u);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            const super_mxfp8_x4 * sp = row_ptr + (cur_k >> 7);
            e_sc = __ldg(&sp->e[(cur_k >> 5) & 3]);
            const uint32_t * qp = reinterpret_cast<const uint32_t *>(sp->qs + (cur_k & 127));
            q = make_uint4(__ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3));
            cur_k += bk;
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        const half2 sc256 = no_fp8_e8m0_to_half2_mul256(e_sc);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            no_fp8_mxfp8x4_to_half2x2_finite(w[i], sc256, out[i * 2 + 0], out[i * 2 + 1]);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * sW_wr_ptr) const {
        const half2 sc256 = no_fp8_e8m0_to_half2_mul256(e_sc);
        uint16_t * dst = reinterpret_cast<uint16_t *>(sW_wr_ptr);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_fp8_mxfp8x4_to_half2x2_eo_finite(w[i], sc256, ev, od);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            dst[(i * 4 + 0) * SW_STRIDE] = (uint16_t) (ue);
            dst[(i * 4 + 1) * SW_STRIDE] = (uint16_t) (uo);
            dst[(i * 4 + 2) * SW_STRIDE] = (uint16_t) (ue >> 16);
            dst[(i * 4 + 3) * SW_STRIDE] = (uint16_t) (uo >> 16);
        }
    }
};
#endif

// ----------------------------------------------------------------------------
// 3. NVFP4 E2M1 block-16 (packed qs[M, K/2] + UE4M3 scales[M, K/16])
//    Byte layout per 16-elem block: lo nibbles = elems 0..7, hi nibbles = elems 8..15.
// ----------------------------------------------------------------------------
#if defined(NO_WMMA_HAS_NO_FP4)
struct Nvfp4B16WLoader {
    struct Params {
        const uint8_t * qs;     // [M, K/2] packed 2 nibbles/byte
        const uint8_t * scales; // [M, K/16] UE4M3 scales
        int             ldq;    // K / 2 (multiple of 8)
        int             lds;    // K / 16
    };
    const uint2   * cur_q;
    const uint8_t * cur_s;
    bool            valid;
    uint2           q;
    uint8_t         sc_b;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid = (row < M);
        cur_q = valid ? reinterpret_cast<const uint2 *>(p.qs + int64_t(row) * p.ldq + (k0 >> 1)) : nullptr;
        cur_s = valid ? (p.scales + int64_t(row) * p.lds + (k0 >> 4)) : nullptr;
        q     = make_uint2(0u, 0u);
        sc_b  = 0u;
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            q     = __ldg(cur_q);
            sc_b  = __ldg(cur_s);
            cur_q += (bk >> 4); // 16 nibbles = 8 bytes = 1 uint2
            cur_s += (bk >> 4); // 1 scale per 16 weights
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        constexpr uint32_t k16384 = 0x74007400u;
        const half2 h16k = *reinterpret_cast<const half2 *>(&k16384);
        const half2 sc   = __float2half2_rn(no_fp4_ue4m3_to_float(sc_b));
        half2 l0, l1, h0, h1;
        no_fp4_e2m1x8_to_half2x4_raw(q.x, l0, l1, h0, h1);
        out[0] = __hmul2(__hmul2(l0, h16k), sc);
        out[1] = __hmul2(__hmul2(l1, h16k), sc);
        out[4] = __hmul2(__hmul2(h0, h16k), sc);
        out[5] = __hmul2(__hmul2(h1, h16k), sc);
        no_fp4_e2m1x8_to_half2x4_raw(q.y, l0, l1, h0, h1);
        out[2] = __hmul2(__hmul2(l0, h16k), sc);
        out[3] = __hmul2(__hmul2(l1, h16k), sc);
        out[6] = __hmul2(__hmul2(h0, h16k), sc);
        out[7] = __hmul2(__hmul2(h1, h16k), sc);
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * sW_wr_ptr) const {
        constexpr uint32_t k16384 = 0x74007400u;
        const half2 h16k = *reinterpret_cast<const half2 *>(&k16384);
        const half2 sc   = __float2half2_rn(no_fp4_ue4m3_to_float(sc_b));
        uint16_t * dst = reinterpret_cast<uint16_t *>(sW_wr_ptr);
        const uint32_t w[2] = { q.x, q.y };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            half2 le, lo, he, ho;
            no_fp4_e2m1x8_to_half2x4_eo_raw(w[i], le, lo, he, ho);
            le = __hmul2(__hmul2(le, h16k), sc);
            lo = __hmul2(__hmul2(lo, h16k), sc);
            he = __hmul2(__hmul2(he, h16k), sc);
            ho = __hmul2(__hmul2(ho, h16k), sc);
            const uint32_t ule = *reinterpret_cast<const uint32_t *>(&le);
            const uint32_t ulo = *reinterpret_cast<const uint32_t *>(&lo);
            const uint32_t uhe = *reinterpret_cast<const uint32_t *>(&he);
            const uint32_t uho = *reinterpret_cast<const uint32_t *>(&ho);
            dst[(0 + i * 4 + 0) * SW_STRIDE] = (uint16_t) (ule);
            dst[(0 + i * 4 + 1) * SW_STRIDE] = (uint16_t) (ulo);
            dst[(0 + i * 4 + 2) * SW_STRIDE] = (uint16_t) (ule >> 16);
            dst[(0 + i * 4 + 3) * SW_STRIDE] = (uint16_t) (ulo >> 16);
            dst[(8 + i * 4 + 0) * SW_STRIDE] = (uint16_t) (uhe);
            dst[(8 + i * 4 + 1) * SW_STRIDE] = (uint16_t) (uho);
            dst[(8 + i * 4 + 2) * SW_STRIDE] = (uint16_t) (uhe >> 16);
            dst[(8 + i * 4 + 3) * SW_STRIDE] = (uint16_t) (uho >> 16);
        }
    }
};
#endif

// ----------------------------------------------------------------------------
// 4. Signed INT8 (row-major int8_t W[M, K], optional per-row float scales[M])
//    Uses 3-ALU PRMT subnormal unpack (* 2^-24), in-order for unpack_h2 (-8 PRMT).
// ----------------------------------------------------------------------------
#if defined(NO_WMMA_HAS_NO_INTQ)
struct Int8RowWLoader {
    struct Params {
        const int8_t * W;
        const float  * row_scales; // nullptr => unit scale 1.0f
        int            ldw;        // multiple of 16
    };
    const uint4 * cur_ptr;
    bool          valid;
    half2         sc_a;
    half2         sc_b;
    uint4         q;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        cur_ptr = valid ? reinterpret_cast<const uint4 *>(p.W + int64_t(row) * p.ldw + k0) : nullptr;
        const float sc = (valid && p.row_scales) ? __ldg(&p.row_scales[row]) : 1.0f;
        // (u * 2^-24) * 32768 * (512 * sc) - 128 * sc = (u - 128) * sc = q * sc
        sc_a = __float2half2_rn(512.0f * sc);
        sc_b = __float2half2_rn(-128.0f * sc);
        q    = make_uint4(0u, 0u, 0u, 0u);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            q = __ldg(cur_ptr);
            cur_ptr += (bk >> 4);
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        constexpr uint32_t k32768 = 0x78007800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 h01, h23;
            no_int8x4_to_half2x2_sub_p24_io_raw(w[i], h01, h23);
            out[i * 2 + 0] = __hfma2(__hmul2(h01, h32k), sc_a, sc_b);
            out[i * 2 + 1] = __hfma2(__hmul2(h23, h32k), sc_a, sc_b);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * sW_wr_ptr) const {
        constexpr uint32_t k32768 = 0x78007800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        uint16_t * dst = reinterpret_cast<uint16_t *>(sW_wr_ptr);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_int8x4_to_half2x2_sub_p24_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            dst[(i * 4 + 0) * SW_STRIDE] = (uint16_t) (ue);
            dst[(i * 4 + 1) * SW_STRIDE] = (uint16_t) (uo);
            dst[(i * 4 + 2) * SW_STRIDE] = (uint16_t) (ue >> 16);
            dst[(i * 4 + 3) * SW_STRIDE] = (uint16_t) (uo >> 16);
        }
    }
};

namespace loader_detail {
// 2-byte-aligned 16-byte load via 4-5x LDG.32 + 4x __funnelshift_r (replaces 8x LDG.U16).
__device__ __forceinline__ uint4 load_16b_align2(const uint8_t * qp) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(qp);
    const uint32_t sh    = static_cast<uint32_t>((addr & 3u) << 3); // 0 or 16
    const uint32_t * p32 = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
    const uint32_t w0    = __ldg(p32 + 0);
    const uint32_t w1    = __ldg(p32 + 1);
    const uint32_t w2    = __ldg(p32 + 2);
    const uint32_t w3    = __ldg(p32 + 3);
    const uint32_t w4    = (sh != 0u) ? __ldg(p32 + 4) : 0u;
    return make_uint4(
        __funnelshift_r(w0, w1, sh),
        __funnelshift_r(w1, w2, sh),
        __funnelshift_r(w2, w3, sh),
        __funnelshift_r(w3, w4, sh));
}
} // namespace loader_detail

// ----------------------------------------------------------------------------
// 5. ggml Q8_0 (34B/32 weights: half d + int8_t qs[32])
//    Uses 4-5x LDG.32+SHF.R, pure half2 scale (0 F32/CVT), and in-order PRMT.
// ----------------------------------------------------------------------------
struct Q8_0WLoader {
    static constexpr bool kPrefer256x128 = false;
    struct Params {
        const uint8_t * W;              // row-major array of 34-byte block_q8_0
        int             stride_w_bytes; // (K / 32) * 34
    };
    const uint8_t * row_ptr;
    int             cur_k;
    bool            valid;
    uint4           q;
    half            d_h;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        row_ptr = valid ? (p.W + int64_t(row) * p.stride_w_bytes) : nullptr;
        cur_k   = k0;
        q       = make_uint4(0u, 0u, 0u, 0u);
        d_h     = __float2half(0.0f);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            const uint8_t * bp = row_ptr + (cur_k >> 5) * 34;
            d_h = __ldg(reinterpret_cast<const half *>(bp));
            const uint8_t * qp = bp + 2 + ((cur_k & 16) ? 16 : 0);
            q = loader_detail::load_16b_align2(qp);
            cur_k += bk;
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        constexpr uint32_t k32768 = 0x78007800u;
        constexpr uint32_t k512   = 0x60006000u;
        constexpr uint32_t kN128  = 0xD800D800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const half2 dh2  = __half2half2(d_h);
        const half2 sc_a = __hmul2(dh2, *reinterpret_cast<const half2 *>(&k512));
        const half2 sc_b = __hmul2(dh2, *reinterpret_cast<const half2 *>(&kN128));
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 h01, h23;
            no_int8x4_to_half2x2_sub_p24_io_raw(w[i], h01, h23);
            out[i * 2 + 0] = __hfma2(__hmul2(h01, h32k), sc_a, sc_b);
            out[i * 2 + 1] = __hfma2(__hmul2(h23, h32k), sc_a, sc_b);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * sW_wr_ptr) const {
        constexpr uint32_t k32768 = 0x78007800u;
        constexpr uint32_t k512   = 0x60006000u;
        constexpr uint32_t kN128  = 0xD800D800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const half2 dh2  = __half2half2(d_h);
        const half2 sc_a = __hmul2(dh2, *reinterpret_cast<const half2 *>(&k512));
        const half2 sc_b = __hmul2(dh2, *reinterpret_cast<const half2 *>(&kN128));
        uint16_t * dst = reinterpret_cast<uint16_t *>(sW_wr_ptr);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_int8x4_to_half2x2_sub_p24_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            dst[(i * 4 + 0) * SW_STRIDE] = (uint16_t) (ue);
            dst[(i * 4 + 1) * SW_STRIDE] = (uint16_t) (uo);
            dst[(i * 4 + 2) * SW_STRIDE] = (uint16_t) (ue >> 16);
            dst[(i * 4 + 3) * SW_STRIDE] = (uint16_t) (uo >> 16);
        }
    }
};

// ----------------------------------------------------------------------------
// 6. ggml Q4_0 (18B/32 weights: half d + uint8_t qs[16]; lo=0..15, hi=16..31)
//    Uses 4-5x LDG.32+SHF.R, pure half2 scale (0 F32/CVT), and subnormal unpack.
// ----------------------------------------------------------------------------
struct Q4_0WLoader {
    static constexpr bool kPrefer256x128 = false;
    struct Params {
        const uint8_t * W;              // row-major array of 18-byte block_q4_0
        int             stride_w_bytes; // (K / 32) * 18
    };
    const uint8_t * row_ptr;
    int             cur_k;
    bool            valid;
    bool            is_hi;
    uint4           q;
    half            d_h;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        row_ptr = valid ? (p.W + int64_t(row) * p.stride_w_bytes) : nullptr;
        cur_k   = k0;
        is_hi   = false;
        q       = make_uint4(0u, 0u, 0u, 0u);
        d_h     = __float2half(0.0f);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            const uint8_t * bp = row_ptr + (cur_k >> 5) * 18;
            d_h   = __ldg(reinterpret_cast<const half *>(bp));
            is_hi = ((cur_k & 16) != 0);
            q     = loader_detail::load_16b_align2(bp + 2);
            cur_k += bk;
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        constexpr uint32_t k32768 = 0x78007800u;
        constexpr uint32_t k8     = 0x48004800u;
        constexpr uint32_t kN8    = 0xC800C800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const half2 dh2  = __half2half2(d_h);
        const half2 sc_a = __hmul2(dh2, *reinterpret_cast<const half2 *>(&k8));
        const half2 sc_b = __hmul2(dh2, *reinterpret_cast<const half2 *>(&kN8));
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            if (!is_hi) no_int4x4_lo_to_half2x2_sub_raw(w[i], ev, od);
            else        no_int4x4_hi_to_half2x2_sub_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            const uint32_t r0 = __byte_perm(ue, uo, 0x5410u);
            const uint32_t r1 = __byte_perm(ue, uo, 0x7632u);
            out[i * 2 + 0] = *reinterpret_cast<const half2 *>(&r0);
            out[i * 2 + 1] = *reinterpret_cast<const half2 *>(&r1);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * sW_wr_ptr) const {
        constexpr uint32_t k32768 = 0x78007800u;
        constexpr uint32_t k8     = 0x48004800u;
        constexpr uint32_t kN8    = 0xC800C800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const half2 dh2  = __half2half2(d_h);
        const half2 sc_a = __hmul2(dh2, *reinterpret_cast<const half2 *>(&k8));
        const half2 sc_b = __hmul2(dh2, *reinterpret_cast<const half2 *>(&kN8));
        uint16_t * dst = reinterpret_cast<uint16_t *>(sW_wr_ptr);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            if (!is_hi) no_int4x4_lo_to_half2x2_sub_raw(w[i], ev, od);
            else        no_int4x4_hi_to_half2x2_sub_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            dst[(i * 4 + 0) * SW_STRIDE] = (uint16_t) (ue);
            dst[(i * 4 + 1) * SW_STRIDE] = (uint16_t) (uo);
            dst[(i * 4 + 2) * SW_STRIDE] = (uint16_t) (ue >> 16);
            dst[(i * 4 + 3) * SW_STRIDE] = (uint16_t) (uo >> 16);
        }
    }
};
#endif

} // namespace no_wmma
