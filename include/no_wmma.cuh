// MIT
// Copyright (c) 2026 ElohimElElyon
//
// Pure-HFMA2 FP16/BF16/FP8/FP4/INTQ GEMM, SHFL GEMV, and Grouped-MoE for GP100 (sm_60).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <atomic>
#include <type_traits>

// no-wmma: Software warp-register GEMM (WMMA alternative) using HFMA2 for GP100 (sm_60)
// and other SIMT FP16x2 GPUs without Tensor Cores.
//
// Key idea:
//   - Only the weight/A tile (sW[2][BK][BM + 8]) goes through shared memory (1-way LDS.128/64).
//   - The activation/B tile (Y) stays 100% in registers across warp lanes and is broadcast
//     via __shfl_sync + PTX fma.rn.f16x2 (.H0_H0 / .H1_H1) modifiers.
//   - Auto-routed across the entire N=1..inf spectrum (0 spills across all kernels):
//       * N=1..8     : 1D SHFL_X (K_LANES=16, 0 SMEM, 0 BAR -> ~575 GB/s N=1 [~79% of 732 GB/s spec], 4.18 TF N=8)
//       * N=9..16    : 32x16x32  (1-warp, 0 BAR, 5.1 KB SMEM -> 4.54 TF)
//       * N=17..32   : 64x32x32  (4-warp, 9.2 KB SMEM -> 8.61 TF)
//       * N=33..96   : 64x64x32  (4-warp, 9.2 KB SMEM -> 13.5-14.4 TF; Stream-K / 2D)
//       * N>96       : 64x128x32 (4-warp, 3 CTAs/SM) or 128x128 FP32-acc (N>=1024)
//       * Fast FP16  : 256x128 (pure HFMA2, 16.4-17.3 TF) / SK128 (half2->FP32 fixup, 12-14+ TF)
//   - Precision, determinism & CUDA Graphs:
//       * Stream-K uses fixed-order FP32 workspace fixup with self-resetting flags
//         (zero atomic RED on D, zero per-launch cudaMemset; bit-exact for fixed (M, N, K, num_sms, route);
//          note: not batch-size invariant across different N/routes).
//       * CUDA Graph capture: pass an explicit per-graph/stream Workspace pre-sized via ensure() BEFORE
//         cudaStreamBeginCapture (the default implicit per-(dev,stream) pool may allocate on first use).
//       * gemm / gemm_f16 / gemm_f16_to_f16 / gemm_f16_to_f16_safe : periodic FP32 flush every
//         K_FLUSH=256 (NMSE ~5e-6; prevents cross-chunk overflow/stagnation; individual products or
//         sums within a single 256-K chunk still accumulate in FP16).
//       * gemm_fast / gemm_f16_to_f16_fast : explicit opt-in pure FP16 accumulation (256x128 / SK128)
//         for zero-mean LLM weights where peak 16-17 TF matters.
//   - Custom quantized formats (no-fp4, no-fp8, no-bf16, no-intq) plug in via WLoader.

namespace no_wmma {

// Dual HFMA2 outer-product step:
//   c0 += w_m2 * (y_n2.lo, y_n2.lo)   -> SASS HFMA2 ..., R_y.H0_H0
//   c1 += w_m2 * (y_n2.hi, y_n2.hi)   -> SASS HFMA2 ..., R_y.H1_H1
static __device__ __forceinline__ void hfma2_h0h1(
        uint32_t & c0, uint32_t & c1, uint32_t w_m2, uint32_t y_n2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        ".reg .b32 y00, y11;\n\t"
        "mov.b32 {h0, h1}, %3;\n\t"
        "mov.b32 y00, {h0, h0};\n\t"
        "mov.b32 y11, {h1, h1};\n\t"
        "fma.rn.f16x2 %0, %2, y00, %0;\n\t"
        "fma.rn.f16x2 %1, %2, y11, %1;\n\t"
        "}"
        : "+r"(c0), "+r"(c1) : "r"(w_m2), "r"(y_n2));
#else
    const half2 w  = *reinterpret_cast<const half2 *>(&w_m2);
    const half2 y  = *reinterpret_cast<const half2 *>(&y_n2);
    half2 a0 = __hfma2(w, __low2half2(y),  *reinterpret_cast<const half2 *>(&c0));
    half2 a1 = __hfma2(w, __high2half2(y), *reinterpret_cast<const half2 *>(&c1));
    c0 = *reinterpret_cast<const uint32_t *>(&a0);
    c1 = *reinterpret_cast<const uint32_t *>(&a1);
#endif
}

// Grouped 4-row / 2-row dual-HFMA2 outer-product steps:
// Unpacks y_n2 once into {h0, h1} and issues all .H0_H0 before .H1_H1 so sm_60 pins y in the .reuse cache.
static __device__ __forceinline__ void hfma2_h0h1_x4(
        uint32_t & c00, uint32_t & c10, uint32_t & c20, uint32_t & c30,
        uint32_t & c01, uint32_t & c11, uint32_t & c21, uint32_t & c31,
        uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t y_n2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        ".reg .b32 y00, y11;\n\t"
        "mov.b32 {h0, h1}, %12;\n\t"
        "mov.b32 y00, {h0, h0};\n\t"
        "mov.b32 y11, {h1, h1};\n\t"
        "fma.rn.f16x2 %0, %8,  y00, %0;\n\t"
        "fma.rn.f16x2 %1, %9,  y00, %1;\n\t"
        "fma.rn.f16x2 %2, %10, y00, %2;\n\t"
        "fma.rn.f16x2 %3, %11, y00, %3;\n\t"
        "fma.rn.f16x2 %4, %8,  y11, %4;\n\t"
        "fma.rn.f16x2 %5, %9,  y11, %5;\n\t"
        "fma.rn.f16x2 %6, %10, y11, %6;\n\t"
        "fma.rn.f16x2 %7, %11, y11, %7;\n\t"
        "}"
        : "+r"(c00), "+r"(c10), "+r"(c20), "+r"(c30),
          "+r"(c01), "+r"(c11), "+r"(c21), "+r"(c31)
        : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(y_n2));
#else
    hfma2_h0h1(c00, c01, w0, y_n2); hfma2_h0h1(c10, c11, w1, y_n2);
    hfma2_h0h1(c20, c21, w2, y_n2); hfma2_h0h1(c30, c31, w3, y_n2);
#endif
}

static __device__ __forceinline__ void hfma2_h0h1_x2(
        uint32_t & c00, uint32_t & c10,
        uint32_t & c01, uint32_t & c11,
        uint32_t w0, uint32_t w1, uint32_t y_n2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        ".reg .b32 y00, y11;\n\t"
        "mov.b32 {h0, h1}, %6;\n\t"
        "mov.b32 y00, {h0, h0};\n\t"
        "mov.b32 y11, {h1, h1};\n\t"
        "fma.rn.f16x2 %0, %4, y00, %0;\n\t"
        "fma.rn.f16x2 %1, %5, y00, %1;\n\t"
        "fma.rn.f16x2 %2, %4, y11, %2;\n\t"
        "fma.rn.f16x2 %3, %5, y11, %3;\n\t"
        "}"
        : "+r"(c00), "+r"(c10), "+r"(c01), "+r"(c11)
        : "r"(w0), "r"(w1), "r"(y_n2));
#else
    hfma2_h0h1(c00, c01, w0, y_n2); hfma2_h0h1(c10, c11, w1, y_n2);
#endif
}

// L2-coherent volatile loads (PTX .volatile -> SASS LDG.E.CV on sm_60: bypasses L1 and prevents
// ptxas from hoisting or deleting single-thread spin-wait loops).
static __device__ __forceinline__ int ld_global_cv_s32(const int * addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    int v;
    asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile int *>(addr);
#endif
}

static __device__ __forceinline__ uint32_t ld_global_cv_u32(const uint32_t * addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t *>(addr);
#endif
}

static __device__ __forceinline__ float ld_global_cv_f32(const float * addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    float v;
    asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(addr) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile float *>(addr);
#endif
}

// Interleave two 8-half columns (y0, y1) loaded as uint4 into 8 packed (y0[k], y1[k]) half2 pairs.
static __device__ __forceinline__ void pack_pair_k8(
        uint4 y0, uint4 y1, uint32_t out[8]) {
    const uint32_t a[4] = { y0.x, y0.y, y0.z, y0.w };
    const uint32_t b[4] = { y1.x, y1.y, y1.z, y1.w };
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        out[t * 2 + 0] = __byte_perm(a[t], b[t], 0x5410);
        out[t * 2 + 1] = __byte_perm(a[t], b[t], 0x7632);
    }
}

// Interleave two 4-half columns (y0, y1) loaded as uint2 into 4 packed (y0[k], y1[k]) half2 pairs.
static __device__ __forceinline__ void pack_pair_k4(
        uint2 y0, uint2 y1, uint32_t out[4]) {
    out[0] = __byte_perm(y0.x, y1.x, 0x5410);
    out[1] = __byte_perm(y0.x, y1.x, 0x7632);
    out[2] = __byte_perm(y0.y, y1.y, 0x5410);
    out[3] = __byte_perm(y0.y, y1.y, 0x7632);
}

// Core Reg-Y K-tile MMA (pre-offset pointer form: sW_rd_ptr = &sW[st][0][tm_base]):
//   - conflict-free uint4 LDS.128 for TM2=4 (BM=64) or uint2 LDS.64 for TM2=2 (BM=32)
//   - y_reg: [K_PER_LANE] register-resident Y pairs owned by this lane
//   - h_acc: [TM2][TN] FP16x2 accumulators (2*TM2 rows x TN columns per thread)
template <int BK, int TN, int PAIRS, int K_PER_LANE, int SW_STRIDE, int TM2 = 4>
static __device__ __forceinline__ void mma_k_tile_ptr(
        const half * sW_rd_ptr,
        int ln,
        const uint32_t * __restrict__ y_reg,
        uint32_t h_acc[TM2][TN]) {
    static_assert(TM2 == 2 || TM2 == 4, "TM2 must be 2 (BM=32) or 4 (BM=64)");
    constexpr int TN2 = TN / 2;
    using WFrag = typename std::conditional<TM2 == 4, uint4, uint2>::type;
    WFrag wr[2];
    uint32_t yp[2][TN2];
    wr[0] = *reinterpret_cast<const WFrag *>(sW_rd_ptr);
#pragma unroll
    for (int p = 0; p < TN2; ++p) {
        yp[0][p] = __shfl_sync(0xffffffffu, y_reg[0], ln * TN2 + p);
    }
#pragma unroll
    for (int k = 0; k < BK; ++k) {
        const int sc = k & 1;
        const int sn = sc ^ 1;
        if (k + 1 < BK) {
            wr[sn] = *reinterpret_cast<const WFrag *>(sW_rd_ptr + (k + 1) * SW_STRIDE);
            const uint32_t y_next = y_reg[(k + 1) & (K_PER_LANE - 1)];
            const int kg_next = (k + 1) / K_PER_LANE;
#pragma unroll
            for (int p = 0; p < TN2; ++p) {
                yp[sn][p] = __shfl_sync(0xffffffffu, y_next, kg_next * PAIRS + ln * TN2 + p);
            }
        }
        uint32_t wv[TM2];
        if constexpr (TM2 == 4) {
            wv[0] = wr[sc].x; wv[1] = wr[sc].y; wv[2] = wr[sc].z; wv[3] = wr[sc].w;
        } else {
            wv[0] = wr[sc].x; wv[1] = wr[sc].y;
        }
#pragma unroll
        for (int p = 0; p < TN2; ++p) {
            if constexpr (TM2 == 4) {
                hfma2_h0h1_x4(
                    h_acc[0][p * 2 + 0], h_acc[1][p * 2 + 0], h_acc[2][p * 2 + 0], h_acc[3][p * 2 + 0],
                    h_acc[0][p * 2 + 1], h_acc[1][p * 2 + 1], h_acc[2][p * 2 + 1], h_acc[3][p * 2 + 1],
                    wv[0], wv[1], wv[2], wv[3], yp[sc][p]);
            } else {
                hfma2_h0h1_x2(
                    h_acc[0][p * 2 + 0], h_acc[1][p * 2 + 0],
                    h_acc[0][p * 2 + 1], h_acc[1][p * 2 + 1],
                    wv[0], wv[1], yp[sc][p]);
            }
        }
    }
}

// Flush FP16x2 tile accumulators into FP32 and zero h_acc.
template <int TN, int TM2 = 4>
static __device__ __forceinline__ void flush_f32_unscaled(
        uint32_t h_acc[TM2][TN],
        float    f_acc[TM2 * 2][TN]) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll
        for (int i = 0; i < TM2; ++i) {
            const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
            f_acc[i * 2 + 0][j] += f2.x;
            f_acc[i * 2 + 1][j] += f2.y;
            h_acc[i][j] = 0u;
        }
    }
}

// Default 16-half/thread WLoader for row-major FP16 weights W[M, K] (ldw multiple of 8).
struct Fp16WLoader {
    struct Params {
        const half * W;
        int          ldw;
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
            cur_ptr += (bk >> 3); // 8 halves per uint4
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * sW_wr_ptr) const {
        // Pure register bit-extract (no local address taken -> eliminates spurious MEMBAR.CTA).
        uint16_t * dst = reinterpret_cast<uint16_t *>(sW_wr_ptr);
        dst[ 0 * SW_STRIDE] = (uint16_t) (q0.x);        dst[ 1 * SW_STRIDE] = (uint16_t) (q0.x >> 16);
        dst[ 2 * SW_STRIDE] = (uint16_t) (q0.y);        dst[ 3 * SW_STRIDE] = (uint16_t) (q0.y >> 16);
        dst[ 4 * SW_STRIDE] = (uint16_t) (q0.z);        dst[ 5 * SW_STRIDE] = (uint16_t) (q0.z >> 16);
        dst[ 6 * SW_STRIDE] = (uint16_t) (q0.w);        dst[ 7 * SW_STRIDE] = (uint16_t) (q0.w >> 16);
        dst[ 8 * SW_STRIDE] = (uint16_t) (q1.x);        dst[ 9 * SW_STRIDE] = (uint16_t) (q1.x >> 16);
        dst[10 * SW_STRIDE] = (uint16_t) (q1.y);        dst[11 * SW_STRIDE] = (uint16_t) (q1.y >> 16);
        dst[12 * SW_STRIDE] = (uint16_t) (q1.z);        dst[13 * SW_STRIDE] = (uint16_t) (q1.z >> 16);
        dst[14 * SW_STRIDE] = (uint16_t) (q1.w);        dst[15 * SW_STRIDE] = (uint16_t) (q1.w >> 16);
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        const half2 * p0 = reinterpret_cast<const half2 *>(&q0);
        const half2 * p1 = reinterpret_cast<const half2 *>(&q1);
        out[0] = p0[0]; out[1] = p0[1]; out[2] = p0[2]; out[3] = p0[3];
        out[4] = p1[0]; out[5] = p1[1]; out[6] = p1[2]; out[7] = p1[3];
    }
};

// Granlund-Montgomery unsigned 32-bit fast divider (3-4 ALU ops on sm_60, zero div.s64 / CAL __divdi3).
struct FastDivU32 {
    uint32_t d;
    uint32_t mul;
    uint32_t shr;

    static inline FastDivU32 make(uint32_t d) {
        FastDivU32 f{ d, 0u, 0u };
        if (d <= 1u) return f;
        const uint32_t l = 32u - (uint32_t) __builtin_clz(d - 1u);
        const uint64_t m = ((1ULL << (32u + l)) + d - 1ULL) / d;
        f.mul = (uint32_t) (m - (1ULL << 32));
        f.shr = l;
        return f;
    }

    __device__ __host__ __forceinline__ uint32_t div(uint32_t x) const {
        if (d <= 1u) return x;
#if defined(__CUDA_ARCH__)
        const uint32_t t = __umulhi(x, mul);
#else
        const uint32_t t = (uint32_t) (((uint64_t) x * mul) >> 32);
#endif
        return (((x - t) >> 1) + t) >> (shr - 1u);
    }
};

// Host-precomputed Stream-K work partitioner:
//   work_start(b) = floor(total_work * b / n_ctas) = q * b + floor((r * b) / n_ctas)
// Eliminates all 64-bit divisions (and ABI stack spills) from Stream-K kernels.
struct SkSchedule {
    int        q;
    int        r;
    FastDivU32 fd_ctas;

    static inline SkSchedule make(int total_work, int n_ctas) {
        if (n_ctas <= 0) return { 0, 0, FastDivU32::make(1u) };
        return { total_work / n_ctas, total_work % n_ctas, FastDivU32::make((uint32_t) n_ctas) };
    }

    __device__ __forceinline__ int work_start(int b) const {
        return q * b + (int) fd_ctas.div((uint32_t) r * (uint32_t) b);
    }

    __device__ __forceinline__ int first_helper(int b, int t_lo) const {
        int lo = 0, hi = b;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (work_start(mid + 1) <= t_lo) lo = mid + 1;
            else                             hi = mid;
        }
        return lo;
    }
};

// Reusable Stream-K fixup workspace (allocated once, self-resetting flags -> zero per-launch memset).
// For CUDA Graph capture, allocate a dedicated Workspace per graph/stream via ensure(..., stream) BEFORE capture.
struct Workspace {
    float * partials       = nullptr;
    int   * flags          = nullptr;
    size_t  partial_floats = 0;
    int     max_ctas       = 0;

    cudaError_t ensure(size_t need_floats, int need_ctas, cudaStream_t stream = 0) {
        if (partial_floats >= need_floats && max_ctas >= need_ctas) return cudaSuccess;
        release();
        const size_t alloc_floats = (need_floats < 1376256u) ? 1376256u : need_floats; // >= 168 * 64*128 (~5.5 MB; SK128 uses 3.67 MB)
        const int    alloc_ctas   = (need_ctas < 672) ? 672 : need_ctas;
        cudaError_t e = cudaMalloc(&partials, alloc_floats * sizeof(float));
        if (e != cudaSuccess) return e;
        e = cudaMalloc(&flags, (size_t) alloc_ctas * sizeof(int));
        if (e != cudaSuccess) {
            cudaFree(partials);
            partials = nullptr;
            return e;
        }
        e = cudaMemsetAsync(flags, 0, (size_t) alloc_ctas * sizeof(int), stream);
        if (e != cudaSuccess) {
            release();
            return e;
        }
        partial_floats = alloc_floats;
        max_ctas       = alloc_ctas;
        return cudaSuccess;
    }

    void release() {
        if (partials) { cudaFree(partials); partials = nullptr; }
        if (flags)    { cudaFree(flags);    flags    = nullptr; }
        partial_floats = 0;
        max_ctas       = 0;
    }
};

namespace detail {
template <typename T, typename = void>
struct has_unpack_h2 : std::false_type {};
template <typename T>
struct has_unpack_h2<T, std::void_t<decltype(std::declval<const T &>().unpack_h2(std::declval<half2(&)[8]>()))>>
    : std::true_type {};

template <typename T, typename = void>
struct prefer_256x128 : std::true_type {};
template <typename T>
struct prefer_256x128<T, std::void_t<decltype(T::kPrefer256x128)>>
    : std::integral_constant<bool, T::kPrefer256x128> {};

template <typename T>
inline cudaError_t zero_out_2d(T * D, int M, int N, int ldc, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return cudaSuccess;
    if (ldc == M) {
        return cudaMemsetAsync(D, 0, (size_t) N * (size_t) M * sizeof(T), stream);
    }
    return cudaMemset2DAsync(D, (size_t) ldc * sizeof(T), 0, (size_t) M * sizeof(T), (size_t) N, stream);
}

inline int resolve_num_sms(int num_sms) {
    if (num_sms > 0) return num_sms;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 56;
    static int cache[64] = {};
    if (cache[dev] == 0) {
        int sms = 56;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            cache[dev] = sms;
        } else {
            return 56;
        }
    }
    return cache[dev];
}

template <auto KernelFn>
inline int clamp_ctas_per_sm(int thr, int mc) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return mc;
    static int cache[64] = {};
    int occ = cache[dev];
    if (occ == 0) {
        int max_blk = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, KernelFn, thr, 0) == cudaSuccess && max_blk > 0) {
            occ = max_blk;
        } else {
            occ = mc;
        }
        cache[dev] = occ;
    }
    return (occ < mc) ? occ : mc;
}

inline int pick_sk128_ctas(int t128, int k_tiles, int max_ctas, int num_sms) {
    const int tw  = t128 * k_tiles;
    const int cap = (t128 * 3 < num_sms) ? num_sms : max_ctas;
    int c = (tw < cap) ? tw : cap;
    return (c > 0) ? c : 1;
}

inline cudaError_t acquire_workspace(
        Workspace * user_ws, cudaStream_t stream,
        size_t need_floats, int need_ctas,
        float * & out_partials, int * & out_flags) {
    if (user_ws != nullptr) {
        cudaError_t e = user_ws->ensure(need_floats, need_ctas, stream);
        if (e != cudaSuccess) return e;
        out_partials = user_ws->partials;
        out_flags    = user_ws->flags;
        return cudaSuccess;
    }
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;

    struct Slot {
        int          dev    = -1;
        cudaStream_t stream = nullptr;
        uint64_t     tick   = 0;
        Workspace    ws;
    };
    static constexpr int kMaxSlots = 16;
    static Slot             slots[kMaxSlots];
    static uint64_t         g_tick = 0;
    static std::atomic_flag g_lock = ATOMIC_FLAG_INIT;

    while (g_lock.test_and_set(std::memory_order_acquire)) {}
    int idx = -1;
    int free_idx = -1;
    int lru_same_dev = -1;
    for (int i = 0; i < kMaxSlots; ++i) {
        if (slots[i].dev == dev && slots[i].stream == stream) {
            idx = i;
            break;
        }
        if (slots[i].dev < 0 && free_idx < 0) free_idx = i;
        if (slots[i].dev == dev && (lru_same_dev < 0 || slots[i].tick < slots[lru_same_dev].tick)) {
            lru_same_dev = i;
        }
    }
    if (idx < 0) {
        if (free_idx >= 0) {
            idx = free_idx;
            slots[idx].dev    = dev;
            slots[idx].stream = stream;
        } else {
            idx = (lru_same_dev >= 0) ? lru_same_dev : 0;
            if (slots[idx].dev == dev) {
                cudaStreamSynchronize(slots[idx].stream);
            } else {
                int cur_dev = dev;
                cudaSetDevice(slots[idx].dev);
                cudaStreamSynchronize(slots[idx].stream);
                slots[idx].ws.release();
                cudaSetDevice(cur_dev);
                slots[idx].dev = dev;
            }
            slots[idx].stream = stream;
        }
    }
    slots[idx].tick = ++g_tick;
    e = slots[idx].ws.ensure(need_floats, need_ctas, stream);
    if (e == cudaSuccess) {
        out_partials = slots[idx].ws.partials;
        out_flags    = slots[idx].ws.flags;
    }
    g_lock.clear(std::memory_order_release);
    return e;
}
} // namespace detail

// ----------------------------------------------------------------------------
// 1D Register-Y (SHFL_X) GEMV for decode / MTP (N = 1..8, K multiple of 256)
//   - Combinatorial winner: K_LANES=16, R_ROWS=2, WARPS=2, FLUSH_SUPER=2 (512 K)
//   - 0 SMEM, 0 barriers, 0 spills -> ~575 GB/s at N=1 (~79% of 732 GB/s spec), 4.18 TF at N=8.
// ----------------------------------------------------------------------------
template <typename WLoader, typename OutT, int BN, int R_ROWS = 2, int WARPS = 2, int FLUSH_SUPER = 2>
__launch_bounds__(WARPS * 32, 8)
static __global__ void gemv_shfl_kernel(
        typename WLoader::Params wp,
        const half * __restrict__ Y,
        OutT       * __restrict__ D,
        int M, int N, int K,
        int ldy, int ldc) {
    constexpr int K_LANES  = 16;
    constexpr int M_GROUPS = 32 / K_LANES; // 2
    constexpr int BK_SUPER = 256;          // 32 lanes * 8 halves (1 uint4); 16 halves/lane
    constexpr bool DUAL_ACC = (BN * R_ROWS <= 4);

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_m = lane >> 4;          // 0..1
    const int lane_k = lane & 15;          // 0..15
    const int row0   = ((blockIdx.x * WARPS + wid) * M_GROUPS + lane_m) * R_ROWS;

    if ((((blockIdx.x * WARPS + wid) * M_GROUPS) * R_ROWS) >= M) return;

    WLoader wl[R_ROWS];
#pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        wl[r].init(wp, row0 + r, M, lane_k * 16);
    }

    const half * Y_base = Y + lane * 8;
    const int64_t ldy64 = (int64_t) ldy;

    float f_acc[R_ROWS][BN];
    half2 h0[R_ROWS][BN];
    half2 h1[DUAL_ACC ? R_ROWS : 1][DUAL_ACC ? BN : 1];
#pragma unroll
    for (int r = 0; r < R_ROWS; ++r)
#pragma unroll
        for (int j = 0; j < BN; ++j) {
            f_acc[r][j] = 0.0f;
            h0[r][j]    = make_half2(0.0f, 0.0f);
            if constexpr (DUAL_ACC) h1[r][j] = make_half2(0.0f, 0.0f);
        }

    const int src0    = lane_k * 2;
    const int src1    = src0 + 1;
    const int n_super = K / BK_SUPER;
    int fc = 0;
    for (int sb = 0; sb < n_super; ++sb) {
        uint4 rf_y[BN];
#pragma unroll
        for (int j = 0; j < BN; ++j) {
            const int col = (j < N) ? j : (N - 1);
            rf_y[j] = __ldg(reinterpret_cast<const uint4 *>(Y_base + col * ldy64));
        }
        Y_base += BK_SUPER;

        half2 w[R_ROWS][8];
#pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            wl[r].load_and_advance(BK_SUPER);
            wl[r].unpack_h2(w[r]);
        }

#pragma unroll
        for (int j = 0; j < BN; ++j) {
            uint4 yq0, yq1;
            yq0.x = __shfl_sync(0xffffffffu, rf_y[j].x, src0);
            yq0.y = __shfl_sync(0xffffffffu, rf_y[j].y, src0);
            yq0.z = __shfl_sync(0xffffffffu, rf_y[j].z, src0);
            yq0.w = __shfl_sync(0xffffffffu, rf_y[j].w, src0);
            yq1.x = __shfl_sync(0xffffffffu, rf_y[j].x, src1);
            yq1.y = __shfl_sync(0xffffffffu, rf_y[j].y, src1);
            yq1.z = __shfl_sync(0xffffffffu, rf_y[j].z, src1);
            yq1.w = __shfl_sync(0xffffffffu, rf_y[j].w, src1);
            const half2 * yh0 = reinterpret_cast<const half2 *>(&yq0);
            const half2 * yh1 = reinterpret_cast<const half2 *>(&yq1);

#pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                if constexpr (DUAL_ACC) {
                    h0[r][j] = __hfma2(w[r][0], yh0[0], h0[r][j]);
                    h1[r][j] = __hfma2(w[r][1], yh0[1], h1[r][j]);
                    h0[r][j] = __hfma2(w[r][2], yh0[2], h0[r][j]);
                    h1[r][j] = __hfma2(w[r][3], yh0[3], h1[r][j]);
                    h0[r][j] = __hfma2(w[r][4], yh1[0], h0[r][j]);
                    h1[r][j] = __hfma2(w[r][5], yh1[1], h1[r][j]);
                    h0[r][j] = __hfma2(w[r][6], yh1[2], h0[r][j]);
                    h1[r][j] = __hfma2(w[r][7], yh1[3], h1[r][j]);
                } else {
                    h0[r][j] = __hfma2(w[r][0], yh0[0], h0[r][j]);
                    h0[r][j] = __hfma2(w[r][1], yh0[1], h0[r][j]);
                    h0[r][j] = __hfma2(w[r][2], yh0[2], h0[r][j]);
                    h0[r][j] = __hfma2(w[r][3], yh0[3], h0[r][j]);
                    h0[r][j] = __hfma2(w[r][4], yh1[0], h0[r][j]);
                    h0[r][j] = __hfma2(w[r][5], yh1[1], h0[r][j]);
                    h0[r][j] = __hfma2(w[r][6], yh1[2], h0[r][j]);
                    h0[r][j] = __hfma2(w[r][7], yh1[3], h0[r][j]);
                }
            }
        }

        if (++fc == FLUSH_SUPER) {
            fc = 0;
#pragma unroll
            for (int r = 0; r < R_ROWS; ++r)
#pragma unroll
                for (int j = 0; j < BN; ++j) {
                    half2 s = h0[r][j];
                    if constexpr (DUAL_ACC) {
                        s = __hadd2(s, h1[r][j]);
                        h1[r][j] = make_half2(0.0f, 0.0f);
                    }
                    const float2 f2 = __half22float2(s);
                    f_acc[r][j] += f2.x + f2.y;
                    h0[r][j] = make_half2(0.0f, 0.0f);
                }
        }
    }
    if (fc != 0) {
#pragma unroll
        for (int r = 0; r < R_ROWS; ++r)
#pragma unroll
            for (int j = 0; j < BN; ++j) {
                half2 s = h0[r][j];
                if constexpr (DUAL_ACC) s = __hadd2(s, h1[r][j]);
                const float2 f2 = __half22float2(s);
                f_acc[r][j] += f2.x + f2.y;
            }
    }

#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
#pragma unroll
        for (int r = 0; r < R_ROWS; ++r)
#pragma unroll
            for (int j = 0; j < BN; ++j) {
                f_acc[r][j] += __shfl_xor_sync(0xffffffffu, f_acc[r][j], off);
            }
    }

    if (lane_k == 0) {
#pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            const int row = row0 + r;
            if (row >= M) continue;
#pragma unroll
            for (int j = 0; j < BN; ++j) {
                if (j >= N) continue;
                if constexpr (std::is_same<OutT, half>::value) {
                    D[int64_t(j) * ldc + row] = __float2half_rn(f_acc[r][j]);
                } else {
                    D[int64_t(j) * ldc + row] = f_acc[r][j];
                }
            }
        }
    }
}

template <typename WLoader, typename OutT = float>
inline cudaError_t gemv_shfl(
        typename WLoader::Params wp,
        const half * Y, OutT * D,
        int M, int N, int K,
        int ldy, int ldc,
        cudaStream_t stream = 0) {
    if (M == 0 || N == 0) return cudaSuccess;
    if (M < 0 || N < 1 || N > 8 || K < 0 || ldc < M || ldy < K || (ldy & 7) != 0 ||
        Y == nullptr || D == nullptr || (reinterpret_cast<uintptr_t>(Y) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if constexpr (std::is_same<WLoader, Fp16WLoader>::value) {
        if (wp.W == nullptr || (reinterpret_cast<uintptr_t>(wp.W) & 15u) != 0u ||
            wp.ldw < K || (wp.ldw & 7) != 0) return cudaErrorInvalidValue;
    }
    if (K == 0) return detail::zero_out_2d(D, M, N, ldc, stream);
    if ((K & 255) != 0) return cudaErrorInvalidValue;
    constexpr int ROWS_CTA = 8; // WARPS(2) * M_GROUPS(2) * R_ROWS(2)
    const int grid = (M + ROWS_CTA - 1) / ROWS_CTA;
    if (N == 1)      gemv_shfl_kernel<WLoader, OutT, 1, 2, 2, 2><<<grid, 64, 0, stream>>>(wp, Y, D, M, N, K, ldy, ldc);
    else if (N == 2) gemv_shfl_kernel<WLoader, OutT, 2, 2, 2, 2><<<grid, 64, 0, stream>>>(wp, Y, D, M, N, K, ldy, ldc);
    else if (N <= 4) gemv_shfl_kernel<WLoader, OutT, 4, 2, 2, 2><<<grid, 64, 0, stream>>>(wp, Y, D, M, N, K, ldy, ldc);
    else             gemv_shfl_kernel<WLoader, OutT, 8, 2, 2, 2><<<grid, 64, 0, stream>>>(wp, Y, D, M, N, K, ldy, ldc);
    return cudaGetLastError();
}

// ----------------------------------------------------------------------------
// Generic 2D Reg-Y GEMM kernel (supports OutT = float or half with native RED.F16x2)
//   Combinatorial winners (all BK=32, 0 spills):
//     - N <= 16 : BM=32, BN=16, BK=32, THR=32,  MIN_CTAS=12 (1-warp, 0 BAR, W_SLOTS=2)
//     - N <= 32 : BM=64, BN=32, BK=32, THR=128, MIN_CTAS=4  (4-warp, W_SLOTS=1)
//     - N >  32 : BM=64, BN=64, BK=32, THR=128, MIN_CTAS=4  (4-warp, W_SLOTS=1)
// ----------------------------------------------------------------------------
template <typename WLoader, typename OutT, int BM, int BN, int BK, int THR, int K_FLUSH, bool STREAM_K, int MIN_CTAS>
__launch_bounds__(THR, MIN_CTAS)
static __global__ void gemm_kernel(
        typename WLoader::Params wp,
        const half * __restrict__ Y,
        OutT       * __restrict__ D,
        int M, int N, int K,
        int ldy, int ldc,
        SkSchedule sk,
        float * ws_partials,
        int   * ws_flags) {
    constexpr int NW         = THR >> 5;
    constexpr int WARP_N     = BN / NW;
    constexpr int TN         = WARP_N / 4;
    constexpr int PAIRS      = WARP_N / 2;
    constexpr int K_GRPS     = 32 / PAIRS;
    constexpr int K_PER_LANE = BK / K_GRPS;
    constexpr int TM         = BM / 8;
    constexpr int TM2        = TM / 2;
    constexpr int SW_STRIDE  = BM + 8;
    constexpr int SW_STAGE   = BK * SW_STRIDE;
    constexpr int TPC        = K_FLUSH / BK;
    constexpr int W_SLOTS    = ((BM * BK) / THR) / 16; // 1 (16 W/thr) or 2 (32 W/thr for 32x16x32)

    static_assert(W_SLOTS == 1 || W_SLOTS == 2, "W_SLOTS must be 1 or 2");
    static_assert(K_PER_LANE == 4 || K_PER_LANE == 8 || K_PER_LANE == 16, "K_PER_LANE must be 4, 8, or 16");
    static_assert(K_FLUSH >= BK && (K_FLUSH % BK) == 0, "K_FLUSH must be a multiple of BK");

    __shared__ alignas(16) half sW[2][BK][SW_STRIDE];
    __shared__ int s_sk[4]; // [0]=tile_id, [1]=kt_start, [2]=kt_end, [3]=b_first (uniform across CTA)

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int lm      = lane & 7;
    const int ln      = lane >> 3;
    const int tm_base = lm * TM;
    const int tn_base = wid * WARP_N + ln * TN;

    const int w_r    = tid & (BM - 1);
    const int w_h    = tid / BM;
    const int y_pair = lane & (PAIRS - 1);
    const int y_kgrp = lane / PAIRS;
    const int y_col0 = wid * WARP_N + y_pair * 2;
    const int y_k0   = y_kgrp * K_PER_LANE;

    half * sW_rd_base = &sW[0][0][tm_base];
    half * sW_wr_base = &sW[0][w_h * (16 * W_SLOTS)][w_r];

    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int n_kt    = K / BK;

    int w_start, w_end;
    if constexpr (STREAM_K) {
        w_start = sk.work_start((int) blockIdx.x);
        w_end   = sk.work_start((int) blockIdx.x + 1);
    } else {
        constexpr int GROUP_M = 8;
        const int linear  = blockIdx.y * tiles_m + blockIdx.x;
        const int grp_sz  = GROUP_M * tiles_n;
        const int grp_id  = linear / grp_sz;
        const int first_m = grp_id * GROUP_M;
        const int gm_sz   = min(tiles_m - first_m, GROUP_M);
        const int rem     = linear - grp_id * grp_sz;
        const int tm_i    = first_m + (rem % gm_sz);
        const int tn_i    = rem / gm_sz;
        const int tile_id = tn_i * tiles_m + tm_i;
        w_start = tile_id * n_kt;
        w_end   = w_start + n_kt;
    }

    auto sync_cta = [&]() {
        if constexpr (THR > 32) {
            __syncthreads();
        } else {
            __syncwarp();
        }
    };

    if (w_start >= w_end) return;
    const int t_first = w_start / n_kt;
    const int t_last  = (w_end - 1) / n_kt;
    for (int tile_id = t_last; tile_id >= t_first; --tile_id) {
        const int t_lo     = tile_id * n_kt;
        const int kt_start = max(w_start, t_lo) - t_lo;
        const int kt_end   = min(w_end, t_lo + n_kt) - t_lo;
        if constexpr (STREAM_K) {
            if (tid == 0) {
                s_sk[0] = tile_id;
                s_sk[1] = kt_start;
                s_sk[2] = kt_end;
            }
        }
        const int blk_m    = (tile_id % tiles_m) * BM;
        const int blk_n    = (tile_id / tiles_m) * BN;

        WLoader wloader[W_SLOTS];
#pragma unroll
        for (int s = 0; s < W_SLOTS; ++s) {
            wloader[s].init(wp, blk_m + w_r, M, kt_start * BK + w_h * (16 * W_SLOTS) + s * 16);
        }

        const bool y0_ok = (blk_n + y_col0 + 0 < N);
        const bool y1_ok = (blk_n + y_col0 + 1 < N);
        const half * Yp0 = y0_ok ? (Y + int64_t(blk_n + y_col0 + 0) * ldy + kt_start * BK + y_k0) : nullptr;
        const half * Yp1 = y1_ok ? (Y + int64_t(blk_n + y_col0 + 1) * ldy + kt_start * BK + y_k0) : nullptr;

        uint32_t h_acc[TM2][TN];
        float    f_acc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM2; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
                h_acc[i][j] = 0u;
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
                f_acc[i][j] = 0.0f;

        uint32_t y_reg[K_PER_LANE];
        constexpr bool SPLIT_Y = (K_PER_LANE == 16);
        using YVec = typename std::conditional<K_PER_LANE >= 8, uint4, uint2>::type;
        YVec yr0_pf, yr1_pf;
        if constexpr (K_PER_LANE >= 8) {
            yr0_pf = make_uint4(0u, 0u, 0u, 0u);
            yr1_pf = make_uint4(0u, 0u, 0u, 0u);
        } else {
            yr0_pf = make_uint2(0u, 0u);
            yr1_pf = make_uint2(0u, 0u);
        }

        auto load_w = [&]() {
#pragma unroll
            for (int s = 0; s < W_SLOTS; ++s) wloader[s].load_and_advance(BK);
        };
        auto store_w = [&](int off) {
#pragma unroll
            for (int s = 0; s < W_SLOTS; ++s) wloader[s].template store<SW_STRIDE>(sW_wr_base + off + s * 16 * SW_STRIDE);
        };
        auto pf_y_adv = [&]() {
            if constexpr (!SPLIT_Y) {
                if (y0_ok) { yr0_pf = __ldg(reinterpret_cast<const YVec *>(Yp0)); Yp0 += BK; }
                if (y1_ok) { yr1_pf = __ldg(reinterpret_cast<const YVec *>(Yp1)); Yp1 += BK; }
            }
        };
        auto commit_y = [&]() {
            if constexpr (SPLIT_Y) {
                // Stream 1 uint4 pair at a time -> saves 8 live regs, keeping 64x128x32 at 0 spills (3 CTAs/SM).
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint4 a = y0_ok ? __ldg(reinterpret_cast<const uint4 *>(Yp0) + c) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 b = y1_ok ? __ldg(reinterpret_cast<const uint4 *>(Yp1) + c) : make_uint4(0u, 0u, 0u, 0u);
                    pack_pair_k8(a, b, y_reg + c * 8);
                }
                if (y0_ok) Yp0 += BK;
                if (y1_ok) Yp1 += BK;
            } else if constexpr (K_PER_LANE == 8) {
                pack_pair_k8(yr0_pf, yr1_pf, y_reg);
            } else {
                pack_pair_k4(yr0_pf, yr1_pf, y_reg);
            }
        };

        load_w();
        pf_y_adv();
        store_w(0);
        commit_y();
        sync_cta();

        int st_off = 0;
        int fc = 0;
        for (int kt = kt_start; kt + 1 < kt_end; ++kt) {
            load_w();
            pf_y_adv();
            mma_k_tile_ptr<BK, TN, PAIRS, K_PER_LANE, SW_STRIDE, TM2>(sW_rd_base + st_off, ln, y_reg, h_acc);
            if (++fc == TPC) {
                flush_f32_unscaled<TN, TM2>(h_acc, f_acc);
                fc = 0;
            }
            st_off ^= SW_STAGE;
            store_w(st_off);
            commit_y();
            sync_cta();
        }
        mma_k_tile_ptr<BK, TN, PAIRS, K_PER_LANE, SW_STRIDE, TM2>(sW_rd_base + st_off, ln, y_reg, h_acc);
        flush_f32_unscaled<TN, TM2>(h_acc, f_acc);

        if constexpr (STREAM_K) {
            const int ep_tile = s_sk[0];
            const int ep_ks   = s_sk[1];
            const int ep_ke   = s_sk[2];
            const int ep_nkt  = K / BK;
            if (ep_ke < ep_nkt) {
                // Helper CTA (first iteration = trailing partial): publish FP32 partial immediately so no domino stall.
                float * dst_p = ws_partials + int64_t(blockIdx.x) * (BM * BN) + tid;
#pragma unroll
                for (int j = 0; j < TN; ++j) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        dst_p[(j * TM + i) * THR] = f_acc[i][j];
                    }
                }
                __threadfence();
                sync_cta();
                if (tid == 0) atomicExch(&ws_flags[blockIdx.x], 1);
                continue;
            }
            if (ep_ks > 0) {
                // Finisher CTA (last iteration): all earlier helpers h in [b_first, blockIdx.x)
                // already published ws_flags[h]=1 on their first iteration (n_ctas <= total_work guarantees non-empty).
                int b_first = (int) blockIdx.x;
                if (tid == 0) {
                    b_first = sk.first_helper((int) blockIdx.x, ep_tile * ep_nkt);
                    for (int h = b_first; h < (int) blockIdx.x; ++h) {
                        while (ld_global_cv_s32(&ws_flags[h]) == 0) {}
                    }
                    __threadfence();
                    if constexpr (THR > 32) s_sk[3] = b_first;
                }
                if constexpr (THR > 32) {
                    __syncthreads();
                    b_first = s_sk[3];
                } else {
                    b_first = __shfl_sync(0xffffffffu, b_first, 0);
                }
                for (int h = b_first; h < (int) blockIdx.x; ++h) {
                    const float * src_p = ws_partials + int64_t(h) * (BM * BN) + tid;
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            f_acc[i][j] += ld_global_cv_f32(&src_p[(j * TM + i) * THR]);
                        }
                    }
                }
                sync_cta();
                if (tid == 0) {
                    __threadfence();
                    for (int h = b_first; h < (int) blockIdx.x; ++h) {
                        atomicExch(&ws_flags[h], 0);
                    }
                }
            }
        }

        const int ep_tm = (M + BM - 1) / BM;
        const int ep_bm = STREAM_K ? ((s_sk[0] % ep_tm) * BM) : blk_m;
        const int ep_bn = STREAM_K ? ((s_sk[0] / ep_tm) * BN) : blk_n;

        if constexpr (std::is_same<OutT, half>::value) {
            const bool even_ldc = ((ldc & 1) == 0) && ((reinterpret_cast<uintptr_t>(D) & 3u) == 0u);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = ep_bn + tn_base + j;
                if (col < N) {
#pragma unroll
                    for (int i = 0; i < TM2; ++i) {
                        const int row = ep_bm + tm_base + i * 2;
                        if (even_ldc && row + 1 < M) {
                            *reinterpret_cast<half2 *>(D + int64_t(col) * ldc + row) =
                                __floats2half2_rn(f_acc[i * 2 + 0][j], f_acc[i * 2 + 1][j]);
                        } else {
                            if (row < M)     D[int64_t(col) * ldc + row]     = __float2half_rn(f_acc[i * 2 + 0][j]);
                            if (row + 1 < M) D[int64_t(col) * ldc + row + 1] = __float2half_rn(f_acc[i * 2 + 1][j]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = ep_bn + tn_base + j;
                if (col < N) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        const int row = ep_bm + tm_base + i;
                        if (row < M) {
                            D[int64_t(col) * ldc + row] = f_acc[i][j];
                        }
                    }
                }
            }
        }

        if (tile_id > t_first) {
            sync_cta();
        }
    }
}

// ----------------------------------------------------------------------------
// 128x128x16 Dual-SMEM HFMA2 GEMM with periodic FP32 flush (256 thr = 8 warps,
// 8x8/thr, 0 SHFL, conflict-free LDS.128 on W & Y, GROUP_M=8 L2 swizzle, 0 spills):
//   - Used for large-N FP32-acc paths (gemm_f16 / gemm_f16_to_f16_safe, REG:128, 2 CTAs/SM).
//   - Requires even M and ldc, (K & 15) == 0 && K >= 16, 8-aligned ldw and ldy.
// ----------------------------------------------------------------------------
template <typename OutT, int BK = 16, int GROUP_M = 8, int K_FLUSH = 256>
__launch_bounds__(256, 2)
static __global__ void gemm_128x128_f16_kernel(
        const half * __restrict__ W,
        const half * __restrict__ Y,
        OutT       * __restrict__ D,
        int M, int N, int K, int ldw, int ldy, int ldc) {
    constexpr int BM     = 128;
    constexpr int BN     = 128;
    constexpr int STRIDE = 136;

    __shared__ alignas(16) uint16_t sW[2][BK][STRIDE];
    __shared__ alignas(16) uint16_t sY[2][BK][STRIDE];
    __shared__ int s_blk[2];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tiles_m = (M + BM - 1) >> 7;
    const int tiles_n = (N + BN - 1) >> 7;
    const int linear  = blockIdx.y * tiles_m + blockIdx.x;
    const int grp_sz  = GROUP_M * tiles_n;
    const int grp_id  = linear / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int gm_sz   = min(tiles_m - first_m, GROUP_M);
    const int rem     = linear - grp_id * grp_sz;
    const int blk_m   = (first_m + (rem % gm_sz)) << 7;
    const int blk_n   = (rem / gm_sz) << 7;
    if (tid == 0) {
        s_blk[0] = blk_m;
        s_blk[1] = blk_n;
    }

    const int wm   = (wid & 3) * 32 + (lane & 3) * 8;
    const int wn   = (wid >> 2) * 64 + (lane >> 2) * 8;
    const int ld_r = tid & 127;
    const int ld_k = (tid >> 7) * 8;

    const half * wp_cur = W + int64_t(min(blk_m + ld_r, M - 1)) * ldw + ld_k;
    const half * yp_cur = Y + int64_t(min(blk_n + ld_r, N - 1)) * ldy + ld_k;
    const bool w_ok = (blk_m + ld_r < M);
    const bool y_ok = (blk_n + ld_r < N);

    uint4 g_w, g_y;
    auto prefetch_g = [&]() {
        g_w = w_ok ? __ldg(reinterpret_cast<const uint4 *>(wp_cur)) : make_uint4(0u, 0u, 0u, 0u);
        g_y = y_ok ? __ldg(reinterpret_cast<const uint4 *>(yp_cur)) : make_uint4(0u, 0u, 0u, 0u);
        wp_cur += BK;
        yp_cur += BK;
    };
    auto store_one = [&](uint16_t (&s)[2][BK][STRIDE], int st, uint4 gv) {
        s[st][ld_k + 0][ld_r] = (uint16_t) (gv.x);        s[st][ld_k + 1][ld_r] = (uint16_t) (gv.x >> 16);
        s[st][ld_k + 2][ld_r] = (uint16_t) (gv.y);        s[st][ld_k + 3][ld_r] = (uint16_t) (gv.y >> 16);
        s[st][ld_k + 4][ld_r] = (uint16_t) (gv.z);        s[st][ld_k + 5][ld_r] = (uint16_t) (gv.z >> 16);
        s[st][ld_k + 6][ld_r] = (uint16_t) (gv.w);        s[st][ld_k + 7][ld_r] = (uint16_t) (gv.w >> 16);
    };
    auto store_s = [&](int st) {
        store_one(sW, st, g_w);
        store_one(sY, st, g_y);
    };

    uint32_t acc[4][8];
    float    f_acc[8][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) f_acc[i][j] = 0.0f;

    auto flush = [&]() {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&acc[i][j]));
                f_acc[i * 2 + 0][j] += f2.x;
                f_acc[i * 2 + 1][j] += f2.y;
                acc[i][j] = 0u;
            }
        }
    };

    prefetch_g();
    store_s(0);
    __syncthreads();

    auto mma_stage = [&](int st) {
        uint4 wa[2], yb[2];
        wa[0] = *reinterpret_cast<const uint4 *>(&sW[st][0][wm]);
        yb[0] = *reinterpret_cast<const uint4 *>(&sY[st][0][wn]);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const int sc = k & 1;
            const int sn = sc ^ 1;
            if (k + 1 < BK) {
                wa[sn] = *reinterpret_cast<const uint4 *>(&sW[st][k + 1][wm]);
                yb[sn] = *reinterpret_cast<const uint4 *>(&sY[st][k + 1][wn]);
            }
            const uint32_t yv[4] = { yb[sc].x, yb[sc].y, yb[sc].z, yb[sc].w };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                hfma2_h0h1_x4(
                    acc[0][p * 2 + 0], acc[1][p * 2 + 0], acc[2][p * 2 + 0], acc[3][p * 2 + 0],
                    acc[0][p * 2 + 1], acc[1][p * 2 + 1], acc[2][p * 2 + 1], acc[3][p * 2 + 1],
                    wa[sc].x, wa[sc].y, wa[sc].z, wa[sc].w, yv[p]);
            }
        }
    };

    int st = 0;
    const int n_kt = K / BK;
    constexpr int TPC = K_FLUSH / BK;
    int fc = 0;
    for (int kt = 0; kt + 1 < n_kt; ++kt) {
        prefetch_g();
        mma_stage(st);
        if (++fc == TPC) {
            flush();
            fc = 0;
        }
        st ^= 1;
        store_s(st);
        __syncthreads();
    }
    mma_stage(st);
    flush();

    const int ep_bm = s_blk[0];
    const int ep_bn = s_blk[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = ep_bn + wn + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = ep_bm + wm + i * 2;
                if (row + 1 < M) {
                    if constexpr (std::is_same<OutT, float>::value) {
                        *reinterpret_cast<float2 *>(D + int64_t(col) * ldc + row) =
                            make_float2(f_acc[i * 2 + 0][j], f_acc[i * 2 + 1][j]);
                    } else {
                        *reinterpret_cast<half2 *>(D + int64_t(col) * ldc + row) =
                            __floats2half2_rn(f_acc[i * 2 + 0][j], f_acc[i * 2 + 1][j]);
                    }
                }
            }
        }
    }
}

// Stream-K 128x128x16 Dual-SMEM HFMA2 GEMM with deterministic FP32 workspace fixup (OutT = half or float).
template <int BK = 16, int MIN_CTAS = 2, typename OutT = half>
__launch_bounds__(256, MIN_CTAS)
static __global__ void gemm_sk_128x128_f16_kernel(
        const half * __restrict__ W,
        const half * __restrict__ Y,
        OutT       * __restrict__ D,
        int M, int N, int K, int ldw, int ldy, int ldc, SkSchedule sk,
        float * ws_partials, int * ws_flags) {
    constexpr int STRIDE = 136;
    __shared__ alignas(16) uint16_t sW[2][BK][STRIDE];
    __shared__ alignas(16) uint16_t sY[2][BK][STRIDE];
    __shared__ int s_bf;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = (wid & 3) * 32 + (lane & 3) * 8;
    const int wn = (wid >> 2) * 64 + (lane >> 2) * 8;
    const int ld_r = tid & 127, ld_k = (tid >> 7) * 8;

    const int tiles_m = (M + 127) >> 7;
    const int n_kt = K / BK;

    const int w_start = sk.work_start((int) blockIdx.x);
    const int w_end   = sk.work_start((int) blockIdx.x + 1);
    if (w_start >= w_end) return;

    const int t_first = w_start / n_kt;
    const int t_last  = (w_end - 1) / n_kt;
    for (int tile_id = t_last; tile_id >= t_first; --tile_id) {
        const int t_lo     = tile_id * n_kt;
        const int kt_start = max(w_start, t_lo) - t_lo;
        const int kt_end   = min(w_end, t_lo + n_kt) - t_lo;
        const bool is_full = (kt_start == 0 && kt_end == n_kt);
        const int blk_m    = (tile_id % tiles_m) << 7;
        const int blk_n    = (tile_id / tiles_m) << 7;

        const bool w_ok = (blk_m + ld_r < M), y_ok = (blk_n + ld_r < N);
        const half * wp_cur = W + int64_t(min(blk_m + ld_r, M - 1)) * ldw + kt_start * BK + ld_k;
        const half * yp_cur = Y + int64_t(min(blk_n + ld_r, N - 1)) * ldy + kt_start * BK + ld_k;

        uint4 g_w, g_y;
        auto pf_g = [&]() {
            g_w = w_ok ? __ldg(reinterpret_cast<const uint4 *>(wp_cur)) : make_uint4(0u, 0u, 0u, 0u);
            g_y = y_ok ? __ldg(reinterpret_cast<const uint4 *>(yp_cur)) : make_uint4(0u, 0u, 0u, 0u);
            wp_cur += BK;
            yp_cur += BK;
        };
        auto store_s = [&](int st) {
            sW[st][ld_k + 0][ld_r] = (uint16_t) (g_w.x); sW[st][ld_k + 1][ld_r] = (uint16_t) (g_w.x >> 16);
            sW[st][ld_k + 2][ld_r] = (uint16_t) (g_w.y); sW[st][ld_k + 3][ld_r] = (uint16_t) (g_w.y >> 16);
            sW[st][ld_k + 4][ld_r] = (uint16_t) (g_w.z); sW[st][ld_k + 5][ld_r] = (uint16_t) (g_w.z >> 16);
            sW[st][ld_k + 6][ld_r] = (uint16_t) (g_w.w); sW[st][ld_k + 7][ld_r] = (uint16_t) (g_w.w >> 16);
            sY[st][ld_k + 0][ld_r] = (uint16_t) (g_y.x); sY[st][ld_k + 1][ld_r] = (uint16_t) (g_y.x >> 16);
            sY[st][ld_k + 2][ld_r] = (uint16_t) (g_y.y); sY[st][ld_k + 3][ld_r] = (uint16_t) (g_y.y >> 16);
            sY[st][ld_k + 4][ld_r] = (uint16_t) (g_y.z); sY[st][ld_k + 5][ld_r] = (uint16_t) (g_y.z >> 16);
            sY[st][ld_k + 6][ld_r] = (uint16_t) (g_y.w); sY[st][ld_k + 7][ld_r] = (uint16_t) (g_y.w >> 16);
        };

        uint32_t acc[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = 0u;

        pf_g();
        store_s(0);
        __syncthreads();
        auto mma = [&](int st) {
            uint4 wa[2], yb[2];
            wa[0] = *reinterpret_cast<const uint4 *>(&sW[st][0][wm]);
            yb[0] = *reinterpret_cast<const uint4 *>(&sY[st][0][wn]);
#pragma unroll
            for (int k = 0; k < BK; ++k) {
                const int sc = k & 1, sn = sc ^ 1;
                if (k + 1 < BK) {
                    wa[sn] = *reinterpret_cast<const uint4 *>(&sW[st][k + 1][wm]);
                    yb[sn] = *reinterpret_cast<const uint4 *>(&sY[st][k + 1][wn]);
                }
                const uint32_t yv[4] = { yb[sc].x, yb[sc].y, yb[sc].z, yb[sc].w };
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    hfma2_h0h1_x4(
                        acc[0][p * 2 + 0], acc[1][p * 2 + 0], acc[2][p * 2 + 0], acc[3][p * 2 + 0],
                        acc[0][p * 2 + 1], acc[1][p * 2 + 1], acc[2][p * 2 + 1], acc[3][p * 2 + 1],
                        wa[sc].x, wa[sc].y, wa[sc].z, wa[sc].w, yv[p]);
                }
            }
        };

        int st = 0;
        for (int kt = kt_start; kt + 1 < kt_end; ++kt) {
            pf_g();
            mma(st);
            st ^= 1;
            store_s(st);
            __syncthreads();
        }
        mma(st);

        if (kt_end < n_kt) {
            // Helper CTA: write raw packed half2 acc[4][8] (32 KB/CTA -> 3.67 MB for 112 CTAs, fits in 4 MB L2).
            uint32_t * dst_p = reinterpret_cast<uint32_t *>(ws_partials) + int64_t(blockIdx.x) * 8192 + tid;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst_p[(j * 4 + i) * 256] = acc[i][j];
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicExch(&ws_flags[blockIdx.x], 1);
            continue;
        }

        const bool d_align16 = ((reinterpret_cast<uintptr_t>(D) & 15u) == 0u);
        if (is_full) {
            if constexpr (std::is_same<OutT, float>::value) {
                const bool can_stg128 = d_align16 && ((ldc & 3) == 0) && (blk_m + wm + 7 < M);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = blk_n + wn + j;
                    if (col >= N) continue;
                    if (can_stg128) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&acc[0][j]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&acc[1][j]));
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&acc[2][j]));
                        const float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&acc[3][j]));
                        *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + 0) = make_float4(f0.x, f0.y, f1.x, f1.y);
                        *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int row = blk_m + wm + i * 2;
                            const float2 fv = __half22float2(*reinterpret_cast<const half2 *>(&acc[i][j]));
                            if (row < M)     D[int64_t(col) * ldc + row]     = fv.x;
                            if (row + 1 < M) D[int64_t(col) * ldc + row + 1] = fv.y;
                        }
                    }
                }
            } else {
                const bool can_stg128 = d_align16 && ((ldc & 7) == 0) && (blk_m + wm + 7 < M);
                const bool even_ldc   = ((ldc & 1) == 0) && ((reinterpret_cast<uintptr_t>(D) & 3u) == 0u);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = blk_n + wn + j;
                    if (col >= N) continue;
                    if (can_stg128) {
                        *reinterpret_cast<uint4 *>(D + int64_t(col) * ldc + blk_m + wm) =
                            make_uint4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int row = blk_m + wm + i * 2;
                            if (even_ldc && row + 1 < M) {
                                *reinterpret_cast<uint32_t *>(D + int64_t(col) * ldc + row) = acc[i][j];
                            } else {
                                const half2 h = *reinterpret_cast<const half2 *>(&acc[i][j]);
                                if (row < M)     D[int64_t(col) * ldc + row]     = __low2half(h);
                                if (row + 1 < M) D[int64_t(col) * ldc + row + 1] = __high2half(h);
                            }
                        }
                    }
                }
            }
        } else {
            // Finisher CTA (kt_start > 0 && kt_end == n_kt): acquire helpers, sum raw half2 in FP32, reset flags.
            if (tid == 0) {
                const int bf = sk.first_helper((int) blockIdx.x, t_lo);
                for (int h = bf; h < (int) blockIdx.x; ++h) {
                    while (ld_global_cv_s32(&ws_flags[h]) == 0) {}
                }
                __threadfence();
                s_bf = bf;
            }
            __syncthreads();
            const int b_first = s_bf;
            const bool can_stg128 = d_align16 && (std::is_same<OutT, float>::value
                ? (((ldc & 3) == 0) && (blk_m + wm + 7 < M))
                : (((ldc & 7) == 0) && (blk_m + wm + 7 < M)));
            const bool even_ldc = ((ldc & 1) == 0) && ((reinterpret_cast<uintptr_t>(D) & 3u) == 0u);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = blk_n + wn + j;
                if (col >= N) continue;
                float fv[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&acc[i][j]));
                    fv[i * 2 + 0] = f2.x;
                    fv[i * 2 + 1] = f2.y;
                }
                for (int h = b_first; h < (int) blockIdx.x; ++h) {
                    const uint32_t * src_p = reinterpret_cast<const uint32_t *>(ws_partials) + int64_t(h) * 8192 + (j * 4) * 256 + tid;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t u = ld_global_cv_u32(&src_p[i * 256]);
                        const float2 p2  = __half22float2(*reinterpret_cast<const half2 *>(&u));
                        fv[i * 2 + 0] += p2.x;
                        fv[i * 2 + 1] += p2.y;
                    }
                }
                if constexpr (std::is_same<OutT, float>::value) {
                    if (can_stg128) {
                        *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + 0) = make_float4(fv[0], fv[1], fv[2], fv[3]);
                        *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + 4) = make_float4(fv[4], fv[5], fv[6], fv[7]);
                    } else {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int row = blk_m + wm + r;
                            if (row < M) D[int64_t(col) * ldc + row] = fv[r];
                        }
                    }
                } else {
                    if (can_stg128) {
                        const half2 h0 = __floats2half2_rn(fv[0], fv[1]);
                        const half2 h1 = __floats2half2_rn(fv[2], fv[3]);
                        const half2 h2 = __floats2half2_rn(fv[4], fv[5]);
                        const half2 h3 = __floats2half2_rn(fv[6], fv[7]);
                        *reinterpret_cast<uint4 *>(D + int64_t(col) * ldc + blk_m + wm) = make_uint4(
                            *reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1),
                            *reinterpret_cast<const uint32_t *>(&h2), *reinterpret_cast<const uint32_t *>(&h3));
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int row = blk_m + wm + i * 2;
                            if (even_ldc && row + 1 < M) {
                                *reinterpret_cast<half2 *>(D + int64_t(col) * ldc + row) =
                                    __floats2half2_rn(fv[i * 2 + 0], fv[i * 2 + 1]);
                            } else {
                                if (row < M)     D[int64_t(col) * ldc + row]     = __float2half_rn(fv[i * 2 + 0]);
                                if (row + 1 < M) D[int64_t(col) * ldc + row + 1] = __float2half_rn(fv[i * 2 + 1]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                for (int h = b_first; h < (int) blockIdx.x; ++h) {
                    atomicExch(&ws_flags[h], 0);
                }
            }
        }
        if (tile_id > t_first) __syncthreads();
    }
}

// 256x128x16 Dual-SMEM HFMA2 GEMM (256 thr, 16x8/thr = 64 acc, 2 CTAs/SM, 25.6 KB SMEM,
// 2x unrolled ping-pong with precomputed SMEM pointers -> 0 XMAD in K-loop, 0 spills, 17.35 TF):
//   - Requires (K & 31) == 0 && K >= 32, even M and ldc, 8-aligned ldw and ldy.
template <int GROUP_M = 8, typename OutT = half>
__launch_bounds__(256, 2)
static __global__ void gemm_256x128_f16_kernel(
        const half * __restrict__ W,
        const half * __restrict__ Y,
        OutT       * __restrict__ D,
        int M, int N, int K, int ldw, int ldy, int ldc) {
    constexpr int BM = 256, BN = 128, BK = 16;
    constexpr int SW_STR = 264, SY_STR = 136;
    __shared__ alignas(16) uint16_t sW[2][BK][SW_STR];
    __shared__ alignas(16) uint16_t sY[2][BK][SY_STR];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (wid & 3) * 64 + (lane & 3) * 16;
    const int wn   = (wid >> 2) * 64 + (lane >> 2) * 8;

    const int tiles_m = (M + BM - 1) >> 8;
    const int tiles_n = (N + BN - 1) >> 7;
    const int linear  = blockIdx.y * tiles_m + blockIdx.x;
    const int grp_sz  = GROUP_M * tiles_n;
    const int grp_id  = linear / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int gm_sz   = min(tiles_m - first_m, GROUP_M);
    const int rem     = linear - grp_id * grp_sz;
    const int blk_m   = (first_m + (rem % gm_sz)) << 8;
    const int blk_n   = (rem / gm_sz) << 7;

    const int  wr   = tid;
    const int  yr   = tid & 127;
    const int  yk   = (tid >> 7) * 8;
    const bool w_ok = (blk_m + wr < M);
    const bool y_ok = (blk_n + yr < N);

    const half * wp = W + int64_t(min(blk_m + wr, M - 1)) * ldw;
    const half * yp = Y + int64_t(min(blk_n + yr, N - 1)) * ldy + yk;

    uint16_t * sw_wr0 = &sW[0][0][wr];
    uint16_t * sw_wr1 = &sW[1][0][wr];
    uint16_t * sy_wr0 = &sY[0][yk][yr];
    uint16_t * sy_wr1 = &sY[1][yk][yr];
    const uint16_t * sw_rd0 = &sW[0][0][wm];
    const uint16_t * sw_rd1 = &sW[1][0][wm];
    const uint16_t * sy_rd0 = &sY[0][0][wn];
    const uint16_t * sy_rd1 = &sY[1][0][wn];

    uint4 gw0, gw1, gy;
    auto pf = [&]() {
        gw0 = w_ok ? __ldg(reinterpret_cast<const uint4 *>(wp + 0)) : make_uint4(0u, 0u, 0u, 0u);
        gw1 = w_ok ? __ldg(reinterpret_cast<const uint4 *>(wp + 8)) : make_uint4(0u, 0u, 0u, 0u);
        gy  = y_ok ? __ldg(reinterpret_cast<const uint4 *>(yp))     : make_uint4(0u, 0u, 0u, 0u);
        wp += BK;
        yp += BK;
    };
    auto store_u4 = [](uint16_t * dst, int stride, uint4 gv) {
        dst[0 * stride] = (uint16_t) (gv.x); dst[1 * stride] = (uint16_t) (gv.x >> 16);
        dst[2 * stride] = (uint16_t) (gv.y); dst[3 * stride] = (uint16_t) (gv.y >> 16);
        dst[4 * stride] = (uint16_t) (gv.z); dst[5 * stride] = (uint16_t) (gv.z >> 16);
        dst[6 * stride] = (uint16_t) (gv.w); dst[7 * stride] = (uint16_t) (gv.w >> 16);
    };
    auto store_ptr = [&](uint16_t * swp, uint16_t * syp) {
        store_u4(swp,              SW_STR, gw0);
        store_u4(swp + 8 * SW_STR, SW_STR, gw1);
        store_u4(syp,              SY_STR, gy);
    };

    uint32_t acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0u;

    pf();
    store_ptr(sw_wr0, sy_wr0);
    __syncthreads();

    auto step_stage = [&](const uint16_t * sw_rd, const uint16_t * sy_rd,
                          uint16_t * sw_wr_next, uint16_t * sy_wr_next, bool has_next) {
        if (has_next) pf();
        uint4 wa0[2], wa1[2], yb[2];
        wa0[0] = *reinterpret_cast<const uint4 *>(sw_rd + 0);
        wa1[0] = *reinterpret_cast<const uint4 *>(sw_rd + 8);
        yb[0]  = *reinterpret_cast<const uint4 *>(sy_rd);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const int sc = k & 1, sn = sc ^ 1;
            if (k + 1 < BK) {
                wa0[sn] = *reinterpret_cast<const uint4 *>(sw_rd + (k + 1) * SW_STR + 0);
                wa1[sn] = *reinterpret_cast<const uint4 *>(sw_rd + (k + 1) * SW_STR + 8);
                yb[sn]  = *reinterpret_cast<const uint4 *>(sy_rd + (k + 1) * SY_STR);
            }
            const uint32_t yv[4] = { yb[sc].x, yb[sc].y, yb[sc].z, yb[sc].w };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                hfma2_h0h1_x4(
                    acc[0][p * 2 + 0], acc[1][p * 2 + 0], acc[2][p * 2 + 0], acc[3][p * 2 + 0],
                    acc[0][p * 2 + 1], acc[1][p * 2 + 1], acc[2][p * 2 + 1], acc[3][p * 2 + 1],
                    wa0[sc].x, wa0[sc].y, wa0[sc].z, wa0[sc].w, yv[p]);
                hfma2_h0h1_x4(
                    acc[4][p * 2 + 0], acc[5][p * 2 + 0], acc[6][p * 2 + 0], acc[7][p * 2 + 0],
                    acc[4][p * 2 + 1], acc[5][p * 2 + 1], acc[6][p * 2 + 1], acc[7][p * 2 + 1],
                    wa1[sc].x, wa1[sc].y, wa1[sc].z, wa1[sc].w, yv[p]);
            }
        }
        if (has_next) {
            store_ptr(sw_wr_next, sy_wr_next);
            __syncthreads();
        }
    };

    const int n_pairs = (K / BK) >> 1;
    for (int p = 0; p + 1 < n_pairs; ++p) {
        step_stage(sw_rd0, sy_rd0, sw_wr1, sy_wr1, true);
        step_stage(sw_rd1, sy_rd1, sw_wr0, sy_wr0, true);
    }
    step_stage(sw_rd0, sy_rd0, sw_wr1, sy_wr1, true);
    step_stage(sw_rd1, sy_rd1, sw_wr0, sy_wr0, false);

    const bool d_align16 = ((reinterpret_cast<uintptr_t>(D) & 15u) == 0u);
    if constexpr (std::is_same<OutT, float>::value) {
        const bool can_stg128 = d_align16 && ((ldc & 3) == 0) && (blk_m + wm + 15 < M);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = blk_n + wn + j;
            if (col >= N) continue;
            if (can_stg128) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&acc[g * 2 + 0][j]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&acc[g * 2 + 1][j]));
                    *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + g * 4) =
                        make_float4(f0.x, f0.y, f1.x, f1.y);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = blk_m + wm + i * 2;
                    const float2 fv = __half22float2(*reinterpret_cast<const half2 *>(&acc[i][j]));
                    if (row < M)     D[int64_t(col) * ldc + row]     = fv.x;
                    if (row + 1 < M) D[int64_t(col) * ldc + row + 1] = fv.y;
                }
            }
        }
    } else {
        const bool can_stg128 = d_align16 && ((ldc & 7) == 0) && (blk_m + wm + 15 < M);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = blk_n + wn + j;
            if (col >= N) continue;
            if (can_stg128) {
                *reinterpret_cast<uint4 *>(D + int64_t(col) * ldc + blk_m + wm + 0) =
                    make_uint4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                *reinterpret_cast<uint4 *>(D + int64_t(col) * ldc + blk_m + wm + 8) =
                    make_uint4(acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = blk_m + wm + i * 2;
                    if (row + 1 < M) {
                        *reinterpret_cast<uint32_t *>(D + int64_t(col) * ldc + row) = acc[i][j];
                    }
                }
            }
        }
    }
}

// 256x128x16 Dual-SMEM HFMA2 GEMM for any 16-weight WLoader (256 rows x 16 K / 256 thr = 16 w/thr,
// 0 warp-split divergence, 0 SHFL.IDX, 2x ping-pong -> 0 XMAD in K-loop, 0 spills, 16.7-16.8 TF):
template <typename WLoader, int GROUP_M = 8, typename OutT = half>
__launch_bounds__(256, 2)
static __global__ void gemm_256x128_generic_kernel(
        typename WLoader::Params wp,
        const half * __restrict__ Y,
        OutT       * __restrict__ D,
        int M, int N, int K, int ldy, int ldc) {
    constexpr int BM = 256, BN = 128, BK = 16;
    constexpr int SW_STR = 264, SY_STR = 136;
    __shared__ alignas(16) half     sW[2][BK][SW_STR];
    __shared__ alignas(16) uint16_t sY[2][BK][SY_STR];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (wid & 3) * 64 + (lane & 3) * 16;
    const int wn   = (wid >> 2) * 64 + (lane >> 2) * 8;

    const int tiles_m = (M + BM - 1) >> 8;
    const int tiles_n = (N + BN - 1) >> 7;
    const int linear  = blockIdx.y * tiles_m + blockIdx.x;
    const int grp_sz  = GROUP_M * tiles_n;
    const int grp_id  = linear / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int gm_sz   = min(tiles_m - first_m, GROUP_M);
    const int rem     = linear - grp_id * grp_sz;
    const int blk_m   = (first_m + (rem % gm_sz)) << 8;
    const int blk_n   = (rem / gm_sz) << 7;

    WLoader wl;
    wl.init(wp, blk_m + tid, M, 0);

    const int  yr   = tid & 127;
    const int  yk   = (tid >> 7) * 8;
    const bool y_ok = (blk_n + yr < N);
    const half * yp = Y + int64_t(min(blk_n + yr, N - 1)) * ldy + yk;

    half     * sw_wr0 = &sW[0][0][tid];
    half     * sw_wr1 = &sW[1][0][tid];
    uint16_t * sy_wr0 = &sY[0][yk][yr];
    uint16_t * sy_wr1 = &sY[1][yk][yr];
    const half     * sw_rd0 = &sW[0][0][wm];
    const half     * sw_rd1 = &sW[1][0][wm];
    const uint16_t * sy_rd0 = &sY[0][0][wn];
    const uint16_t * sy_rd1 = &sY[1][0][wn];

    uint4 gy;
    auto pf = [&]() {
        wl.load_and_advance(BK);
        gy = y_ok ? __ldg(reinterpret_cast<const uint4 *>(yp)) : make_uint4(0u, 0u, 0u, 0u);
        yp += BK;
    };
    auto store_ptr = [&](half * swp, uint16_t * syp) {
        wl.template store<SW_STR>(swp);
        syp[0 * SY_STR] = (uint16_t) (gy.x); syp[1 * SY_STR] = (uint16_t) (gy.x >> 16);
        syp[2 * SY_STR] = (uint16_t) (gy.y); syp[3 * SY_STR] = (uint16_t) (gy.y >> 16);
        syp[4 * SY_STR] = (uint16_t) (gy.z); syp[5 * SY_STR] = (uint16_t) (gy.z >> 16);
        syp[6 * SY_STR] = (uint16_t) (gy.w); syp[7 * SY_STR] = (uint16_t) (gy.w >> 16);
    };

    uint32_t acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0u;

    pf();
    store_ptr(sw_wr0, sy_wr0);
    __syncthreads();

    auto step_stage = [&](const half * sw_rd, const uint16_t * sy_rd,
                          half * sw_wr_next, uint16_t * sy_wr_next, bool has_next) {
        if (has_next) pf();
        uint4 wa0[2], wa1[2], yb[2];
        wa0[0] = *reinterpret_cast<const uint4 *>(sw_rd + 0);
        wa1[0] = *reinterpret_cast<const uint4 *>(sw_rd + 8);
        yb[0]  = *reinterpret_cast<const uint4 *>(sy_rd);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const int sc = k & 1, sn = sc ^ 1;
            if (k + 1 < BK) {
                wa0[sn] = *reinterpret_cast<const uint4 *>(sw_rd + (k + 1) * SW_STR + 0);
                wa1[sn] = *reinterpret_cast<const uint4 *>(sw_rd + (k + 1) * SW_STR + 8);
                yb[sn]  = *reinterpret_cast<const uint4 *>(sy_rd + (k + 1) * SY_STR);
            }
            const uint32_t yv[4] = { yb[sc].x, yb[sc].y, yb[sc].z, yb[sc].w };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                hfma2_h0h1_x4(
                    acc[0][p * 2 + 0], acc[1][p * 2 + 0], acc[2][p * 2 + 0], acc[3][p * 2 + 0],
                    acc[0][p * 2 + 1], acc[1][p * 2 + 1], acc[2][p * 2 + 1], acc[3][p * 2 + 1],
                    wa0[sc].x, wa0[sc].y, wa0[sc].z, wa0[sc].w, yv[p]);
                hfma2_h0h1_x4(
                    acc[4][p * 2 + 0], acc[5][p * 2 + 0], acc[6][p * 2 + 0], acc[7][p * 2 + 0],
                    acc[4][p * 2 + 1], acc[5][p * 2 + 1], acc[6][p * 2 + 1], acc[7][p * 2 + 1],
                    wa1[sc].x, wa1[sc].y, wa1[sc].z, wa1[sc].w, yv[p]);
            }
        }
        if (has_next) {
            store_ptr(sw_wr_next, sy_wr_next);
            __syncthreads();
        }
    };

    const int n_pairs = (K / BK) >> 1;
    for (int p = 0; p + 1 < n_pairs; ++p) {
        step_stage(sw_rd0, sy_rd0, sw_wr1, sy_wr1, true);
        step_stage(sw_rd1, sy_rd1, sw_wr0, sy_wr0, true);
    }
    step_stage(sw_rd0, sy_rd0, sw_wr1, sy_wr1, true);
    step_stage(sw_rd1, sy_rd1, sw_wr0, sy_wr0, false);

    const bool d_align16 = ((reinterpret_cast<uintptr_t>(D) & 15u) == 0u);
    if constexpr (std::is_same<OutT, float>::value) {
        const bool can_stg128 = d_align16 && ((ldc & 3) == 0) && (blk_m + wm + 15 < M);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = blk_n + wn + j;
            if (col >= N) continue;
            if (can_stg128) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&acc[g * 2 + 0][j]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&acc[g * 2 + 1][j]));
                    *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + g * 4) =
                        make_float4(f0.x, f0.y, f1.x, f1.y);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = blk_m + wm + i * 2;
                    const float2 fv = __half22float2(*reinterpret_cast<const half2 *>(&acc[i][j]));
                    if (row < M)     D[int64_t(col) * ldc + row]     = fv.x;
                    if (row + 1 < M) D[int64_t(col) * ldc + row + 1] = fv.y;
                }
            }
        }
    } else {
        const bool can_stg128 = d_align16 && ((ldc & 7) == 0) && (blk_m + wm + 15 < M);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = blk_n + wn + j;
            if (col >= N) continue;
            if (can_stg128) {
                *reinterpret_cast<uint4 *>(D + int64_t(col) * ldc + blk_m + wm + 0) =
                    make_uint4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                *reinterpret_cast<uint4 *>(D + int64_t(col) * ldc + blk_m + wm + 8) =
                    make_uint4(acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = blk_m + wm + i * 2;
                    if (row + 1 < M) {
                        *reinterpret_cast<uint32_t *>(D + int64_t(col) * ldc + row) = acc[i][j];
                    }
                }
            }
        }
    }
}

// Warp-Split Stream-K 128x128x16 Dual-SMEM HFMA2 GEMM for any 16-weight WLoader
// (deterministic FP32 workspace fixup, OutT = half or float, 2 CTAs/SM, 0 SHFL.IDX, 0 spills):
//   - Warps 0..3 (tid 0..127)  : load & store 128 rows x 16 K of W via WLoader
//   - Warps 4..7 (tid 128..255): load & store 128 cols x 16 K of Y (2x uint4)
template <typename WLoader, int BK = 16, int MIN_CTAS = 2, typename OutT = half>
__launch_bounds__(256, MIN_CTAS)
static __global__ void gemm_sk_128x128_generic_kernel(
        typename WLoader::Params wp,
        const half * __restrict__ Y,
        OutT       * __restrict__ D,
        int M, int N, int K, int ldy, int ldc, SkSchedule sk,
        float * ws_partials, int * ws_flags) {
    constexpr int STRIDE = 136;
    __shared__ alignas(16) half     sW[2][BK][STRIDE];
    __shared__ alignas(16) uint16_t sY[2][BK][STRIDE];
    __shared__ int s_bf;

    const int  tid  = threadIdx.x;
    const int  wid  = tid >> 5;
    const int  lane = tid & 31;
    const bool is_w = (tid < 128);
    const int  lidx = tid & 127;
    const int  wm   = (wid & 3) * 32 + (lane & 3) * 8;
    const int  wn   = (wid >> 2) * 64 + (lane >> 2) * 8;

    const int tiles_m = (M + 127) >> 7;
    const int n_kt    = K / BK;

    const int w_start = sk.work_start((int) blockIdx.x);
    const int w_end   = sk.work_start((int) blockIdx.x + 1);
    if (w_start >= w_end) return;

    const int t_first = w_start / n_kt;
    const int t_last  = (w_end - 1) / n_kt;
    for (int tile_id = t_last; tile_id >= t_first; --tile_id) {
        const int  t_lo     = tile_id * n_kt;
        const int  kt_start = max(w_start, t_lo) - t_lo;
        const int  kt_end   = min(w_end, t_lo + n_kt) - t_lo;
        const bool is_full  = (kt_start == 0 && kt_end == n_kt);
        const int  blk_m    = (tile_id % tiles_m) << 7;
        const int  blk_n    = (tile_id / tiles_m) << 7;

        WLoader      wl;
        const half * yp_cur = nullptr;
        bool         y_ok   = false;
        uint4        gy0    = make_uint4(0u, 0u, 0u, 0u);
        uint4        gy1    = make_uint4(0u, 0u, 0u, 0u);

        if (is_w) {
            wl.init(wp, blk_m + lidx, M, kt_start * BK);
        } else {
            y_ok   = (blk_n + lidx < N);
            yp_cur = y_ok ? (Y + int64_t(blk_n + lidx) * ldy + kt_start * BK) : nullptr;
        }

        auto pf_g = [&]() {
            if (is_w) {
                wl.load_and_advance(BK);
            } else if (y_ok) {
                gy0 = __ldg(reinterpret_cast<const uint4 *>(yp_cur + 0));
                gy1 = __ldg(reinterpret_cast<const uint4 *>(yp_cur + 8));
                yp_cur += BK;
            }
        };
        auto store_s = [&](int st) {
            if (is_w) {
                wl.template store<STRIDE>(&sW[st][0][lidx]);
            } else {
                sY[st][ 0][lidx] = (uint16_t) (gy0.x); sY[st][ 1][lidx] = (uint16_t) (gy0.x >> 16);
                sY[st][ 2][lidx] = (uint16_t) (gy0.y); sY[st][ 3][lidx] = (uint16_t) (gy0.y >> 16);
                sY[st][ 4][lidx] = (uint16_t) (gy0.z); sY[st][ 5][lidx] = (uint16_t) (gy0.z >> 16);
                sY[st][ 6][lidx] = (uint16_t) (gy0.w); sY[st][ 7][lidx] = (uint16_t) (gy0.w >> 16);
                sY[st][ 8][lidx] = (uint16_t) (gy1.x); sY[st][ 9][lidx] = (uint16_t) (gy1.x >> 16);
                sY[st][10][lidx] = (uint16_t) (gy1.y); sY[st][11][lidx] = (uint16_t) (gy1.y >> 16);
                sY[st][12][lidx] = (uint16_t) (gy1.z); sY[st][13][lidx] = (uint16_t) (gy1.z >> 16);
                sY[st][14][lidx] = (uint16_t) (gy1.w); sY[st][15][lidx] = (uint16_t) (gy1.w >> 16);
            }
        };

        uint32_t acc[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = 0u;

        pf_g();
        store_s(0);
        __syncthreads();

        auto mma = [&](int st) {
            uint4 wa[2], yb[2];
            wa[0] = *reinterpret_cast<const uint4 *>(&sW[st][0][wm]);
            yb[0] = *reinterpret_cast<const uint4 *>(&sY[st][0][wn]);
#pragma unroll
            for (int k = 0; k < BK; ++k) {
                const int sc = k & 1, sn = sc ^ 1;
                if (k + 1 < BK) {
                    wa[sn] = *reinterpret_cast<const uint4 *>(&sW[st][k + 1][wm]);
                    yb[sn] = *reinterpret_cast<const uint4 *>(&sY[st][k + 1][wn]);
                }
                const uint32_t yv[4] = { yb[sc].x, yb[sc].y, yb[sc].z, yb[sc].w };
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    hfma2_h0h1_x4(
                        acc[0][p * 2 + 0], acc[1][p * 2 + 0], acc[2][p * 2 + 0], acc[3][p * 2 + 0],
                        acc[0][p * 2 + 1], acc[1][p * 2 + 1], acc[2][p * 2 + 1], acc[3][p * 2 + 1],
                        wa[sc].x, wa[sc].y, wa[sc].z, wa[sc].w, yv[p]);
                }
            }
        };

        int st = 0;
        for (int kt = kt_start; kt + 1 < kt_end; ++kt) {
            pf_g();
            mma(st);
            st ^= 1;
            store_s(st);
            __syncthreads();
        }
        mma(st);

        if (kt_end < n_kt) {
            uint32_t * dst_p = reinterpret_cast<uint32_t *>(ws_partials) + int64_t(blockIdx.x) * 8192 + tid;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst_p[(j * 4 + i) * 256] = acc[i][j];
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicExch(&ws_flags[blockIdx.x], 1);
            continue;
        }

        const bool d_align16 = ((reinterpret_cast<uintptr_t>(D) & 15u) == 0u);
        if (is_full) {
            if constexpr (std::is_same<OutT, float>::value) {
                const bool can_stg128 = d_align16 && ((ldc & 3) == 0) && (blk_m + wm + 7 < M);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = blk_n + wn + j;
                    if (col >= N) continue;
                    if (can_stg128) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&acc[0][j]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&acc[1][j]));
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&acc[2][j]));
                        const float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&acc[3][j]));
                        *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + 0) = make_float4(f0.x, f0.y, f1.x, f1.y);
                        *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int row = blk_m + wm + i * 2;
                            const float2 fv = __half22float2(*reinterpret_cast<const half2 *>(&acc[i][j]));
                            if (row < M)     D[int64_t(col) * ldc + row]     = fv.x;
                            if (row + 1 < M) D[int64_t(col) * ldc + row + 1] = fv.y;
                        }
                    }
                }
            } else {
                const bool can_stg128 = d_align16 && ((ldc & 7) == 0) && (blk_m + wm + 7 < M);
                const bool even_ldc   = ((ldc & 1) == 0) && ((reinterpret_cast<uintptr_t>(D) & 3u) == 0u);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = blk_n + wn + j;
                    if (col >= N) continue;
                    if (can_stg128) {
                        *reinterpret_cast<uint4 *>(D + int64_t(col) * ldc + blk_m + wm) =
                            make_uint4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int row = blk_m + wm + i * 2;
                            if (even_ldc && row + 1 < M) {
                                *reinterpret_cast<uint32_t *>(D + int64_t(col) * ldc + row) = acc[i][j];
                            } else {
                                const half2 h = *reinterpret_cast<const half2 *>(&acc[i][j]);
                                if (row < M)     D[int64_t(col) * ldc + row]     = __low2half(h);
                                if (row + 1 < M) D[int64_t(col) * ldc + row + 1] = __high2half(h);
                            }
                        }
                    }
                }
            }
        } else {
            if (tid == 0) {
                const int bf = sk.first_helper((int) blockIdx.x, t_lo);
                for (int h = bf; h < (int) blockIdx.x; ++h) {
                    while (ld_global_cv_s32(&ws_flags[h]) == 0) {}
                }
                __threadfence();
                s_bf = bf;
            }
            __syncthreads();
            const int b_first = s_bf;
            const bool can_stg128 = d_align16 && (std::is_same<OutT, float>::value
                ? (((ldc & 3) == 0) && (blk_m + wm + 7 < M))
                : (((ldc & 7) == 0) && (blk_m + wm + 7 < M)));
            const bool even_ldc = ((ldc & 1) == 0) && ((reinterpret_cast<uintptr_t>(D) & 3u) == 0u);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = blk_n + wn + j;
                if (col >= N) continue;
                float fv[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&acc[i][j]));
                    fv[i * 2 + 0] = f2.x;
                    fv[i * 2 + 1] = f2.y;
                }
                for (int h = b_first; h < (int) blockIdx.x; ++h) {
                    const uint32_t * src_p = reinterpret_cast<const uint32_t *>(ws_partials) + int64_t(h) * 8192 + (j * 4) * 256 + tid;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t u = ld_global_cv_u32(&src_p[i * 256]);
                        const float2 p2  = __half22float2(*reinterpret_cast<const half2 *>(&u));
                        fv[i * 2 + 0] += p2.x;
                        fv[i * 2 + 1] += p2.y;
                    }
                }
                if constexpr (std::is_same<OutT, float>::value) {
                    if (can_stg128) {
                        *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + 0) = make_float4(fv[0], fv[1], fv[2], fv[3]);
                        *reinterpret_cast<float4 *>(D + int64_t(col) * ldc + blk_m + wm + 4) = make_float4(fv[4], fv[5], fv[6], fv[7]);
                    } else {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int row = blk_m + wm + r;
                            if (row < M) D[int64_t(col) * ldc + row] = fv[r];
                        }
                    }
                } else {
                    if (can_stg128) {
                        const half2 h0 = __floats2half2_rn(fv[0], fv[1]);
                        const half2 h1 = __floats2half2_rn(fv[2], fv[3]);
                        const half2 h2 = __floats2half2_rn(fv[4], fv[5]);
                        const half2 h3 = __floats2half2_rn(fv[6], fv[7]);
                        *reinterpret_cast<uint4 *>(D + int64_t(col) * ldc + blk_m + wm) = make_uint4(
                            *reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1),
                            *reinterpret_cast<const uint32_t *>(&h2), *reinterpret_cast<const uint32_t *>(&h3));
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int row = blk_m + wm + i * 2;
                            if (even_ldc && row + 1 < M) {
                                *reinterpret_cast<half2 *>(D + int64_t(col) * ldc + row) =
                                    __floats2half2_rn(fv[i * 2 + 0], fv[i * 2 + 1]);
                            } else {
                                if (row < M)     D[int64_t(col) * ldc + row]     = __float2half_rn(fv[i * 2 + 0]);
                                if (row + 1 < M) D[int64_t(col) * ldc + row + 1] = __float2half_rn(fv[i * 2 + 1]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                for (int h = b_first; h < (int) blockIdx.x; ++h) {
                    atomicExch(&ws_flags[h], 0);
                }
            }
        }
        if (tile_id > t_first) __syncthreads();
    }
}

// Generic host launcher with combinatorial optimal routing + deterministic Stream-K FP32 fixup:
//   N=1..8     : 1D SHFL_X (K_LANES=16, 0 SMEM, 0 BAR, FP32 flush)
//   N=9..16    : 32x16x32  (1-warp, 0 BAR, FP32 flush + fixup)
//   N=17..32   : 64x32x32  (4-warp, FP32 flush + fixup)
//   N=33..96   : 64x64x32  (4-warp, 8x4/thr, 4 CTAs/SM, FP32 flush + fixup)
//   N>96       : 64x128x32 (4-warp, 3 CTAs/SM, FP32 flush + fixup) or 128x128 FP32-acc (N>=1024, Fp16WLoader)
//   N>=128, M>=128 (OutT=half, !FP32_ACC_F16): 256x128 (pure HFMA2) or SK128 (FP32 fixup)
// Precision:
//   - OutT=float or FP32_ACC_F16=true: periodic FP32 flush every K_FLUSH (NMSE ~5e-6, safe on biased/outlier data).
//   - OutT=half with FP32_ACC_F16=false on N>=128, M>=128: opt-in pure FP16 accumulation (zero-mean LLM weights).
//   - Pass num_sms=0 (default) to auto-detect SMs; pass ws=nullptr for automatic per-(device,stream) workspace.
template <typename WLoader, int K_FLUSH = 256, typename OutT = float, bool FP32_ACC_F16 = true>
inline cudaError_t gemm(
        typename WLoader::Params wp,
        const half * Y, OutT * D,
        int M, int N, int K,
        int ldy, int ldc,
        int num_sms = 0,
        cudaStream_t stream = 0,
        bool allow_sk = true,
        Workspace * ws = nullptr) {
    if (M == 0 || N == 0) return cudaSuccess;
    if (M < 0 || N < 0 || K < 0 || ldc < M || ldy < K || (ldy & 7) != 0 ||
        Y == nullptr || D == nullptr || (reinterpret_cast<uintptr_t>(Y) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if constexpr (std::is_same<WLoader, Fp16WLoader>::value) {
        if (wp.W == nullptr || (reinterpret_cast<uintptr_t>(wp.W) & 15u) != 0u ||
            wp.ldw < K || (wp.ldw & 7) != 0) return cudaErrorInvalidValue;
    }
    if (K == 0) return detail::zero_out_2d(D, M, N, ldc, stream);
    if ((K & 15) != 0) return cudaErrorInvalidValue;

    num_sms = detail::resolve_num_sms(num_sms);

    if constexpr (detail::has_unpack_h2<WLoader>::value) {
        if (N >= 1 && N <= 8 && (K & 255) == 0) {
            return gemv_shfl<WLoader, OutT>(wp, Y, D, M, N, K, ldy, ldc, stream);
        }
    }

    const bool out_pair_ok = ((M & 1) == 0) && ((ldc & 1) == 0) &&
                             ((reinterpret_cast<uintptr_t>(D) & (sizeof(OutT) * 2u - 1u)) == 0u);

    auto dispatch = [&](auto bm_tag, auto bn_tag, auto bk_tag, auto thr_tag, auto mc_tag, auto force_sk_tag) -> cudaError_t {
        constexpr int BM       = decltype(bm_tag)::value;
        constexpr int BN       = decltype(bn_tag)::value;
        constexpr int BK       = decltype(bk_tag)::value;
        constexpr int THR      = decltype(thr_tag)::value;
        constexpr int MC       = decltype(mc_tag)::value;
        constexpr bool F_SK    = decltype(force_sk_tag)::value;
        if (K < BK || (K % BK) != 0) return cudaErrorInvalidValue;
        const int tiles_m      = (M + BM - 1) / BM;
        const int tiles_n      = (N + BN - 1) / BN;
        const int total_tiles  = tiles_m * tiles_n;
        const int total_work   = total_tiles * (K / BK);
        const int eff_mc       = detail::clamp_ctas_per_sm<gemm_kernel<WLoader, OutT, BM, BN, BK, THR, K_FLUSH, true, MC>>(THR, MC);
        const int sk_mc        = (THR == 32 && eff_mc > 8) ? 8 : ((THR == 128 && total_tiles <= num_sms + (num_sms >> 2) && eff_mc > 2) ? 2 : eff_mc);
        const int max_sk_ctas  = num_sms * sk_mc;
        const int split_cap    = total_tiles * 8;
        int n_ctas             = (total_work < max_sk_ctas) ? total_work : max_sk_ctas;
        if (split_cap < n_ctas) n_ctas = split_cap;
        const int rem          = total_tiles % n_ctas;
        const int waves        = (total_tiles + n_ctas - 1) / n_ctas;
        const bool use_sk      = allow_sk && (K >= K_FLUSH) && (n_ctas > 0) &&
                                 (F_SK || total_tiles < n_ctas || (rem != 0 && total_tiles * 100 < waves * n_ctas * 92));
        if (use_sk) {
            float * ws_p = nullptr;
            int   * ws_f = nullptr;
            cudaError_t err = detail::acquire_workspace(ws, stream, (size_t) n_ctas * BM * BN, n_ctas, ws_p, ws_f);
            if (err != cudaSuccess) return err;
            gemm_kernel<WLoader, OutT, BM, BN, BK, THR, K_FLUSH, true, MC><<<n_ctas, THR, 0, stream>>>(
                wp, Y, D, M, N, K, ldy, ldc, SkSchedule::make(total_work, n_ctas), ws_p, ws_f);
        } else {
            dim3 grid(tiles_m, tiles_n);
            gemm_kernel<WLoader, OutT, BM, BN, BK, THR, K_FLUSH, false, MC><<<grid, THR, 0, stream>>>(
                wp, Y, D, M, N, K, ldy, ldc, SkSchedule::make(0, 0), nullptr, nullptr);
        }
        return cudaGetLastError();
    };

    if (N <= 16 || M <= 32) {
        return dispatch(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{},
                        std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{},
                        std::integral_constant<int, 12>{}, std::false_type{});
    } else if (N <= 32) {
        return dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{},
                        std::integral_constant<int, 32>{}, std::integral_constant<int, 128>{},
                        std::integral_constant<int, 4>{}, std::false_type{});
    } else {
        if constexpr (std::is_same<WLoader, Fp16WLoader>::value) {
            const int t128 = ((M + 127) >> 7) * ((N + 127) >> 7);
            const bool ok128_k = ((K & 15) == 0 && K >= 16);
            if constexpr (std::is_same<OutT, half>::value && !FP32_ACC_F16) {
                if (ok128_k && N >= 128 && M >= 128) {
                    const int n_ctas = num_sms * detail::clamp_ctas_per_sm<gemm_sk_128x128_f16_kernel<16, 2, half>>(256, 2);
                    if (out_pair_ok && M >= 256 && (K & 31) == 0 && K >= 32) {
                        const int t256  = ((M + 255) >> 8) * ((N + 127) >> 7);
                        const int waves = (t256 + n_ctas - 1) / n_ctas;
                        if (t256 * 100 >= waves * n_ctas * 85) {
                            dim3 g((unsigned int) ((M + 255) >> 8), (unsigned int) ((N + 127) >> 7));
                            gemm_256x128_f16_kernel<8><<<g, 256, 0, stream>>>(
                                wp.W, Y, D, M, N, K, wp.ldw, ldy, ldc);
                            return cudaGetLastError();
                        }
                    }
                    if (allow_sk && (K >= K_FLUSH || (K & 31) != 0)) {
                        const int tw128 = t128 * (K >> 4);
                        const int sk_ctas = detail::pick_sk128_ctas(t128, K >> 4, n_ctas, num_sms);
                        float * ws_p = nullptr;
                        int   * ws_f = nullptr;
                        cudaError_t err = detail::acquire_workspace(ws, stream, (size_t) sk_ctas * 8192, sk_ctas, ws_p, ws_f);
                        if (err != cudaSuccess) return err;
                        gemm_sk_128x128_f16_kernel<16, 2, half><<<sk_ctas, 256, 0, stream>>>(
                            wp.W, Y, D, M, N, K, wp.ldw, ldy, ldc, SkSchedule::make(tw128, sk_ctas), ws_p, ws_f);
                        return cudaGetLastError();
                    }
                }
            } else {
                if (out_pair_ok && ok128_k && N >= 1024 && t128 >= num_sms * 6) {
                    dim3 g((unsigned int) ((M + 127) >> 7), (unsigned int) ((N + 127) >> 7));
                    gemm_128x128_f16_kernel<OutT, 16, 8, K_FLUSH><<<g, 256, 0, stream>>>(
                        wp.W, Y, D, M, N, K, wp.ldw, ldy, ldc);
                    return cudaGetLastError();
                }
            }
            if (N > 96) {
                return dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int, 128>{},
                                std::integral_constant<int, 32>{}, std::integral_constant<int, 128>{},
                                std::integral_constant<int, 3>{}, std::true_type{});
            }
        } else {
            if constexpr (std::is_same<OutT, half>::value && !FP32_ACC_F16) {
                const bool ok128_k = ((K & 15) == 0 && K >= 16);
                if (ok128_k && N >= 128 && M >= 128) {
                    const int t128 = ((M + 127) >> 7) * ((N + 127) >> 7);
                    const int n_ctas = num_sms * detail::clamp_ctas_per_sm<gemm_sk_128x128_generic_kernel<WLoader, 16, 2, half>>(256, 2);
                    if constexpr (detail::prefer_256x128<WLoader>::value) {
                        if (out_pair_ok && M >= 256 && (K & 31) == 0 && K >= 32) {
                            const int t256  = ((M + 255) >> 8) * ((N + 127) >> 7);
                            const int waves = (t256 + n_ctas - 1) / n_ctas;
                            if (t256 * 100 >= waves * n_ctas * 85) {
                                dim3 g((unsigned int) ((M + 255) >> 8), (unsigned int) ((N + 127) >> 7));
                                gemm_256x128_generic_kernel<WLoader, 8><<<g, 256, 0, stream>>>(
                                    wp, Y, D, M, N, K, ldy, ldc);
                                return cudaGetLastError();
                            }
                        }
                    }
                    if (allow_sk && (K >= K_FLUSH || (K & 31) != 0)) {
                        const int tw128 = t128 * (K >> 4);
                        const int sk_ctas = detail::pick_sk128_ctas(t128, K >> 4, n_ctas, num_sms);
                        float * ws_p = nullptr;
                        int   * ws_f = nullptr;
                        cudaError_t err = detail::acquire_workspace(ws, stream, (size_t) sk_ctas * 8192, sk_ctas, ws_p, ws_f);
                        if (err != cudaSuccess) return err;
                        gemm_sk_128x128_generic_kernel<WLoader, 16, 2, half><<<sk_ctas, 256, 0, stream>>>(
                            wp, Y, D, M, N, K, ldy, ldc, SkSchedule::make(tw128, sk_ctas), ws_p, ws_f);
                        return cudaGetLastError();
                    }
                }
            }
            if (N > 96) {
                return dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int, 128>{},
                                std::integral_constant<int, 32>{}, std::integral_constant<int, 128>{},
                                std::integral_constant<int, 3>{}, std::true_type{});
            }
        }
        return dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                        std::integral_constant<int, 32>{}, std::integral_constant<int, 128>{},
                        std::integral_constant<int, 4>{}, std::false_type{});
    }
}

// Host launcher: D[N, M] (float) = W[M, K] * Y[N, K]^T (periodic FP32 flush + deterministic fixup, NMSE ~5e-6)
inline cudaError_t gemm_f16(
        const half * W, const half * Y, float * D,
        int M, int N, int K,
        int ldw, int ldy, int ldc,
        int num_sms = 0,
        cudaStream_t stream = 0,
        bool allow_sk = true,
        Workspace * ws = nullptr) {
    return gemm<Fp16WLoader, 256, float, true>({ W, ldw }, Y, D, M, N, K, ldy, ldc, num_sms, stream, allow_sk, ws);
}

// Host launcher: D[N, M] (half) = W[M, K] * Y[N, K]^T (SAFE default: periodic FP32 flush + deterministic fixup)
inline cudaError_t gemm_f16_to_f16(
        const half * W, const half * Y, half * D,
        int M, int N, int K,
        int ldw, int ldy, int ldc,
        int num_sms = 0,
        cudaStream_t stream = 0,
        bool allow_sk = true,
        Workspace * ws = nullptr) {
    return gemm<Fp16WLoader, 256, half, true>({ W, ldw }, Y, D, M, N, K, ldy, ldc, num_sms, stream, allow_sk, ws);
}

// Backward-compatible alias for safe FP32-flushed F16 -> F16 GEMM.
inline cudaError_t gemm_f16_to_f16_safe(
        const half * W, const half * Y, half * D,
        int M, int N, int K,
        int ldw, int ldy, int ldc,
        int num_sms = 0,
        cudaStream_t stream = 0,
        bool allow_sk = true,
        Workspace * ws = nullptr) {
    return gemm<Fp16WLoader, 256, half, true>({ W, ldw }, Y, D, M, N, K, ldy, ldc, num_sms, stream, allow_sk, ws);
}

// Explicit opt-in pure-FP16-accum F16 -> F16 GEMM (256x128 / SK128; peak 16-17 TF on zero-mean LLM weights).
inline cudaError_t gemm_f16_to_f16_fast(
        const half * W, const half * Y, half * D,
        int M, int N, int K,
        int ldw, int ldy, int ldc,
        int num_sms = 0,
        cudaStream_t stream = 0,
        bool allow_sk = true,
        Workspace * ws = nullptr) {
    return gemm<Fp16WLoader, 256, half, false>({ W, ldw }, Y, D, M, N, K, ldy, ldc, num_sms, stream, allow_sk, ws);
}

// Explicit opt-in fast pure-FP16-accum GEMM for ANY WLoader -> OutT (half or float):
// - Large shapes (t256 >= 85% wave): 256x128 HFMA2 kernel with fused OutT epilogue (16.4+ T).
// - Medium/uneven shapes (N>=128, M>=128): SK128 with deterministic FP32 fixup (native half or float, 0 widen!).
// - Smaller shapes (N<128): gemm<WLoader, 256, OutT, true> (FP32 flush + deterministic fixup).
// - NOTE: Pure-FP16 256x128 has FP16 dynamic range (<=65504) and can stagnate on strongly biased W at K>=4096.
//   Use gemm_f16 / gemm_f16_to_f16 for guaranteed NMSE ~5e-6 on arbitrary distributions.
template <typename WLoader, typename OutT = float>
inline cudaError_t gemm_fast(
        typename WLoader::Params wp,
        const half * Y, OutT * D,
        int M, int N, int K,
        int ldy, int ldc,
        int num_sms = 0,
        cudaStream_t stream = 0,
        bool allow_sk = true,
        Workspace * ws = nullptr) {
    if (M == 0 || N == 0) return cudaSuccess;
    if (M < 0 || N < 0 || K < 0 || ldc < M || ldy < K || (ldy & 7) != 0 ||
        Y == nullptr || D == nullptr || (reinterpret_cast<uintptr_t>(Y) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if constexpr (std::is_same<WLoader, Fp16WLoader>::value) {
        if (wp.W == nullptr || (reinterpret_cast<uintptr_t>(wp.W) & 15u) != 0u ||
            wp.ldw < K || (wp.ldw & 7) != 0) return cudaErrorInvalidValue;
    }
    if (K == 0) return detail::zero_out_2d(D, M, N, ldc, stream);
    if ((K & 15) != 0) return cudaErrorInvalidValue;

    num_sms = detail::resolve_num_sms(num_sms);

    if (N >= 128 && M >= 128 && (K & 15) == 0 && K >= 16) {
        const bool out_pair_ok = std::is_same<OutT, float>::value
            ? true
            : (((M & 1) == 0) && ((ldc & 1) == 0) && ((reinterpret_cast<uintptr_t>(D) & 3u) == 0u));
        if constexpr (std::is_same<WLoader, Fp16WLoader>::value) {
            const int n_ctas = num_sms * detail::clamp_ctas_per_sm<gemm_sk_128x128_f16_kernel<16, 2, OutT>>(256, 2);
            if (out_pair_ok && M >= 256 && (K & 31) == 0 && K >= 32) {
                const int t256  = ((M + 255) >> 8) * ((N + 127) >> 7);
                const int waves = (t256 + n_ctas - 1) / n_ctas;
                if (t256 * 100 >= waves * n_ctas * 85) {
                    dim3 g((unsigned int) ((M + 255) >> 8), (unsigned int) ((N + 127) >> 7));
                    gemm_256x128_f16_kernel<8, OutT><<<g, 256, 0, stream>>>(
                        wp.W, Y, D, M, N, K, wp.ldw, ldy, ldc);
                    return cudaGetLastError();
                }
            }
            if (allow_sk && (K >= 256 || (K & 31) != 0)) {
                const int t128  = ((M + 127) >> 7) * ((N + 127) >> 7);
                const int tw128 = t128 * (K >> 4);
                const int sk_ctas = detail::pick_sk128_ctas(t128, K >> 4, n_ctas, num_sms);
                float * ws_p = nullptr;
                int   * ws_f = nullptr;
                cudaError_t err = detail::acquire_workspace(ws, stream, (size_t) sk_ctas * 8192, sk_ctas, ws_p, ws_f);
                if (err != cudaSuccess) return err;
                gemm_sk_128x128_f16_kernel<16, 2, OutT><<<sk_ctas, 256, 0, stream>>>(
                    wp.W, Y, D, M, N, K, wp.ldw, ldy, ldc, SkSchedule::make(tw128, sk_ctas), ws_p, ws_f);
                return cudaGetLastError();
            }
        } else {
            const int n_ctas = num_sms * detail::clamp_ctas_per_sm<gemm_sk_128x128_generic_kernel<WLoader, 16, 2, OutT>>(256, 2);
            if constexpr (detail::prefer_256x128<WLoader>::value) {
                if (out_pair_ok && M >= 256 && (K & 31) == 0 && K >= 32) {
                    const int t256  = ((M + 255) >> 8) * ((N + 127) >> 7);
                    const int waves = (t256 + n_ctas - 1) / n_ctas;
                    if (t256 * 100 >= waves * n_ctas * 85) {
                        dim3 g((unsigned int) ((M + 255) >> 8), (unsigned int) ((N + 127) >> 7));
                        gemm_256x128_generic_kernel<WLoader, 8, OutT><<<g, 256, 0, stream>>>(
                            wp, Y, D, M, N, K, ldy, ldc);
                        return cudaGetLastError();
                    }
                }
            }
            if (allow_sk && (K >= 256 || (K & 31) != 0)) {
                const int t128  = ((M + 127) >> 7) * ((N + 127) >> 7);
                const int tw128 = t128 * (K >> 4);
                const int sk_ctas = detail::pick_sk128_ctas(t128, K >> 4, n_ctas, num_sms);
                float * ws_p = nullptr;
                int   * ws_f = nullptr;
                cudaError_t err = detail::acquire_workspace(ws, stream, (size_t) sk_ctas * 8192, sk_ctas, ws_p, ws_f);
                if (err != cudaSuccess) return err;
                gemm_sk_128x128_generic_kernel<WLoader, 16, 2, OutT><<<sk_ctas, 256, 0, stream>>>(
                    wp, Y, D, M, N, K, ldy, ldc, SkSchedule::make(tw128, sk_ctas), ws_p, ws_f);
                return cudaGetLastError();
            }
        }
    }
    return gemm<WLoader, 256, OutT, true>(wp, Y, D, M, N, K, ldy, ldc, num_sms, stream, allow_sk, ws);
}

inline cudaError_t gemm_f16_fast_to_f32(
        const half * W, const half * Y, float * D,
        int M, int N, int K,
        int ldw, int ldy, int ldc,
        int num_sms = 0,
        cudaStream_t stream = 0,
        bool allow_sk = true,
        Workspace * ws = nullptr) {
    return gemm_fast<Fp16WLoader, float>({ W, ldw }, Y, D, M, N, K, ldy, ldc, num_sms, stream, allow_sk, ws);
}

// ----------------------------------------------------------------------------
// Persistent Grouped-MoE GEMM (1 launch for E uneven experts, 0 atomicAdd on D)
//   Supports OutT = float or OutT = half (vectorized STG.128) + O(log E) binary search.
// ----------------------------------------------------------------------------

template <typename WLoader, typename OutT = float>
struct GroupedDesc {
    typename WLoader::Params wp;
    const half * Y;
    OutT       * D;
    int          M;
    int          N;
    int          K;
    int          ldy;
    int          ldc;
    int          tile_start;
    int          tile_end;
};

template <typename WLoader, typename OutT, int BM, int BN, int BK, int THR, int K_FLUSH, int MIN_CTAS>
__launch_bounds__(THR, MIN_CTAS)
static __global__ void gemm_grouped_kernel(
        const GroupedDesc<WLoader, OutT> * __restrict__ descs,
        int n_groups,
        int total_tiles,
        int * __restrict__ tile_ctr) {
    constexpr int NW         = THR >> 5;
    constexpr int WARP_N     = BN / NW;
    constexpr int TN         = WARP_N / 4;
    constexpr int PAIRS      = WARP_N / 2;
    constexpr int K_GRPS     = 32 / PAIRS;
    constexpr int K_PER_LANE = BK / K_GRPS;
    constexpr int TM         = BM / 8;
    constexpr int TM2        = TM / 2;
    constexpr int SW_STRIDE  = BM + 8;
    constexpr int SW_STAGE   = BK * SW_STRIDE;
    constexpr int TPC        = K_FLUSH / BK;

    static_assert((BM * BK) / THR == 16, "tile geometry must stage 16 weights/thread");
    static_assert(K_PER_LANE == 4 || K_PER_LANE == 8, "K_PER_LANE must be 4 or 8");

    __shared__ alignas(16) half sW[2][BK][SW_STRIDE];
    __shared__ int s_gtile;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int lm      = lane & 7;
    const int ln      = lane >> 3;
    const int tm_base = lm * TM;
    const int tn_base = wid * WARP_N + ln * TN;

    const int w_r    = tid & (BM - 1);
    const int w_h    = tid / BM;
    const int y_pair = lane & (PAIRS - 1);
    const int y_kgrp = lane / PAIRS;
    const int y_col0 = wid * WARP_N + y_pair * 2;
    const int y_k0   = y_kgrp * K_PER_LANE;

    half * sW_rd_base = &sW[0][0][tm_base];
    half * sW_wr_base = &sW[0][w_h * 16][w_r];

    auto sync_cta = [&]() {
        if constexpr (THR > 32) {
            __syncthreads();
        } else {
            __syncwarp();
        }
    };

    auto next_tile = [&](int & strided_id) -> int {
        if (tile_ctr != nullptr) {
            int gt = 0;
            if constexpr (THR == 32) {
                if (lane == 0) gt = atomicAdd(tile_ctr, 1);
                return __shfl_sync(0xffffffffu, gt, 0);
            } else {
                if (tid == 0) s_gtile = atomicAdd(tile_ctr, 1);
                __syncthreads();
                return s_gtile;
            }
        }
        const int gt = strided_id;
        strided_id += gridDim.x;
        return gt;
    };

    int strided_id = blockIdx.x;
    int cur_g = 0;
    while (true) {
        const int gtile = next_tile(strided_id);
        if (gtile >= total_tiles) break;

        if (gtile >= descs[cur_g].tile_end) {
            int lo = cur_g + 1;
            int hi = n_groups - 1;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (gtile >= descs[mid].tile_end) lo = mid + 1;
                else                              hi = mid;
            }
            cur_g = lo;
        }
        const GroupedDesc<WLoader, OutT> d = descs[cur_g];
        const int local_tile = gtile - d.tile_start;
        const int tiles_m    = (d.M + BM - 1) / BM;
        const int blk_m      = (local_tile % tiles_m) * BM;
        const int blk_n      = (local_tile / tiles_m) * BN;
        const int n_kt       = d.K / BK;

        WLoader wloader;
        wloader.init(d.wp, blk_m + w_r, d.M, w_h * 16);

        const bool y0_ok = (blk_n + y_col0 + 0 < d.N);
        const bool y1_ok = (blk_n + y_col0 + 1 < d.N);
        const half * Yp0 = y0_ok ? (d.Y + int64_t(blk_n + y_col0 + 0) * d.ldy + y_k0) : nullptr;
        const half * Yp1 = y1_ok ? (d.Y + int64_t(blk_n + y_col0 + 1) * d.ldy + y_k0) : nullptr;

        uint32_t h_acc[TM2][TN];
        float    f_acc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM2; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
                h_acc[i][j] = 0u;
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
                f_acc[i][j] = 0.0f;

        uint32_t y_reg[K_PER_LANE];
        using YVec = typename std::conditional<K_PER_LANE == 8, uint4, uint2>::type;
        YVec yr0_pf, yr1_pf;
        if constexpr (K_PER_LANE == 8) {
            yr0_pf = make_uint4(0u, 0u, 0u, 0u);
            yr1_pf = make_uint4(0u, 0u, 0u, 0u);
        } else {
            yr0_pf = make_uint2(0u, 0u);
            yr1_pf = make_uint2(0u, 0u);
        }

        auto pf_y_adv = [&]() {
            if (y0_ok) { yr0_pf = __ldg(reinterpret_cast<const YVec *>(Yp0)); Yp0 += BK; }
            if (y1_ok) { yr1_pf = __ldg(reinterpret_cast<const YVec *>(Yp1)); Yp1 += BK; }
        };
        auto commit_y = [&]() {
            if constexpr (K_PER_LANE == 8) pack_pair_k8(yr0_pf, yr1_pf, y_reg);
            else                           pack_pair_k4(yr0_pf, yr1_pf, y_reg);
        };

        wloader.load_and_advance(BK);
        pf_y_adv();
        wloader.store<SW_STRIDE>(sW_wr_base);
        commit_y();
        sync_cta();

        int st_off = 0;
        int fc = 0;
        for (int kt = 0; kt + 1 < n_kt; ++kt) {
            wloader.load_and_advance(BK);
            pf_y_adv();
            mma_k_tile_ptr<BK, TN, PAIRS, K_PER_LANE, SW_STRIDE, TM2>(sW_rd_base + st_off, ln, y_reg, h_acc);
            if (++fc == TPC) {
                flush_f32_unscaled<TN, TM2>(h_acc, f_acc);
                fc = 0;
            }
            st_off ^= SW_STAGE;
            wloader.store<SW_STRIDE>(sW_wr_base + st_off);
            commit_y();
            sync_cta();
        }
        mma_k_tile_ptr<BK, TN, PAIRS, K_PER_LANE, SW_STRIDE, TM2>(sW_rd_base + st_off, ln, y_reg, h_acc);
        flush_f32_unscaled<TN, TM2>(h_acc, f_acc);

        if constexpr (std::is_same<OutT, half>::value) {
            const bool can_stg128 = (TM == 8) && ((reinterpret_cast<uintptr_t>(d.D) & 15u) == 0u) &&
                                    ((d.ldc & 7) == 0) && (blk_m + tm_base + 7 < d.M);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = blk_n + tn_base + j;
                if (col >= d.N) continue;
                if (can_stg128) {
                    const half2 v0 = __floats2half2_rn(f_acc[0][j], f_acc[1][j]);
                    const half2 v1 = __floats2half2_rn(f_acc[2][j], f_acc[3][j]);
                    const half2 v2 = __floats2half2_rn(f_acc[4][j], f_acc[5][j]);
                    const half2 v3 = __floats2half2_rn(f_acc[6][j], f_acc[7][j]);
                    *reinterpret_cast<uint4 *>(d.D + int64_t(col) * d.ldc + blk_m + tm_base) = make_uint4(
                        *reinterpret_cast<const uint32_t *>(&v0),
                        *reinterpret_cast<const uint32_t *>(&v1),
                        *reinterpret_cast<const uint32_t *>(&v2),
                        *reinterpret_cast<const uint32_t *>(&v3));
                } else {
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        const int row = blk_m + tm_base + i;
                        if (row < d.M) {
                            d.D[int64_t(col) * d.ldc + row] = __float2half_rn(f_acc[i][j]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = blk_n + tn_base + j;
                if (col < d.N) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        const int row = blk_m + tm_base + i;
                        if (row < d.M) {
                            d.D[int64_t(col) * d.ldc + row] = f_acc[i][j];
                        }
                    }
                }
            }
        }
        sync_cta();
    }
}

template <int BM = 64, int BN = 32>
struct GroupedPlan {
    static constexpr int kBM = BM;
    static constexpr int kBN = BN;
    int total_tiles = 0;
};

template <int BM = 64, int BN = 32, typename WLoader, typename OutT = float>
inline int prepare_grouped_descs(GroupedDesc<WLoader, OutT> * h_descs, int n_groups) {
    static_assert((BM == 64 && BN == 32) || (BM == 32 && BN == 16),
                  "prepare_grouped_descs supports 64x32 (BK=32) or 32x16 (BK=16)");
    constexpr int BK = (BM == 64) ? 32 : 16;
    if (n_groups < 0) return -1;
    int acc = 0;
    for (int g = 0; g < n_groups; ++g) {
        const auto & d = h_descs[g];
        if (d.M < 0 || d.N < 0 || d.K < 0) return -1;
        h_descs[g].tile_start = acc;
        if (d.M == 0 || d.N == 0) {
            h_descs[g].tile_end = acc;
            continue;
        }
        if (d.K < BK || (d.K % BK) != 0 || d.ldc < d.M || d.ldy < d.K || (d.ldy & 7) != 0 ||
            d.Y == nullptr || d.D == nullptr || (reinterpret_cast<uintptr_t>(d.Y) & 15u) != 0u) {
            return -1;
        }
        if constexpr (std::is_same<WLoader, Fp16WLoader>::value) {
            if (d.wp.W == nullptr || (reinterpret_cast<uintptr_t>(d.wp.W) & 15u) != 0u ||
                d.wp.ldw < d.K || (d.wp.ldw & 7) != 0) return -1;
        }
        const int tm = (d.M + BM - 1) / BM;
        const int tn = (d.N + BN - 1) / BN;
        acc += tm * tn;
        h_descs[g].tile_end = acc;
    }
    return acc;
}

template <int BM = 64, int BN = 32, typename WLoader, typename OutT = float>
inline GroupedPlan<BM, BN> prepare_grouped_plan(GroupedDesc<WLoader, OutT> * h_descs, int n_groups) {
    return GroupedPlan<BM, BN>{ prepare_grouped_descs<BM, BN>(h_descs, n_groups) };
}

// Persistent Grouped-MoE launcher: default 64x32x32 (THR=128, MIN_CTAS=4 -> +33-60% over BK=16!).
template <typename WLoader, int BM = 64, int BN = 32, int K_FLUSH = 256, typename OutT = float>
inline cudaError_t gemm_grouped(
        const GroupedDesc<WLoader, OutT> * d_descs,
        int n_groups,
        int total_tiles,
        int * d_tile_ctr = nullptr,
        int num_sms = 0,
        cudaStream_t stream = 0) {
    static_assert((BM == 64 && BN == 32) || (BM == 32 && BN == 16),
                  "gemm_grouped supports 64x32 (BK=32, THR=128) or 32x16 (BK=16, THR=32, 1-warp)");
    constexpr int BK       = (BM == 64) ? 32  : 16;
    constexpr int THR      = (BM == 64) ? 128 : 32;
    constexpr int MIN_CTAS = (BM == 64) ? 4   : 12;
    if (total_tiles < 0 || n_groups < 0) return cudaErrorInvalidValue;
    if (total_tiles == 0 || n_groups == 0) return cudaSuccess;
    num_sms = detail::resolve_num_sms(num_sms);
    if (d_tile_ctr != nullptr) {
        cudaError_t err = cudaMemsetAsync(d_tile_ctr, 0, sizeof(int), stream);
        if (err != cudaSuccess) return err;
    }
    const int max_ctas = num_sms * MIN_CTAS;
    const int grid = (total_tiles < max_ctas) ? total_tiles : max_ctas;
    gemm_grouped_kernel<WLoader, OutT, BM, BN, BK, THR, K_FLUSH, MIN_CTAS><<<grid, THR, 0, stream>>>(
        d_descs, n_groups, total_tiles, d_tile_ctr);
    return cudaGetLastError();
}

// Type-safe Grouped-MoE launcher binding prepare_grouped_plan<BM, BN> to gemm_grouped<BM, BN>.
template <typename WLoader, int BM, int BN, int K_FLUSH = 256, typename OutT = float>
inline cudaError_t gemm_grouped(
        const GroupedDesc<WLoader, OutT> * d_descs,
        int n_groups,
        GroupedPlan<BM, BN> plan,
        int * d_tile_ctr = nullptr,
        int num_sms = 0,
        cudaStream_t stream = 0) {
    return gemm_grouped<WLoader, BM, BN, K_FLUSH, OutT>(
        d_descs, n_groups, plan.total_tiles, d_tile_ctr, num_sms, stream);
}

} // namespace no_wmma
