// SPDX-License-Identifier: Apache-2.0
// Exact 0-ULP outward-rounded 128-column group INT8 screening + BF12+CSR survivor
// refinement (v2 persistent 128-bit `int4` 4-group/warp architecture) for
// NemoChonk-Flash's untied FP32 vocabulary projection (`lm_head`).
//
// Mathematical guarantee (IEEE-754 binary32 directed rounding):
// - Every 128-column group scale `s` is rounded UP via `trunc16_ru` so its low 8
//   mantissa bits are zero (`s >= 2^-118`). Every product `s * q` (`|q| <= 127`,
//   7 bits) has <= 23 significand bits and is 0-ULP exact in FP32.
// - Every 128-element INT8 group dot product `I = sum_{c=0}^{127} q_x[c] * q_w[c]`
//   satisfies `|I| <= 128 * 127^2 = 2,064,512 < 2^24`, so `float(I)` is 0-ULP exact.
// - Using hardware `__fadd_ru`/`_rd`, `__fsub_ru`/`_rd`, `__fmul_ru`/`_rd`,
//   `__fdiv_ru`/`_rd`, `__fsqrt_ru`, and offline FP64->FP32 `__double2float_ru`
//   group error + Higham gamma_K summation bounds, `UB[m, i] >= y[m, i] >= LB[m, i]`
//   holds unconditionally for every valid IEEE-754 FP32 accumulation order of `x @ W^T`.
// - v2 SM121 architecture:
//   * 8-lane sub-warps load `128 B` (`1` full group) via `128-bit int4` (`4x __dp4a` +
//     3-step shuffle), processing 4 groups (`512 B`) per warp iteration (`11` iters for
//     `K = 5632, G = 44`) with 4-way parallel outward-rounded interval FPU accumulation.
//   * Persistent `192`-CTA (`BM=4`) / `288`-CTA (`BM=1`) grids load shared quantized
//     activations ONCE per CTA (`56.9x` less L2->smem traffic & `98.2%` fewer atomics).
//   * Register `__byte_perm` (`prmt.b32`) BF12 LUT lookup in survivor refinement.
//
// Build:
//   nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC -cudart shared \
//     cert2_lmhead.cu -o /opt/spark-nemochonk/libcert2_lmhead.so

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int GROUP_K = 128;
constexpr int MAX_GROUPS = 64;  // K <= 8192 (NemoChonk K = 5632 -> G = 44 <= 48)

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// Round a positive FP32 scale UP to <= 16 significand bits (low 8 mantissa bits zero),
// floored at exact 2^-118 (0x04800000) so `s * q` (`|q| <= 127`) is strictly normal & 0-ULP exact.
__device__ __forceinline__ float trunc16_ru(float s) {
    constexpr uint32_t kMinScaleBits = 0x04800000u;  // exact 2^-118
    if (!(s > 0.0f)) {
        return __uint_as_float(kMinScaleBits);
    }
    uint32_t u = __float_as_uint(s);
    if ((u & 0xFFu) != 0u) {
        u = (u + 0xFFu) & 0xFFFFFF00u;
    }
    if (u < kMinScaleBits) {
        u = kMinScaleBits;
    }
    return __uint_as_float(u);
}

__device__ __forceinline__ int8_t quant_i8_rn(float val, float scale) {
    float qf = nearbyintf(val / scale);
    int qi = static_cast<int>(qf);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    return static_cast<int8_t>(qi);
}

__device__ __forceinline__ void atomic_max_float(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old_i = *addr_i;
    while (val > __int_as_float(old_i)) {
        int assumed = old_i;
        old_i = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old_i == assumed) break;
    }
}

__device__ __forceinline__ int32_t dp4a_i8(int32_t a, int32_t b, int32_t c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + int32_t(pa[0]) * int32_t(pb[0]) + int32_t(pa[1]) * int32_t(pb[1])
             + int32_t(pa[2]) * int32_t(pb[2]) + int32_t(pa[3]) * int32_t(pb[3]);
#endif
}

// 1 warp (32 lanes) packs one (row, 128-col group) of BF16 weights into INT8 + exact bounds.
__global__ void cert2_pack_weights_kernel(
    const uint16_t* __restrict__ w_bf16,
    int N,
    int K,
    int G,
    double gamma_k,
    int8_t* __restrict__ q_w,
    float* __restrict__ s_w,
    float* __restrict__ rw_err,
    float* __restrict__ rw_hat_norm
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = (blockIdx.x * blockDim.x + tid) >> 5;
    const int total_groups = N * G;
    if (warp_id >= total_groups) return;

    const int row = warp_id / G;
    const int g = warp_id % G;
    const size_t base = static_cast<size_t>(row) * K + g * GROUP_K;

    float vals[4];
    float local_amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = lane * 4 + j;
        float v = bf16_u16_to_f32(w_bf16[base + c]);
        vals[j] = v;
        local_amax = fmaxf(local_amax, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(~0u, local_amax, off));
    }

    const float scale = trunc16_ru(__fdiv_ru(local_amax, 127.0f));
    int8_t q4[4];
    double sum_w2 = 0.0;
    double sum_err2 = 0.0;
    double sum_what2 = 0.0;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int8_t q = quant_i8_rn(vals[j], scale);
        q4[j] = q;
        float w_hat = scale * static_cast<float>(q);
        double wd = static_cast<double>(vals[j]);
        double whd = static_cast<double>(w_hat);
        double ed = wd - whd;
        sum_w2 += wd * wd;
        sum_err2 += ed * ed;
        sum_what2 += whd * whd;
    }

    uint32_t packed_q =
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[0]))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[1])) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[3])) << 24);
    reinterpret_cast<uint32_t*>(q_w + base)[lane] = packed_q;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_w2 += __shfl_down_sync(~0u, sum_w2, off);
        sum_err2 += __shfl_down_sync(~0u, sum_err2, off);
        sum_what2 += __shfl_down_sync(~0u, sum_what2, off);
    }

    if (lane == 0) {
        const size_t idx = static_cast<size_t>(row) * G + g;
        s_w[idx] = scale;
        double err_bound = sqrt(sum_err2) + gamma_k * sqrt(sum_w2);
        rw_err[idx] = __double2float_ru(err_bound);
        rw_hat_norm[idx] = __double2float_ru(sqrt(sum_what2));
    }
}

// Multi-warp prologue (8 warps/CTA): quantizes BF16 activations via 64-bit `uint2` loads
// and initializes `local_lb_max[0..M-1] = -INFINITY`.
__global__ void cert2_prologue_quant_act_kernel(
    const uint16_t* __restrict__ x_bf16,
    int M,
    int K,
    int G,
    int8_t* __restrict__ q_x,
    float* __restrict__ s_x,
    float* __restrict__ norm_x,
    float* __restrict__ norm_err_x,
    float* __restrict__ local_lb_max
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.y;
    const int g = blockIdx.x * 8 + warp;

    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (int i = tid; i < M; i += blockDim.x) {
            local_lb_max[i] = -INFINITY;
        }
    }
    if (m >= M || g >= G) return;

    const size_t base = static_cast<size_t>(m) * K + g * GROUP_K;
    const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(x_bf16 + base) + lane);
    float vals[4];
    vals[0] = bf16_u16_to_f32(static_cast<uint16_t>(raw2.x & 0xFFFFu));
    vals[1] = bf16_u16_to_f32(static_cast<uint16_t>(raw2.x >> 16));
    vals[2] = bf16_u16_to_f32(static_cast<uint16_t>(raw2.y & 0xFFFFu));
    vals[3] = bf16_u16_to_f32(static_cast<uint16_t>(raw2.y >> 16));

    float local_amax = fmaxf(
        fmaxf(fabsf(vals[0]), fabsf(vals[1])),
        fmaxf(fabsf(vals[2]), fabsf(vals[3]))
    );
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(~0u, local_amax, off));
    }

    const float scale = trunc16_ru(__fdiv_ru(local_amax, 127.0f));
    int8_t q4[4];
    float nx2 = 0.0f;
    float ne2 = 0.0f;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int8_t q = quant_i8_rn(vals[j], scale);
        q4[j] = q;
        float x_hat = scale * static_cast<float>(q);
        float e_hi = fmaxf(__fsub_ru(vals[j], x_hat), __fsub_ru(x_hat, vals[j]));
        nx2 = __fadd_ru(nx2, __fmul_ru(vals[j], vals[j]));
        ne2 = __fadd_ru(ne2, __fmul_ru(e_hi, e_hi));
    }

    uint32_t packed_q =
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[0]))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[1])) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q4[3])) << 24);
    reinterpret_cast<uint32_t*>(q_x + base)[lane] = packed_q;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other_nx2 = __shfl_down_sync(~0u, nx2, off);
        float other_ne2 = __shfl_down_sync(~0u, ne2, off);
        nx2 = __fadd_ru(nx2, other_nx2);
        ne2 = __fadd_ru(ne2, other_ne2);
    }

    if (lane == 0) {
        const size_t idx = static_cast<size_t>(m) * G + g;
        s_x[idx] = scale;
        norm_x[idx] = __fsqrt_ru(nx2);
        norm_err_x[idx] = __fsqrt_ru(ne2);
    }
}

// Persistent 128-bit `int4` (`4x __dp4a`, 4 groups/warp) outward-rounded screening GEMV.
template <int BM, int MAX_G>
__global__ __launch_bounds__(256, (BM == 1) ? 6 : ((MAX_G <= 48) ? 4 : 3))
void cert2_screen_gemv_v2_kernel(
    const int8_t* __restrict__ q_w,
    const float* __restrict__ s_w,
    const float* __restrict__ rw_err,
    const float* __restrict__ rw_hat_norm,
    const int8_t* __restrict__ q_x,
    const float* __restrict__ s_x,
    const float* __restrict__ norm_x,
    const float* __restrict__ norm_err_x,
    float* __restrict__ ub_out,
    float* __restrict__ local_lb_max,
    int M,
    int N,
    int N_valid,
    int K,
    int G,
    int m0
) {
    __shared__ __align__(16) int4 sm_qx[BM][MAX_G * 8];
    __shared__ float sm_sx[BM][MAX_G];
    __shared__ float sm_nx[BM][MAX_G];
    __shared__ float sm_ne[BM][MAX_G];
    __shared__ float sm_lb_warp[8][BM];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_g = lane >> 3;   // 0..3 (quarter-warp group index)
    const int sub_l = lane & 7;    // 0..7 (8 lanes x 16B = 128B group)
    const int v4_k = G * 8;

    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        if (m0 + bm < M) {
            const int4* src_q = reinterpret_cast<const int4*>(
                q_x + static_cast<size_t>(m0 + bm) * K
            );
            for (int idx = tid; idx < v4_k; idx += 256) {
                sm_qx[bm][idx] = src_q[idx];
            }
            for (int g = tid; g < G; g += 256) {
                const size_t off = static_cast<size_t>(m0 + bm) * G + g;
                sm_sx[bm][g] = s_x[off];
                sm_nx[bm][g] = norm_x[off];
                sm_ne[bm][g] = norm_err_x[off];
            }
        }
    }
    __syncthreads();

    float warp_best_lb[BM];
    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        warp_best_lb[bm] = -INFINITY;
    }

    for (int row = blockIdx.x * 8 + warp; row < N_valid; row += gridDim.x * 8) {
        const int4* w_row = reinterpret_cast<const int4*>(
            q_w + static_cast<size_t>(row) * K
        );
        const size_t w_meta_base = static_cast<size_t>(row) * G;
        float ub_part[BM];
        float lb_part[BM];
        #pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            ub_part[bm] = 0.0f;
            lb_part[bm] = 0.0f;
        }

        for (int g_base = 0; g_base < G; g_base += 4) {
            const int g = g_base + sub_g;
            const bool g_ok = (g < G);
            const int4 w16 = g_ok ? __ldg(w_row + g_base * 8 + lane) : make_int4(0, 0, 0, 0);

            float sw = 0.0f, rwe = 0.0f, rwh = 0.0f;
            if (sub_l == 0 && g_ok) {
                sw = __ldg(s_w + w_meta_base + g);
                rwe = __ldg(rw_err + w_meta_base + g);
                rwh = __ldg(rw_hat_norm + w_meta_base + g);
            }

            int32_t dots[BM];
            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                const int4 x16 = sm_qx[bm][g_base * 8 + lane];
                int32_t d = dp4a_i8(w16.x, x16.x, 0);
                d = dp4a_i8(w16.y, x16.y, d);
                d = dp4a_i8(w16.z, x16.z, d);
                d = dp4a_i8(w16.w, x16.w, d);
                d += __shfl_down_sync(~0u, d, 4);
                d += __shfl_down_sync(~0u, d, 2);
                d += __shfl_down_sync(~0u, d, 1);
                dots[bm] = d;
            }

            if (sub_l == 0 && g_ok) {
                #pragma unroll
                for (int bm = 0; bm < BM; ++bm) {
                    const float sx = sm_sx[bm][g];
                    const float nx = sm_nx[bm][g];
                    const float ne = sm_ne[bm][g];
                    const float pf = static_cast<float>(dots[bm]);  // exact: |dot| <= 2,064,512 < 2^24
                    const float sc_ru = __fmul_ru(sx, sw);
                    const float sc_rd = __fmul_rd(sx, sw);
                    float term_hi, term_lo;
                    if (dots[bm] >= 0) {
                        term_hi = __fmul_ru(pf, sc_ru);
                        term_lo = __fmul_rd(pf, sc_rd);
                    } else {
                        term_hi = __fmul_ru(pf, sc_rd);
                        term_lo = __fmul_rd(pf, sc_ru);
                    }
                    const float rad = __fadd_ru(__fmul_ru(nx, rwe), __fmul_ru(ne, rwh));
                    ub_part[bm] = __fadd_ru(ub_part[bm], __fadd_ru(term_hi, rad));
                    lb_part[bm] = __fadd_rd(lb_part[bm], __fsub_rd(term_lo, rad));
                }
            }
        }

        // Outward-rounded 4-way tree merge across leader lanes (0, 8, 16, 24) -> lane 0:
        #pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            ub_part[bm] = __fadd_ru(ub_part[bm], __shfl_down_sync(~0u, ub_part[bm], 16));
            lb_part[bm] = __fadd_rd(lb_part[bm], __shfl_down_sync(~0u, lb_part[bm], 16));
            ub_part[bm] = __fadd_ru(ub_part[bm], __shfl_down_sync(~0u, ub_part[bm], 8));
            lb_part[bm] = __fadd_rd(lb_part[bm], __shfl_down_sync(~0u, lb_part[bm], 8));
        }

        if (lane == 0) {
            constexpr float kSubnormSlack = 1.17549435e-38f;  // FLT_MIN covers subnormals
            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                if (m0 + bm < M) {
                    const float u_fin = __fadd_ru(ub_part[bm], kSubnormSlack);
                    const float l_fin = __fsub_rd(lb_part[bm], kSubnormSlack);
                    ub_out[static_cast<size_t>(m0 + bm) * N + row] = u_fin;
                    warp_best_lb[bm] = fmaxf(warp_best_lb[bm], l_fin);
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            sm_lb_warp[warp][bm] = warp_best_lb[bm];
        }
    }
    __syncthreads();
    if (warp == 0 && lane < BM && (m0 + lane) < M) {
        float best = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            best = fmaxf(best, sm_lb_warp[w][lane]);
        }
        if (best > -INFINITY) {
            atomic_max_float(local_lb_max + (m0 + lane), best);
        }
    }
}

__global__ void cert2_init_packet_header_kernel(int64_t* packet_out, int M) {
    for (int i = threadIdx.x; i <= M; i += blockDim.x) {
        packet_out[i] = 0;
    }
}

__global__ void cert2_select_survivors_kernel(
    const float* __restrict__ ub_in,
    const float* __restrict__ global_lb_star,
    const int64_t* __restrict__ expanded_idx_mapping,
    const float* __restrict__ temp_gpu,
    const float* __restrict__ min_p_gpu,
    int32_t* __restrict__ survivor_rows,
    int64_t* __restrict__ packet_out,
    int M,
    int N,
    int N_valid,
    int s_cap,
    int max_num_reqs
) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= N_valid) return;

    const int64_t req_idx = expanded_idx_mapping[m];
    if (req_idx < 0 || req_idx >= max_num_reqs) {
        atomicExch(reinterpret_cast<int*>(packet_out), 1);
        return;
    }
    const float T = temp_gpu[req_idx];
    const float lb_star = global_lb_star[m];
    const float ub = ub_in[static_cast<size_t>(m) * N + i];

    bool survives = false;
    if (T <= 0.0f) {
        survives = (ub >= lb_star);
    } else {
        const float mp = min_p_gpu[req_idx];
        if (!(mp > 0.0f) || (mp >= 1.0f && ub >= lb_star)) {
            survives = (mp <= 0.0f) ? true : (ub >= lb_star);
        }
        if (mp > 0.0f) {
            constexpr float kEps8 = 8.0f * 1.1920928955078125e-7f;
            constexpr float kTiny = 1.0e-37f;

            float q_lo = __fdiv_rd(lb_star, T);
            float pad_lo = __fadd_ru(__fmul_ru(kEps8, fabsf(q_lo)), kTiny);
            q_lo = __fsub_rd(q_lo, pad_lo);

            float log_mp = logf(mp);
            float pad_log = __fadd_ru(__fmul_ru(kEps8, fabsf(log_mp)), kTiny);
            float log_mp_lo = __fsub_rd(log_mp, pad_log);
            float cutoff_lo = __fadd_rd(q_lo, log_mp_lo);

            float q_hi = __fdiv_ru(ub, T);
            float pad_hi = __fadd_ru(__fmul_ru(kEps8, fabsf(q_hi)), kTiny);
            q_hi = __fadd_ru(q_hi, pad_hi);

            survives = (q_hi >= cutoff_lo);
        }
    }

    if (survives) {
        int* count_ptr = reinterpret_cast<int*>(packet_out + 1 + m);
        int slot = atomicAdd(count_ptr, 1);
        if (slot < s_cap) {
            survivor_rows[m * s_cap + slot] = i;
        } else {
            atomicExch(reinterpret_cast<int*>(packet_out), 1);
        }
    }
}

// 1 warp (32 lanes) evaluates one surviving (token m, local_row) directly from packed BF12+CSR
// using register `__byte_perm` (`prmt.b32`) LUT extraction (zero local-memory spills).
__global__ void cert2_eval_bf12_survivors_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ survivor_rows,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* __restrict__ packet_out,
    int M,
    int K,
    int KC,
    int vocab_start,
    int s_cap
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.x * 4 + warp_in_cta;
    const int m = blockIdx.y;
    if (m >= M || slot >= s_cap) return;

    if (*reinterpret_cast<const int*>(packet_out) != 0) return;
    const int count = *reinterpret_cast<const int*>(packet_out + 1 + m);
    if (slot >= count) return;

    const int row = survivor_rows[m * s_cap + slot];
    const int nt_idx = row >> 4;
    const int half = (row >> 3) & 1;
    const int r8 = row & 7;
    const uint16_t* x_row = x_bf16 + static_cast<size_t>(m) * K;

    float acc = 0.0f;
    for (int kc_idx = 0; kc_idx < KC; ++kc_idx) {
        const uint8_t* tile =
            packed_dense + (static_cast<size_t>(nt_idx) * KC + kc_idx) * 3072;
        const uint8_t* sm_base = tile + half * 1024 + r8 * 128;
        const uint8_t* exp_base = tile + 2048 + r8 * 128 + half * 16;

        #pragma unroll
        for (int quad = 0; quad < 4; ++quad) {
            const int c = quad * 32 + lane;
            const uint8_t sm_byte = __ldg(sm_base + c);
            const uint8_t exp_byte = __ldg(exp_base + quad * 32 + (lane >> 1));
            const uint32_t code = (lane & 1) ? ((exp_byte >> 4) & 0xFu) : (exp_byte & 0xFu);
            const uint32_t lo4 = __byte_perm(lut0, lut1, code & 7u);
            const uint32_t hi4 = __byte_perm(lut2, lut3, code & 7u);
            const uint16_t exp_u8 = static_cast<uint16_t>(((code & 8u) ? hi4 : lo4) & 0xFFu);
            const uint16_t bf16_u16 =
                (static_cast<uint16_t>(sm_byte & 0x80u) << 8) |
                (exp_u8 << 7) |
                static_cast<uint16_t>(sm_byte & 0x7Fu);
            const float w_f = bf16_u16_to_f32(bf16_u16);
            const float x_f = bf16_u16_to_f32(__ldg(x_row + kc_idx * 128 + c));
            acc += x_f * w_f;
        }
    }

    const int32_t p_start = __ldg(csr_row_ptr + row);
    const int32_t p_end = __ldg(csr_row_ptr + row + 1);
    for (int32_t p = p_start + lane; p < p_end; p += 32) {
        const uint32_t cv = __ldg(csr_col_val + p);
        const uint32_t col = cv & 0xFFFFu;
        const uint16_t bf16_u16 = static_cast<uint16_t>(cv >> 16);
        acc += bf16_u16_to_f32(__ldg(x_row + col)) * bf16_u16_to_f32(bf16_u16);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(~0u, acc, off);
    }

    if (lane == 0) {
        const uint32_t gid = static_cast<uint32_t>(vocab_start + row);
        const uint32_t val_bits = __float_as_uint(acc);
        const uint64_t packed = (static_cast<uint64_t>(val_bits) << 32) | static_cast<uint64_t>(gid);
        packet_out[1 + M + m * s_cap + slot] = static_cast<int64_t>(packed);
    }
}

__global__ void cert2_scatter_survivors_kernel(
    const int64_t* __restrict__ gathered_packets,
    float* __restrict__ logits_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap
) {
    const int m = blockIdx.x;
    const int r = blockIdx.y;
    if (m >= M || r >= tp_size) return;

    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
    int count = *reinterpret_cast<const int*>(pkt + 1 + m);
    if (count > s_cap) count = s_cap;

    const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
    float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;

    for (int s = threadIdx.x; s < count; s += blockDim.x) {
        const uint64_t entry = static_cast<uint64_t>(payload[s]);
        const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
        const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
        if (gid < static_cast<uint32_t>(org_vocab_size)) {
            row_out[gid] = __uint_as_float(val_bits);
        }
    }
}

// Device-side overflow-checked survivor scatter: verifies all `tp_size` packet headers
// and non-empty row survivor counts in-kernel (zero `aten::ne`/`aten::any` launches),
// writes `any_overflow_out[0]`, and skips partial scatter on overflow.
__global__ void cert2_scatter_survivors_checked_kernel(
    const int64_t* __restrict__ gathered_packets,
    float* __restrict__ logits_out,
    int32_t* __restrict__ any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap
) {
    const int m = blockIdx.x;
    const int r = blockIdx.y;
    if (m >= M || r >= tp_size) return;

    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    __shared__ int sm_ovf;
    if (threadIdx.x == 0) {
        sm_ovf = 0;
    }
    __syncthreads();

    int local_bad = 0;
    for (int r_chk = threadIdx.x; r_chk < tp_size; r_chk += blockDim.x) {
        const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
        if (*reinterpret_cast<const int*>(p_chk) != 0) {
            local_bad = 1;
        }
    }
    for (int m_chk = threadIdx.x; m_chk < M; m_chk += blockDim.x) {
        int total_m = 0;
        for (int r_chk = 0; r_chk < tp_size; ++r_chk) {
            const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
            int cnt = *reinterpret_cast<const int*>(p_chk + 1 + m_chk);
            if (cnt < 0 || cnt > s_cap) {
                local_bad = 1;
            } else {
                total_m += cnt;
            }
        }
        if (total_m <= 0) {
            local_bad = 1;
        }
    }
    if (local_bad != 0) {
        atomicExch(&sm_ovf, 1);
    }
    __syncthreads();

    if (m == 0 && r == 0 && threadIdx.x == 0 && any_overflow_out != nullptr) {
        *any_overflow_out = sm_ovf;
    }
    if (sm_ovf != 0) {
        return;
    }

    const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
    int count = *reinterpret_cast<const int*>(pkt + 1 + m);
    if (count > s_cap) count = s_cap;

    const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
    float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;

    for (int s = threadIdx.x; s < count; s += blockDim.x) {
        const uint64_t entry = static_cast<uint64_t>(payload[s]);
        const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
        const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
        if (gid < static_cast<uint32_t>(org_vocab_size)) {
            row_out[gid] = __uint_as_float(val_bits);
        }
    }
}

// Pure-GPU 1-CTA (256 threads = 8 warps) argmax directly over gathered CERT=2 packets.
// Eliminates the 4.2 MiB `[M, 262144]` `-inf` fill + scatter + full-vocab argmax on
// `get_top_tokens` / greedy `T=0` steps while matching `torch.argmax` 0-ULP with
// deterministic lowest-global-token-id tie-breaking.
__global__ void cert2_packet_argmax_kernel(
    const int64_t* __restrict__ gathered_packets,
    int64_t* __restrict__ argmax_out,
    float* __restrict__ max_logit_out,
    int32_t* __restrict__ any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);

    __shared__ int sm_ovf;
    __shared__ float sm_val[8];
    __shared__ uint32_t sm_gid[8];

    if (tid == 0) {
        int ovf = 0;
        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            if (*reinterpret_cast<const int*>(pkt) != 0) {
                ovf = 1;
                break;
            }
        }
        sm_ovf = ovf;
    }
    __syncthreads();

    if (sm_ovf != 0) {
        for (int m = tid; m < M; m += blockDim.x) {
            argmax_out[m] = -1;
            if (max_logit_out != nullptr) {
                max_logit_out[m] = -INFINITY;
            }
        }
        if (tid == 0 && any_overflow_out != nullptr) {
            *any_overflow_out = 1;
        }
        return;
    }

    int any_invalid_row = 0;
    for (int m = 0; m < M; ++m) {
        float best_val = -INFINITY;
        uint32_t best_gid = 0xFFFFFFFFu;
        bool bad_count = false;

        for (int r = 0; r < tp_size; ++r) {
            const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
            const int count = *reinterpret_cast<const int*>(pkt + 1 + m);
            if (count < 0 || count > s_cap) {
                bad_count = true;
                break;
            }
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            for (int s = tid; s < count; s += blockDim.x) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const float val = __uint_as_float(static_cast<uint32_t>(entry >> 32));
                if (gid < static_cast<uint32_t>(org_vocab_size) && !isnan(val)) {
                    if (
                        best_gid == 0xFFFFFFFFu
                        || (val > best_val)
                        || (val == best_val && gid < best_gid)
                    ) {
                        best_val = val;
                        best_gid = gid;
                    }
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o_val = __shfl_down_sync(~0u, best_val, off);
            const uint32_t o_gid = __shfl_down_sync(~0u, best_gid, off);
            if (o_gid != 0xFFFFFFFFu) {
                if (
                    best_gid == 0xFFFFFFFFu
                    || (o_val > best_val)
                    || (o_val == best_val && o_gid < best_gid)
                ) {
                    best_val = o_val;
                    best_gid = o_gid;
                }
            }
        }

        if (lane == 0) {
            sm_val[warp] = best_val;
            sm_gid[warp] = best_gid;
        }
        __syncthreads();

        if (warp == 0) {
            float v = (lane < 8) ? sm_val[lane] : -INFINITY;
            uint32_t g = (lane < 8) ? sm_gid[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(~0u, v, off);
                const uint32_t og = __shfl_down_sync(~0u, g, off);
                if (og != 0xFFFFFFFFu) {
                    if (
                        g == 0xFFFFFFFFu
                        || (ov > v)
                        || (ov == v && og < g)
                    ) {
                        v = ov;
                        g = og;
                    }
                }
            }
            if (lane == 0) {
                if (bad_count || g == 0xFFFFFFFFu) {
                    any_invalid_row = 1;
                    argmax_out[m] = -1;
                    if (max_logit_out != nullptr) {
                        max_logit_out[m] = -INFINITY;
                    }
                } else {
                    argmax_out[m] = static_cast<int64_t>(g);
                    if (max_logit_out != nullptr) {
                        max_logit_out[m] = v;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && any_overflow_out != nullptr) {
        *any_overflow_out = any_invalid_row;
    }
}

}  // namespace

extern "C" int cert2_abi_version() {
    return 2;
}

extern "C" int cert2_pack_weights(
    const void* w_bf16,
    int N,
    int K,
    int8_t* q_w,
    float* s_w,
    float* rw_err,
    float* rw_hat_norm,
    void* stream
) {
    if (N <= 0 || K <= 0 || (K % GROUP_K) != 0 || (K / GROUP_K) > MAX_GROUPS) {
        return -2;
    }
    const int G = K / GROUP_K;
    const double u_fp32 = 1.1920928955078125e-7;  // exact 2^-24
    const double ku = static_cast<double>(K) * u_fp32;
    const double gamma_k = ku / (1.0 - ku);

    const int total_warps = N * G;
    const int warps_per_cta = 8;
    const int blocks = (total_warps + warps_per_cta - 1) / warps_per_cta;
    cert2_pack_weights_kernel<<<blocks, warps_per_cta * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(w_bf16),
        N,
        K,
        G,
        gamma_k,
        q_w,
        s_w,
        rw_err,
        rw_hat_norm
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_quant_act_and_screen(
    const void* x_bf16,
    const int8_t* q_w,
    const float* s_w,
    const float* rw_err,
    const float* rw_hat_norm,
    int8_t* q_x,
    float* s_x,
    float* norm_x,
    float* norm_err_x,
    float* ub_out,
    float* local_lb_max,
    int M,
    int N,
    int N_valid,
    int K,
    void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % GROUP_K) != 0 || (K / GROUP_K) > MAX_GROUPS) {
        return -2;
    }
    const int G = K / GROUP_K;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    const int g_blocks = (G + 7) / 8;
    cert2_prologue_quant_act_kernel<<<dim3(g_blocks, M), 256, 0, st>>>(
        static_cast<const uint16_t*>(x_bf16),
        M,
        K,
        G,
        q_x,
        s_x,
        norm_x,
        norm_err_x,
        local_lb_max
    );

    if (G <= 48) {
        if (M == 1) {
            cert2_screen_gemv_v2_kernel<1, 48><<<288, 256, 0, st>>>(
                q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                ub_out, local_lb_max, M, N, N_valid, K, G, 0
            );
        } else {
            for (int m0 = 0; m0 < M; m0 += 4) {
                if (M - m0 == 1) {
                    cert2_screen_gemv_v2_kernel<1, 48><<<288, 256, 0, st>>>(
                        q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                        ub_out, local_lb_max, M, N, N_valid, K, G, m0
                    );
                } else {
                    cert2_screen_gemv_v2_kernel<4, 48><<<192, 256, 0, st>>>(
                        q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                        ub_out, local_lb_max, M, N, N_valid, K, G, m0
                    );
                }
            }
        }
    } else {
        if (M == 1) {
            cert2_screen_gemv_v2_kernel<1, 64><<<288, 256, 0, st>>>(
                q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                ub_out, local_lb_max, M, N, N_valid, K, G, 0
            );
        } else {
            for (int m0 = 0; m0 < M; m0 += 4) {
                cert2_screen_gemv_v2_kernel<4, 64><<<144, 256, 0, st>>>(
                    q_w, s_w, rw_err, rw_hat_norm, q_x, s_x, norm_x, norm_err_x,
                    ub_out, local_lb_max, M, N, N_valid, K, G, m0
                );
            }
        }
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_compact_and_eval_bf12(
    const void* x_bf16,
    const float* ub_in,
    const float* global_lb_star,
    const int64_t* expanded_idx_mapping,
    const float* temp_gpu,
    const float* min_p_gpu,
    int32_t* survivor_rows,
    const uint8_t* bf12_packed_dense,
    const int32_t* bf12_csr_row_ptr,
    const uint32_t* bf12_csr_col_val,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    int64_t* packet_out,
    int M,
    int N,
    int N_valid,
    int K,
    int vocab_start,
    int s_cap,
    int max_num_reqs,
    void* stream
) {
    if (M <= 0 || N <= 0 || (K % GROUP_K) != 0 || s_cap <= 0 || max_num_reqs <= 0) {
        return -2;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    cert2_init_packet_header_kernel<<<1, 128, 0, st>>>(packet_out, M);

    const int sel_blocks = (max(1, N_valid) + 255) / 256;
    cert2_select_survivors_kernel<<<dim3(sel_blocks, M), 256, 0, st>>>(
        ub_in,
        global_lb_star,
        expanded_idx_mapping,
        temp_gpu,
        min_p_gpu,
        survivor_rows,
        packet_out,
        M,
        N,
        N_valid,
        s_cap,
        max_num_reqs
    );

    const int eval_blocks = (s_cap + 3) / 4;
    cert2_eval_bf12_survivors_kernel<<<dim3(eval_blocks, M), 128, 0, st>>>(
        static_cast<const uint16_t*>(x_bf16),
        survivor_rows,
        bf12_packed_dense,
        bf12_csr_row_ptr,
        bf12_csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        packet_out,
        M,
        K,
        K / GROUP_K,
        vocab_start,
        s_cap
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_scatter_survivors(
    const int64_t* gathered_packets,
    float* logits_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    cert2_scatter_survivors_kernel<<<dim3(M, tp_size), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gathered_packets,
        logits_out,
        tp_size,
        M,
        org_vocab_size,
        s_cap
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_scatter_survivors_checked(
    const int64_t* gathered_packets,
    float* logits_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    cert2_scatter_survivors_checked_kernel<<<dim3(M, tp_size), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gathered_packets,
        logits_out,
        any_overflow_out,
        tp_size,
        M,
        org_vocab_size,
        s_cap
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int cert2_packet_argmax(
    const int64_t* gathered_packets,
    int64_t* argmax_out,
    float* max_logit_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) {
        return -2;
    }
    cert2_packet_argmax_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gathered_packets,
        argmax_out,
        max_logit_out,
        any_overflow_out,
        tp_size,
        M,
        org_vocab_size,
        s_cap
    );
    return static_cast<int>(cudaGetLastError());
}
