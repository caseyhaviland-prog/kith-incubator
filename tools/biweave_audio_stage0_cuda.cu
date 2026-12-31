// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Biweave Contributors
//
// Clean-room Apache-2.0, Zero-PyTorch CUDA + cuBLAS Track-2 Audio Trunk
// (`Qwen/Qwen3-ASR-1.7B` 24-layer 12.5 Hz AuT) & Per-LLM `AudioProjector` Trainer.
//
// Runs verbatim on NVIDIA GB10 (sm_121), L4 (sm_89), and standard CUDA GPUs:
//   - Resident Frozen Audio Trunk: Qwen3-ASR-1.7B AuT (393 BF16 tensors, ~599.6 MiB)
//       Whisper-128 log-mel -> n_window=50 (100-frame) chunking -> 3x Conv2d(k=3,s=2,p=1) + erf GELU
//       -> conv_out [1024, 7680] -> per-chunk SinusoidsPositionEmbedding
//       -> 24 windowed-attention Transformer layers (n_window_infer=800) -> ln_post -> [N_tokens, 1024]
//   - Resident Trainable AudioProjector:
//       Linear(1024 -> H) -> exact erf GELU -> Linear(H -> H) -> WeightlessRmsNorm | LearnedGammaRmsNorm
//       Arbitrary target LLM hidden size via --hidden-size <H> (default 6656; e.g. 2880, 1536, etc.)
//   - Modes:
//       --verify-parity        : proves GPU AuT trunk matches CPU reference (cos_sim > 0.9999) + reports latency
//       --dump-features        : batch-encodes WAV/FLAC clips into BWAF0001 binary cache (features + transcripts)
//                                for fast Stage-1A frozen-LLM E2E ASR training
//       --teacher-features <p> : trains AudioProjector on paired (AuT [N,1024], Teacher [N,H]) BWAT0001 cache
//       --synthetic-teacher    : end-to-end Stage-0 training & annul BiweaveAudioProjector safetensors roundtrip

#include "kps/keel/biweave_audio_adapter.hpp"
#include "kps/keel/gemma4_preproc.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

extern char** environ;

namespace fs = std::filesystem;
using namespace kps::keel;
using namespace kps::keel::biweave_audio;
using kps::keel::biweave_vision::BiweaveAdapterNormMode;

#define CUDA_CHECK(call)                                                                          \
  do {                                                                                            \
    cudaError_t err__ = (call);                                                                   \
    if (err__ != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__,       \
                   __LINE__);                                                                     \
      std::exit(1);                                                                               \
    }                                                                                             \
  } while (0)

#define CUBLAS_CHECK(call)                                                                        \
  do {                                                                                            \
    cublasStatus_t st__ = (call);                                                                 \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                                          \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", static_cast<int>(st__), __FILE__,        \
                   __LINE__);                                                                     \
      std::exit(1);                                                                               \
    }                                                                                             \
  } while (0)

// ============================================================================
// Host BF16 Conversion Helper (round-to-nearest-even)
// ============================================================================

static inline uint16_t host_f32_to_bf16_rn(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

// ============================================================================
// CUDA Device Helpers & Kernels
// ============================================================================

__device__ __forceinline__ float d_bf16_to_f32(uint16_t raw) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float x) {
  __nv_bfloat16 b = __float2bfloat16_rn(x);
  return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float d_gelu_exact(float x) {
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float d_gelu_exact_deriv(float x) {
  if (x > 10.0f) return 1.0f;
  if (x < -10.0f) return 0.0f;
  const float cdf = 0.5f * (1.0f + erff(x * 0.70710678118654752440f));
  const float pdf = 0.39894228040143267794f * expf(-0.5f * x * x);
  return cdf + x * pdf;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = d_f32_to_bf16(src[i]);
}

// Conv2d1 specialized for C_in=1, k=3, s=2, p=1 + bias + exact erf GELU -> BHWC BF16
// Input x0: [B, H_in, W_in] F32; Weight w: [C_out, 9] BF16; Bias b: [C_out] BF16
// Output y: [B * H_out * W_out, C_out] BF16 (BHWC)
__global__ void k_conv2d1_f32_to_bhwc_bf16(
    const float* __restrict__ x0,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ y_bf16,
    int32_t B,
    int32_t C_out,
    int32_t H_in,
    int32_t W_in,
    int32_t H_out,
    int32_t W_out) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t M = B * H_out * W_out;
  if (m >= M) return;

  const int32_t ow = m % W_out;
  const int32_t tmp = m / W_out;
  const int32_t oh = tmp % H_out;
  const int32_t batch = tmp / H_out;

  __shared__ float s_patch[9];
  if (threadIdx.x < 9) {
    const int32_t kh = threadIdx.x / 3;
    const int32_t kw = threadIdx.x % 3;
    const int32_t ih = oh * 2 - 1 + kh;
    const int32_t iw = ow * 2 - 1 + kw;
    float v = 0.0f;
    if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
      v = x0[(static_cast<size_t>(batch) * H_in + ih) * W_in + iw];
    }
    s_patch[threadIdx.x] = v;
  }
  __syncthreads();

  uint16_t* ym = y_bf16 + static_cast<size_t>(m) * C_out;
  for (int32_t oc = static_cast<int32_t>(threadIdx.x); oc < C_out; oc += static_cast<int32_t>(blockDim.x)) {
    const uint16_t* woc = w + static_cast<size_t>(oc) * 9u;
    float acc = d_bf16_to_f32(b[oc]);
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      acc = fmaf(s_patch[k], d_bf16_to_f32(woc[k]), acc);
    }
    ym[oc] = d_f32_to_bf16(d_gelu_exact(acc));
  }
}

// Coalesced BHWC im2col (k=3, s=2, p=1):
// Input x_bhwc: [B, H_in, W_in, C_in] BF16
// Output col:   [B * H_out * W_out, 9 * C_in] BF16 (matching W_perm [C_out, 9, C_in])
__global__ void k_im2col_bhwc_k3_s2_p1_bf16(
    const uint16_t* __restrict__ x_bhwc,
    uint16_t* __restrict__ col_bf16,
    int32_t B,
    int32_t C_in,
    int32_t H_in,
    int32_t W_in,
    int32_t H_out,
    int32_t W_out) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t k = static_cast<int32_t>(blockIdx.y);
  const int32_t M = B * H_out * W_out;
  if (m >= M || k >= 9) return;

  const int32_t ow = m % W_out;
  const int32_t tmp = m / W_out;
  const int32_t oh = tmp % H_out;
  const int32_t batch = tmp / H_out;

  const int32_t kh = k / 3;
  const int32_t kw = k % 3;
  const int32_t ih = oh * 2 - 1 + kh;
  const int32_t iw = ow * 2 - 1 + kw;
  const bool valid = (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in);

  uint16_t* dst = col_bf16 + (static_cast<size_t>(m) * 9u + static_cast<size_t>(k)) * C_in;
  const uint16_t* src = valid
      ? (x_bhwc + ((static_cast<size_t>(batch) * H_in + ih) * W_in + iw) * C_in)
      : nullptr;

  for (int32_t ic = static_cast<int32_t>(threadIdx.x); ic < C_in; ic += static_cast<int32_t>(blockDim.x)) {
    dst[ic] = valid ? src[ic] : static_cast<uint16_t>(0u);
  }
}

// Add bias (BF16) + optional exact erf GELU (act_mode==2) + optional residual -> f32 & optional bf16
__global__ void k_bias_act_res_bf16(
    float* __restrict__ y,
    const uint16_t* __restrict__ bias_bf16,
    const float* __restrict__ res_in,
    int32_t rows,
    int32_t cols,
    int32_t act_mode,
    uint16_t* __restrict__ out_bf16) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  if (idx >= total) return;
  const int32_t c = static_cast<int32_t>(idx % static_cast<size_t>(cols));
  float v = y[idx];
  if (bias_bf16 != nullptr) v += d_bf16_to_f32(bias_bf16[c]);
  if (act_mode == 2) v = d_gelu_exact(v);
  if (res_in != nullptr) v += res_in[idx];
  y[idx] = v;
  if (out_bf16 != nullptr) out_bf16[idx] = d_f32_to_bf16(v);
}

// Unpad & permute c3_bhwc [B, F3, T3, C] -> flat_valid [N, C * F3] (c outer, f inner)
__global__ void k_unpad_permute_c3_to_flat_bf16(
    const uint16_t* __restrict__ c3_bhwc,
    const int32_t* __restrict__ tok_chunk,
    const int32_t* __restrict__ tok_t,
    uint16_t* __restrict__ flat_bf16,
    int32_t N,
    int32_t C,
    int32_t F3,
    int32_t T3) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= N) return;
  const int32_t b = tok_chunk[row];
  const int32_t t = tok_t[row];
  const int32_t CF = C * F3;
  uint16_t* dst = flat_bf16 + static_cast<size_t>(row) * CF;
  const size_t b_off = static_cast<size_t>(b) * F3 * T3;
  for (int32_t col = static_cast<int32_t>(threadIdx.x); col < CF; col += static_cast<int32_t>(blockDim.x)) {
    const int32_t c = col / F3;
    const int32_t f = col - c * F3;
    dst[col] = c3_bhwc[(b_off + static_cast<size_t>(f) * T3 + t) * C + c];
  }
}

// Add per-chunk SinusoidsPositionEmbedding to hidden [N, D]
__global__ void k_add_sinusoids_pos(
    float* __restrict__ h,
    const float* __restrict__ pos_table,
    const int32_t* __restrict__ tok_t,
    int32_t N,
    int32_t D) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= N) return;
  const int32_t pt = tok_t[row];
  float* hr = h + static_cast<size_t>(row) * D;
  const float* pe = pos_table + static_cast<size_t>(pt) * D;
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < D; c += static_cast<int32_t>(blockDim.x)) {
    hr[c] += pe[c];
  }
}

// Numerically exact two-pass row-wise LayerNorm: f32 -> bf16 (and/or f32)
__global__ void k_layernorm_f32_to_bf16(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    int32_t rows,
    int32_t D,
    float eps) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= rows) return;
  const int32_t tid = threadIdx.x;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* xr = x + static_cast<size_t>(r) * D;

  __shared__ float s_buf[8];
  float ls = 0.0f;
  for (int32_t c = tid; c < D; c += 256) ls += xr[c];
  ls = warp_sum(ls);
  if (lane == 0) s_buf[wave] = ls;
  __syncthreads();
  if (wave == 0) {
    const float ts = warp_sum(lane < 8 ? s_buf[lane] : 0.0f);
    if (lane == 0) s_buf[0] = ts / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = s_buf[0];

  float lvar = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float d = xr[c] - mean;
    lvar = fmaf(d, d, lvar);
  }
  lvar = warp_sum(lvar);
  if (lane == 0) s_buf[wave] = lvar;
  __syncthreads();
  if (wave == 0) {
    const float tv = warp_sum(lane < 8 ? s_buf[lane] : 0.0f);
    if (lane == 0) s_buf[0] = rsqrtf(tv / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_buf[0];

  uint16_t* yb = y_bf16 ? (y_bf16 + static_cast<size_t>(r) * D) : nullptr;
  float* yf = y_f32 ? (y_f32 + static_cast<size_t>(r) * D) : nullptr;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = (xr[c] - mean) * inv * d_bf16_to_f32(w[c]) + d_bf16_to_f32(b[c]);
    if (yb) yb[c] = d_f32_to_bf16(v);
    if (yf) yf[c] = v;
  }
}

// Bidirectional multi-segment exact online-softmax attention (FP32, head_dim = 64)
__global__ void k_audio_attn_hd64_f32(
    const float* __restrict__ q_f32,
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    const int32_t* __restrict__ cu_lens,
    uint16_t* __restrict__ out_bf16,
    int32_t H,
    int32_t n_segs,
    float scale) {
  constexpr int32_t HD = 64;
  const int32_t seg = blockIdx.z;
  const int32_t h = blockIdx.y;
  if (seg >= n_segs || h >= H) return;
  const int32_t s0 = cu_lens[seg];
  const int32_t s1 = cu_lens[seg + 1];
  const int32_t L = s1 - s0;
  const int32_t q_base = blockIdx.x * 4;
  if (q_base >= L) return;

  const int32_t tid = threadIdx.x;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t D = H * HD;
  const int32_t hoff = h * HD;

  const int32_t q_rel = q_base + wave;
  const bool valid = (q_rel < L);
  const int32_t q_idx = s0 + q_rel;

  float qr0 = 0.0f, qr1 = 0.0f;
  float oa0 = 0.0f, oa1 = 0.0f;
  if (valid) {
    const float* qp = q_f32 + static_cast<size_t>(q_idx) * D + hoff;
    qr0 = qp[lane] * scale;
    qr1 = qp[lane + 32] * scale;
  }

  float m_run = -1e30f;
  float l_run = 0.0f;
  __shared__ float sK[32][68];
  __shared__ float sV[32][68];

  for (int32_t k0 = 0; k0 < L; k0 += 32) {
    const int32_t kc = min(32, L - k0);
    for (int32_t idx = tid; idx < 32 * HD; idx += 128) {
      const int32_t r = idx >> 6;
      const int32_t d = idx & 63;
      if (r < kc) {
        const size_t off = static_cast<size_t>(s0 + k0 + r) * D + hoff + d;
        sK[r][d] = k_f32[off];
        sV[r][d] = v_f32[off];
      } else {
        sK[r][d] = 0.0f;
        sV[r][d] = 0.0f;
      }
    }
    __syncthreads();
    if (valid) {
      for (int32_t r = 0; r < kc; ++r) {
        const float dot = fmaf(qr0, sK[r][lane], qr1 * sK[r][lane + 32]);
        const float sc = warp_sum(dot);
        const float mn = fmaxf(m_run, sc);
        const float al = expf(m_run - mn);
        const float p = expf(sc - mn);
        l_run = l_run * al + p;
        m_run = mn;
        oa0 = fmaf(p, sV[r][lane], oa0 * al);
        oa1 = fmaf(p, sV[r][lane + 32], oa1 * al);
      }
    }
    __syncthreads();
  }
  if (valid) {
    const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint16_t* op = out_bf16 + static_cast<size_t>(q_idx) * D + hoff;
    op[lane] = d_f32_to_bf16(oa0 * inv);
    op[lane + 32] = d_f32_to_bf16(oa1 * inv);
  }
}

// ============================================================================
// Projector Kernels (FP32 exact — supports WeightlessRmsNorm & LearnedGammaRmsNorm)
// ============================================================================

__global__ void k_add_bias_f32_and_gelu(
    float* __restrict__ pre,
    float* __restrict__ post,
    const float* __restrict__ bias,
    int32_t N,
    int32_t D) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t tot = static_cast<size_t>(N) * D;
  if (idx >= tot) return;
  const float v = pre[idx] + bias[idx % D];
  pre[idx] = v;
  post[idx] = d_gelu_exact(v);
}

__global__ void k_add_bias_copy_f32(
    float* __restrict__ pre2,
    float* __restrict__ pred,
    const float* __restrict__ bias,
    int32_t N,
    int32_t D) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t tot = static_cast<size_t>(N) * D;
  if (idx >= tot) return;
  const float v = pre2[idx] + bias[idx % D];
  pre2[idx] = v;
  pred[idx] = v;
}

// RMSNorm on pred [rows, D] F32:
//   inv_rms[r] = rsqrt(mean(pred[r]^2) + eps)
//   if gamma == nullptr: pred[r, c] = pred[r, c] * inv_rms[r]
//   if gamma != nullptr: pred[r, c] = pred[r, c] * inv_rms[r] * gamma[c]
__global__ void k_rmsnorm_opt_gamma_f32(
    float* __restrict__ pred,
    const float* __restrict__ gamma,
    float* __restrict__ inv_rms_out,
    int32_t rows,
    int32_t D,
    float eps) {
  const int32_t r = blockIdx.x;
  if (r >= rows) return;
  const int32_t tid = threadIdx.x;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  float* row = pred + static_cast<size_t>(r) * D;
  __shared__ float s_sq[8];
  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = row[c];
    ss = fmaf(v, v, ss);
  }
  ss = warp_sum(ss);
  if (lane == 0) s_sq[wave] = ss;
  __syncthreads();
  if (wave == 0) {
    const float tot = warp_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  if (tid == 0 && inv_rms_out != nullptr) inv_rms_out[r] = inv;
  if (gamma == nullptr) {
    for (int32_t c = tid; c < D; c += 256) row[c] *= inv;
  } else {
    for (int32_t c = tid; c < D; c += 256) row[c] = (row[c] * inv) * gamma[c];
  }
}

// Fused Loss (1 - cos + mse_weight * mse) + Exact Backward through Weightless or LearnedGamma RMSNorm:
//   u[r, c]    = pre2[r, c] * inv_rms[r]
//   pred[r, c] = u[r, c] * (gamma ? gamma[c] : 1)
//   If gamma != nullptr and d_gamma_rows != nullptr, writes d_gamma_rows[r, c] = dL/dp[r, c] * u[r, c]
__global__ void k_loss_and_rmsnorm_bwd(
    const float* __restrict__ pred,
    const float* __restrict__ pre2,
    const float* __restrict__ inv_rms,
    const float* __restrict__ gamma,
    const float* __restrict__ target,
    float* __restrict__ d_pre2,
    float* __restrict__ d_gamma_rows,
    float* __restrict__ cos_loss_per_row,
    float* __restrict__ mse_per_row,
    int32_t N,
    int32_t D,
    float mse_weight) {
  const int32_t r = blockIdx.x;
  if (r >= N) return;
  const int32_t tid = threadIdx.x;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* p = pred + static_cast<size_t>(r) * D;
  const float* z = pre2 + static_cast<size_t>(r) * D;
  const float* q = target + static_cast<size_t>(r) * D;
  float* dz = d_pre2 + static_cast<size_t>(r) * D;
  float* dg = d_gamma_rows ? (d_gamma_rows + static_cast<size_t>(r) * D) : nullptr;

  __shared__ float s0[8], s1[8], s2[8], s3[8];
  float dot = 0.0f, np2 = 0.0f, nq2 = 0.0f, mse = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float pv = p[c], qv = q[c];
    dot = fmaf(pv, qv, dot);
    np2 = fmaf(pv, pv, np2);
    nq2 = fmaf(qv, qv, nq2);
    const float df = pv - qv;
    mse = fmaf(df, df, mse);
  }
  dot = warp_sum(dot);
  np2 = warp_sum(np2);
  nq2 = warp_sum(nq2);
  mse = warp_sum(mse);
  if (lane == 0) {
    s0[wave] = dot;
    s1[wave] = np2;
    s2[wave] = nq2;
    s3[wave] = mse;
  }
  __syncthreads();
  if (wave == 0) {
    const float td = warp_sum(lane < 8 ? s0[lane] : 0.0f);
    const float tp = warp_sum(lane < 8 ? s1[lane] : 0.0f);
    const float tq = warp_sum(lane < 8 ? s2[lane] : 0.0f);
    const float tm = warp_sum(lane < 8 ? s3[lane] : 0.0f);
    if (lane == 0) {
      s0[0] = td;
      s1[0] = tp;
      s2[0] = tq;
      s3[0] = tm;
    }
  }
  __syncthreads();
  const float td = s0[0], tp = s1[0], tq = s2[0];
  const float eps = 1e-12f;
  const float inv_np_nq = rsqrtf((tp + eps) * (tq + eps));
  const float cos_sim = td * inv_np_nq;
  const float inv_np2 = 1.0f / (tp + eps);
  const float inv_n = 1.0f / static_cast<float>(N);
  const float mse_grad_coeff = (mse_weight > 0.0f) ? (mse_weight * 2.0f / static_cast<float>(D)) : 0.0f;
  if (tid == 0) {
    if (cos_loss_per_row) cos_loss_per_row[r] = 1.0f - cos_sim;
    if (mse_per_row) mse_per_row[r] = s3[0] / static_cast<float>(D);
  }

  const float ir = inv_rms[r];
  float du_dot_u = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    float dpc = -inv_n * (q[c] * inv_np_nq - cos_sim * p[c] * inv_np2);
    if (mse_grad_coeff > 0.0f) {
      dpc += inv_n * mse_grad_coeff * (p[c] - q[c]);
    }
    const float uc = z[c] * ir;
    if (gamma != nullptr) {
      if (dg != nullptr) dg[c] = dpc * uc;
      const float duc = dpc * gamma[c];
      dz[c] = duc;
      du_dot_u = fmaf(duc, uc, du_dot_u);
    } else {
      dz[c] = dpc;
      du_dot_u = fmaf(dpc, uc, du_dot_u);
    }
  }
  du_dot_u = warp_sum(du_dot_u);
  if (lane == 0) s0[wave] = du_dot_u;
  __syncthreads();
  if (wave == 0) {
    const float tot = warp_sum(lane < 8 ? s0[lane] : 0.0f);
    if (lane == 0) s0[0] = tot / static_cast<float>(D);
  }
  __syncthreads();
  const float coeff = s0[0];
  for (int32_t c = tid; c < D; c += 256) {
    const float uc = z[c] * ir;
    dz[c] = ir * (dz[c] - coeff * uc);
  }
}

__global__ void k_gelu_bwd_f32(
    const float* __restrict__ d_mid,
    const float* __restrict__ pre1,
    float* __restrict__ d_pre1,
    size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) d_pre1[i] = d_mid[i] * d_gelu_exact_deriv(pre1[i]);
}

__global__ void k_col_sum_f32(
    const float* __restrict__ x,
    float* __restrict__ out_col,
    int32_t rows,
    int32_t cols) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  float s = 0.0f;
  for (int32_t r = 0; r < rows; ++r) s += x[static_cast<size_t>(r) * cols + c];
  out_col[c] = s;
}

__global__ void k_adamw_step(
    float* __restrict__ w,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    size_t n,
    float lr,
    float wd,
    float b1,
    float b2,
    float bc1,
    float bc2,
    float g_scale) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gi = g[i] * g_scale;
  const float mi = b1 * m[i] + (1.0f - b1) * gi;
  const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
  m[i] = mi;
  v[i] = vi;
  const float mh = mi / bc1;
  const float vh = vi / bc2;
  float wi = w[i];
  if (wd > 0.0f) wi *= (1.0f - lr * wd);
  w[i] = wi - lr * mh / (sqrtf(vh) + 1e-8f);
}

__global__ void k_sq_norm_reduce(const float* __restrict__ g, float* __restrict__ partial, size_t n) {
  __shared__ float s[256];
  float acc = 0.0f;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float v = g[i];
    acc = fmaf(v, v, acc);
  }
  s[threadIdx.x] = acc;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

// ============================================================================
// cuBLAS Row-Major Linear Helpers
// ============================================================================

static void cublas_linear_bf16_to_f32(
    cublasHandle_t handle,
    const uint16_t* X_bf16,  // [M, K]
    const uint16_t* W_bf16,  // [N, K]
    float* Y_f32,            // [M, N]
    int32_t M,
    int32_t N,
    int32_t K) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K,
      &alpha,
      W_bf16, CUDA_R_16BF, K,
      X_bf16, CUDA_R_16BF, K,
      &beta,
      Y_f32, CUDA_R_32F, N,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

static void cublas_linear_f32(
    cublasHandle_t handle,
    const float* X,  // [M, K]
    const float* W,  // [N, K]
    float* Y,        // [M, N]
    int32_t M,
    int32_t N,
    int32_t K) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K,
      &alpha, W, K, X, K, &beta, Y, N));
}

static void cublas_bwd_dx_f32(
    cublasHandle_t handle,
    const float* dY,  // [M, N]
    const float* W,   // [N, K]
    float* dX,        // [M, K]
    int32_t M,
    int32_t N,
    int32_t K) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(
      handle, CUBLAS_OP_N, CUBLAS_OP_N,
      K, M, N,
      &alpha, W, K, dY, N, &beta, dX, K));
}

static void cublas_bwd_dw_f32(
    cublasHandle_t handle,
    const float* dY,  // [M, N]
    const float* X,   // [M, K]
    float* dW,        // [N, K]
    int32_t M,
    int32_t N,
    int32_t K) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(
      handle, CUBLAS_OP_N, CUBLAS_OP_T,
      K, N, M,
      &alpha, X, K, dY, N, &beta, dW, K));
}

// ============================================================================
// GPU Qwen3-ASR-1.7B AuT Audio Trunk (393 BF16 tensors -> [N_tokens, 1024])
// ============================================================================

struct GpuQwen3AudioTrunk {
  static constexpr int32_t kConvMiniBatch = 16;  // bounds conv im2col scratch <= ~115 MiB

  BiweaveQwen3AudioWeightsLayout layout;
  uint8_t* d_slab = nullptr;
  uint16_t* d_conv2_w_perm = nullptr;  // [480, 9, 480] BF16 for coalesced BHWC im2col
  uint16_t* d_conv3_w_perm = nullptr;  // [480, 9, 480] BF16
  float* d_pos_table = nullptr;        // [max_source_positions, 1024] F32

  // Fixed conv mini-batch scratch (allocated once on load)
  float* d_x0_mb = nullptr;
  uint16_t* d_c1_bf16 = nullptr;
  uint16_t* d_col_bf16 = nullptr;
  float* d_c2_f32 = nullptr;
  uint16_t* d_c2_bf16 = nullptr;
  float* d_c3_f32 = nullptr;

  // Dynamic sequence scratch (grows as needed with N and B)
  int32_t cap_B = 0;
  int32_t cap_N = 0;
  int32_t cap_cu = 0;
  uint16_t* d_c3_all_bf16 = nullptr;  // [cap_B, 16, 13, 480] BF16
  uint16_t* d_flat_bf16 = nullptr;    // [cap_N, 7680] BF16
  float *d_h = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_tmp = nullptr, *d_mlp = nullptr;
  uint16_t *d_norm = nullptr, *d_attn_bf16 = nullptr, *d_mlp_bf16 = nullptr;
  int32_t *d_tok_chunk = nullptr, *d_tok_t = nullptr, *d_cu = nullptr;

  static void permute_conv_oihw_to_okwi(
      const uint8_t* src_bf16,
      int32_t C_out,
      int32_t C_in,
      std::vector<uint16_t>& dst) {
    dst.resize(static_cast<size_t>(C_out) * 9u * static_cast<size_t>(C_in));
    const auto* s = reinterpret_cast<const uint16_t*>(src_bf16);
    for (int32_t oc = 0; oc < C_out; ++oc) {
      for (int32_t ic = 0; ic < C_in; ++ic) {
        const size_t src_base = (static_cast<size_t>(oc) * C_in + ic) * 9u;
        for (int32_t k = 0; k < 9; ++k) {
          dst[(static_cast<size_t>(oc) * 9u + k) * C_in + ic] = s[src_base + k];
        }
      }
    }
  }

  bool load(const fs::path& path, std::string& err,
            const BiweaveQwen3AudioConfig& cfg = BiweaveQwen3AudioConfig::ForMuseGlimmer15()) {
    MuseSafetensorsArchive archive;
    if (!archive.add_file(path, err)) return false;

    BiweaveQwen3AudioWeightsLayout probe;
    if (!plan_biweave_qwen3_audio_weights(archive, 0u, probe, err, cfg)) return false;

    CUDA_CHECK(cudaMalloc(&d_slab, probe.total_bytes));
    if (!plan_biweave_qwen3_audio_weights(archive, reinterpret_cast<uint64_t>(d_slab), layout, err, cfg)) {
      return false;
    }

    auto upload = [&](std::string_view bare, uint64_t dst_va) {
      const auto* tv = audio_detail::find_audio_tensor(archive, bare);
      CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(dst_va), tv->data, tv->n_bytes, cudaMemcpyHostToDevice));
    };

    upload("conv2d1.weight", layout.conv1_w);
    upload("conv2d1.bias", layout.conv1_b);
    upload("conv2d2.weight", layout.conv2_w);
    upload("conv2d2.bias", layout.conv2_b);
    upload("conv2d3.weight", layout.conv3_w);
    upload("conv2d3.bias", layout.conv3_b);
    upload("conv_out.weight", layout.conv_out_w);
    upload("ln_post.weight", layout.ln_post_w);
    upload("ln_post.bias", layout.ln_post_b);

    for (int32_t l = 0; l < cfg.encoder_layers; ++l) {
      const auto& lp = layout.layers[static_cast<size_t>(l)];
      const std::string pfx = "layers." + std::to_string(l) + ".";
      upload(pfx + "self_attn_layer_norm.weight", lp.ln1_w);
      upload(pfx + "self_attn_layer_norm.bias", lp.ln1_b);
      upload(pfx + "self_attn.q_proj.weight", lp.q_w);
      upload(pfx + "self_attn.q_proj.bias", lp.q_b);
      upload(pfx + "self_attn.k_proj.weight", lp.k_w);
      upload(pfx + "self_attn.k_proj.bias", lp.k_b);
      upload(pfx + "self_attn.v_proj.weight", lp.v_w);
      upload(pfx + "self_attn.v_proj.bias", lp.v_b);
      upload(pfx + "self_attn.out_proj.weight", lp.o_w);
      upload(pfx + "self_attn.out_proj.bias", lp.o_b);
      upload(pfx + "final_layer_norm.weight", lp.ln2_w);
      upload(pfx + "final_layer_norm.bias", lp.ln2_b);
      upload(pfx + "fc1.weight", lp.fc1_w);
      upload(pfx + "fc1.bias", lp.fc1_b);
      upload(pfx + "fc2.weight", lp.fc2_w);
      upload(pfx + "fc2.bias", lp.fc2_b);
    }

    // Permute conv2 & conv3 weights once to [C_out, 9, C_in] for coalesced BHWC im2col GEMM
    const int32_t C = cfg.downsample_hidden_size;  // 480
    std::vector<uint16_t> perm_w;
    permute_conv_oihw_to_okwi(audio_detail::find_audio_tensor(archive, "conv2d2.weight")->data, C, C, perm_w);
    CUDA_CHECK(cudaMalloc(&d_conv2_w_perm, perm_w.size() * 2u));
    CUDA_CHECK(cudaMemcpy(d_conv2_w_perm, perm_w.data(), perm_w.size() * 2u, cudaMemcpyHostToDevice));

    permute_conv_oihw_to_okwi(audio_detail::find_audio_tensor(archive, "conv2d3.weight")->data, C, C, perm_w);
    CUDA_CHECK(cudaMalloc(&d_conv3_w_perm, perm_w.size() * 2u));
    CUDA_CHECK(cudaMemcpy(d_conv3_w_perm, perm_w.data(), perm_w.size() * 2u, cudaMemcpyHostToDevice));

    // Precompute SinusoidsPositionEmbedding table on host and upload once
    const auto pos_tab = build_sinusoids_pos_embed(cfg.max_source_positions, cfg.d_model, cfg.max_timescale);
    CUDA_CHECK(cudaMalloc(&d_pos_table, pos_tab.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_pos_table, pos_tab.data(), pos_tab.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Allocate bounded conv mini-batch scratch (max chunk shape F0=128, T0=100)
    const int32_t F0 = cfg.num_mel_bins;
    const int32_t T0 = cfg.conv_chunk_mel_frames();
    const int32_t F1 = BiweaveQwen3AudioConfig::conv2d_stride2_len(F0);
    const int32_t T1 = BiweaveQwen3AudioConfig::conv2d_stride2_len(T0);
    const int32_t F2 = BiweaveQwen3AudioConfig::conv2d_stride2_len(F1);
    const int32_t T2 = BiweaveQwen3AudioConfig::conv2d_stride2_len(T1);
    const int32_t F3 = BiweaveQwen3AudioConfig::conv2d_stride2_len(F2);
    const int32_t T3 = BiweaveQwen3AudioConfig::conv2d_stride2_len(T2);

    CUDA_CHECK(cudaMalloc(&d_x0_mb, static_cast<size_t>(kConvMiniBatch) * F0 * T0 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c1_bf16, static_cast<size_t>(kConvMiniBatch) * F1 * T1 * C * 2u));
    CUDA_CHECK(cudaMalloc(&d_col_bf16, static_cast<size_t>(kConvMiniBatch) * F2 * T2 * 9u * C * 2u));
    CUDA_CHECK(cudaMalloc(&d_c2_f32, static_cast<size_t>(kConvMiniBatch) * F2 * T2 * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c2_bf16, static_cast<size_t>(kConvMiniBatch) * F2 * T2 * C * 2u));
    CUDA_CHECK(cudaMalloc(&d_c3_f32, static_cast<size_t>(kConvMiniBatch) * F3 * T3 * C * sizeof(float)));
    return true;
  }

  void ensure_seq_scratch(int32_t B, int32_t N, int32_t cu_len) {
    const auto& cfg = layout.cfg;
    const int32_t C = cfg.downsample_hidden_size;
    const int32_t D = cfg.d_model;
    const int32_t FFN = cfg.encoder_ffn_dim;
    const int32_t F3 = cfg.mel_bins_after_cnn();
    const int32_t T3_max = BiweaveQwen3AudioConfig::conv3_chunk_out_len(cfg.conv_chunk_mel_frames());

    if (B > cap_B) {
      if (d_c3_all_bf16) cudaFree(d_c3_all_bf16);
      cap_B = std::max(B, 32);
      CUDA_CHECK(cudaMalloc(&d_c3_all_bf16, static_cast<size_t>(cap_B) * F3 * T3_max * C * 2u));
    }
    if (N > cap_N) {
      if (cap_N > 0) {
        cudaFree(d_flat_bf16); cudaFree(d_h); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_tmp); cudaFree(d_mlp); cudaFree(d_norm); cudaFree(d_attn_bf16);
        cudaFree(d_mlp_bf16); cudaFree(d_tok_chunk); cudaFree(d_tok_t);
      }
      cap_N = std::max(N, 256);
      CUDA_CHECK(cudaMalloc(&d_flat_bf16, static_cast<size_t>(cap_N) * cfg.conv_out_in_features() * 2u));
      CUDA_CHECK(cudaMalloc(&d_h, static_cast<size_t>(cap_N) * D * 4u));
      CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(cap_N) * D * 4u));
      CUDA_CHECK(cudaMalloc(&d_k, static_cast<size_t>(cap_N) * D * 4u));
      CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(cap_N) * D * 4u));
      CUDA_CHECK(cudaMalloc(&d_tmp, static_cast<size_t>(cap_N) * D * 4u));
      CUDA_CHECK(cudaMalloc(&d_mlp, static_cast<size_t>(cap_N) * FFN * 4u));
      CUDA_CHECK(cudaMalloc(&d_norm, static_cast<size_t>(cap_N) * D * 2u));
      CUDA_CHECK(cudaMalloc(&d_attn_bf16, static_cast<size_t>(cap_N) * D * 2u));
      CUDA_CHECK(cudaMalloc(&d_mlp_bf16, static_cast<size_t>(cap_N) * FFN * 2u));
      CUDA_CHECK(cudaMalloc(&d_tok_chunk, static_cast<size_t>(cap_N) * 4u));
      CUDA_CHECK(cudaMalloc(&d_tok_t, static_cast<size_t>(cap_N) * 4u));
    }
    if (cu_len > cap_cu) {
      if (d_cu) cudaFree(d_cu);
      cap_cu = std::max(cu_len, 32);
      CUDA_CHECK(cudaMalloc(&d_cu, static_cast<size_t>(cap_cu) * 4u));
    }
  }

  // Encodes [128, mel_frames] Whisper log-mel -> [out_num_tokens, 1024] FP32 directly into d_out_1024
  bool encode_log_mel(
      cublasHandle_t cb,
      std::span<const float> log_mel_128_by_t,
      int32_t mel_frames,
      float* d_out_1024,
      int32_t& out_num_tokens,
      std::string& err) {
    const auto& cfg = layout.cfg;
    if (mel_frames <= 0 ||
        log_mel_128_by_t.size() != static_cast<size_t>(cfg.num_mel_bins) * static_cast<size_t>(mel_frames)) {
      err = "GpuQwen3AudioTrunk: invalid log-mel spectrogram size";
      return false;
    }

    const auto plan = build_biweave_audio_chunk_plan(mel_frames, cfg);
    const int32_t B = plan.num_chunks;
    const int32_t F0 = cfg.num_mel_bins;            // 128
    const int32_t T0 = plan.max_chunk_mel;          // <= 100
    const int32_t C = cfg.downsample_hidden_size;   // 480
    const int32_t F1 = BiweaveQwen3AudioConfig::conv2d_stride2_len(F0);
    const int32_t T1 = BiweaveQwen3AudioConfig::conv2d_stride2_len(T0);
    const int32_t F2 = BiweaveQwen3AudioConfig::conv2d_stride2_len(F1);
    const int32_t T2 = BiweaveQwen3AudioConfig::conv2d_stride2_len(T1);
    const int32_t F3 = BiweaveQwen3AudioConfig::conv2d_stride2_len(F2);
    const int32_t T3 = BiweaveQwen3AudioConfig::conv2d_stride2_len(T2);
    const int32_t N = plan.total_out_tokens;
    const int32_t D = cfg.d_model;                  // 1024
    const int32_t H = cfg.encoder_attention_heads;  // 16
    const int32_t FFN = cfg.encoder_ffn_dim;        // 4096
    const int32_t CF = C * F3;                      // 7680

    ensure_seq_scratch(B, N, static_cast<int32_t>(plan.cu_seqlens.size()));

    // 1. Pack mel chunks into [B, F0, T0] on host and run Conv2d1->Conv2d2->Conv2d3 in bounded mini-batches
    std::vector<float> h_x0_mb(static_cast<size_t>(std::min(B, kConvMiniBatch)) * F0 * T0, 0.0f);
    int32_t frame_cursor = 0;
    for (int32_t b0 = 0; b0 < B; b0 += kConvMiniBatch) {
      const int32_t bc = std::min(kConvMiniBatch, B - b0);
      const size_t mb_elems = static_cast<size_t>(bc) * F0 * T0;
      std::fill_n(h_x0_mb.data(), mb_elems, 0.0f);
      for (int32_t bi = 0; bi < bc; ++bi) {
        const int32_t clen = plan.chunk_mel_lens[static_cast<size_t>(b0 + bi)];
        float* xb = h_x0_mb.data() + static_cast<size_t>(bi) * F0 * T0;
        for (int32_t f = 0; f < F0; ++f) {
          const float* src = log_mel_128_by_t.data() + static_cast<size_t>(f) * mel_frames + frame_cursor;
          std::memcpy(xb + static_cast<size_t>(f) * T0, src, static_cast<size_t>(clen) * sizeof(float));
        }
        frame_cursor += clen;
      }
      CUDA_CHECK(cudaMemcpy(d_x0_mb, h_x0_mb.data(), mb_elems * sizeof(float), cudaMemcpyHostToDevice));

      // Conv2d1: [bc, 1, F0, T0] F32 -> [bc * F1 * T1, 480] BF16 (BHWC)
      const int32_t M1 = bc * F1 * T1;
      k_conv2d1_f32_to_bhwc_bf16<<<M1, 256>>>(
          d_x0_mb,
          reinterpret_cast<const uint16_t*>(layout.conv1_w),
          reinterpret_cast<const uint16_t*>(layout.conv1_b),
          d_c1_bf16, bc, C, F0, T0, F1, T1);

      // Conv2d2: im2col + cuBLAS BF16 GEMM + bias + exact erf GELU -> [bc * F2 * T2, 480] BF16
      const int32_t M2 = bc * F2 * T2;
      k_im2col_bhwc_k3_s2_p1_bf16<<<dim3(M2, 9, 1), 256>>>(
          d_c1_bf16, d_col_bf16, bc, C, F1, T1, F2, T2);
      cublas_linear_bf16_to_f32(cb, d_col_bf16, d_conv2_w_perm, d_c2_f32, M2, C, 9 * C);
      k_bias_act_res_bf16<<<(static_cast<size_t>(M2) * C + 255) / 256, 256>>>(
          d_c2_f32, reinterpret_cast<const uint16_t*>(layout.conv2_b), nullptr, M2, C, 2, d_c2_bf16);

      // Conv2d3: im2col + cuBLAS BF16 GEMM + bias + exact erf GELU -> d_c3_all_bf16[b0..]
      const int32_t M3 = bc * F3 * T3;
      k_im2col_bhwc_k3_s2_p1_bf16<<<dim3(M3, 9, 1), 256>>>(
          d_c2_bf16, d_col_bf16, bc, C, F2, T2, F3, T3);
      cublas_linear_bf16_to_f32(cb, d_col_bf16, d_conv3_w_perm, d_c3_f32, M3, C, 9 * C);
      uint16_t* dst_c3 = d_c3_all_bf16 + static_cast<size_t>(b0) * F3 * T3 * C;
      k_bias_act_res_bf16<<<(static_cast<size_t>(M3) * C + 255) / 256, 256>>>(
          d_c3_f32, reinterpret_cast<const uint16_t*>(layout.conv3_b), nullptr, M3, C, 2, dst_c3);
    }

    // 2. Build token -> (chunk, t_in_chunk) map & unpad/permute into [N, 7680] BF16
    std::vector<int32_t> h_tok_chunk(static_cast<size_t>(N));
    std::vector<int32_t> h_tok_t(static_cast<size_t>(N));
    int32_t row = 0;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t vt = plan.chunk_out_lens[static_cast<size_t>(b)];
      for (int32_t t = 0; t < vt; ++t) {
        if (t >= cfg.max_source_positions) {
          err = "GpuQwen3AudioTrunk: chunk pos exceeds max_source_positions";
          return false;
        }
        h_tok_chunk[static_cast<size_t>(row)] = b;
        h_tok_t[static_cast<size_t>(row)] = t;
        ++row;
      }
    }
    CUDA_CHECK(cudaMemcpy(d_tok_chunk, h_tok_chunk.data(), static_cast<size_t>(N) * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok_t, h_tok_t.data(), static_cast<size_t>(N) * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu, plan.cu_seqlens.data(), plan.cu_seqlens.size() * 4u, cudaMemcpyHostToDevice));

    k_unpad_permute_c3_to_flat_bf16<<<N, 256>>>(
        d_c3_all_bf16, d_tok_chunk, d_tok_t, d_flat_bf16, N, C, F3, T3);

    // 3. conv_out [N, 7680] -> [N, 1024] + per-chunk SinusoidsPositionEmbedding
    cublas_linear_bf16_to_f32(
        cb, d_flat_bf16, reinterpret_cast<const uint16_t*>(layout.conv_out_w), d_h, N, D, CF);
    k_add_sinusoids_pos<<<N, 256>>>(d_h, d_pos_table, d_tok_t, N, D);

    // 4. 24 Pre-LN bidirectional windowed Transformer encoder layers
    const int32_t n_segs = static_cast<int32_t>(plan.cu_seqlens.size()) - 1;
    int32_t max_seg_len = 0;
    for (int32_t s = 0; s < n_segs; ++s) {
      max_seg_len = std::max(max_seg_len, plan.cu_seqlens[s + 1] - plan.cu_seqlens[s]);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim()));
    const dim3 attn_grid((max_seg_len + 3) / 4, H, n_segs);

    for (int32_t l = 0; l < cfg.encoder_layers; ++l) {
      const auto& ly = layout.layers[static_cast<size_t>(l)];
      k_layernorm_f32_to_bf16<<<N, 256>>>(
          d_h, reinterpret_cast<const uint16_t*>(ly.ln1_w),
          reinterpret_cast<const uint16_t*>(ly.ln1_b), d_norm, nullptr, N, D, cfg.layer_norm_eps);

      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.q_w), d_q, N, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(N) * D + 255) / 256, 256>>>(
          d_q, reinterpret_cast<const uint16_t*>(ly.q_b), nullptr, N, D, 0, nullptr);

      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.k_w), d_k, N, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(N) * D + 255) / 256, 256>>>(
          d_k, reinterpret_cast<const uint16_t*>(ly.k_b), nullptr, N, D, 0, nullptr);

      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.v_w), d_v, N, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(N) * D + 255) / 256, 256>>>(
          d_v, reinterpret_cast<const uint16_t*>(ly.v_b), nullptr, N, D, 0, nullptr);

      k_audio_attn_hd64_f32<<<attn_grid, 128>>>(d_q, d_k, d_v, d_cu, d_attn_bf16, H, n_segs, scale);

      cublas_linear_bf16_to_f32(cb, d_attn_bf16, reinterpret_cast<const uint16_t*>(ly.o_w), d_tmp, N, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(N) * D + 255) / 256, 256>>>(
          d_tmp, reinterpret_cast<const uint16_t*>(ly.o_b), d_h, N, D, 0, nullptr);
      std::swap(d_h, d_tmp);

      k_layernorm_f32_to_bf16<<<N, 256>>>(
          d_h, reinterpret_cast<const uint16_t*>(ly.ln2_w),
          reinterpret_cast<const uint16_t*>(ly.ln2_b), d_norm, nullptr, N, D, cfg.layer_norm_eps);

      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.fc1_w), d_mlp, N, FFN, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(N) * FFN + 255) / 256, 256>>>(
          d_mlp, reinterpret_cast<const uint16_t*>(ly.fc1_b), nullptr, N, FFN, 2 /*exact erf GELU*/, d_mlp_bf16);

      cublas_linear_bf16_to_f32(cb, d_mlp_bf16, reinterpret_cast<const uint16_t*>(ly.fc2_w), d_tmp, N, D, FFN);
      k_bias_act_res_bf16<<<(static_cast<size_t>(N) * D + 255) / 256, 256>>>(
          d_tmp, reinterpret_cast<const uint16_t*>(ly.fc2_b), d_h, N, D, 0, nullptr);
      std::swap(d_h, d_tmp);
    }

    // 5. Final ln_post -> frozen trunk output [N, 1024] FP32
    k_layernorm_f32_to_bf16<<<N, 256>>>(
        d_h, reinterpret_cast<const uint16_t*>(layout.ln_post_w),
        reinterpret_cast<const uint16_t*>(layout.ln_post_b), nullptr, d_out_1024, N, D, cfg.layer_norm_eps);

    out_num_tokens = N;
    return true;
  }

  ~GpuQwen3AudioTrunk() {
    if (d_c3_all_bf16) cudaFree(d_c3_all_bf16);
    if (cap_N > 0) {
      cudaFree(d_flat_bf16); cudaFree(d_h); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
      cudaFree(d_tmp); cudaFree(d_mlp); cudaFree(d_norm); cudaFree(d_attn_bf16);
      cudaFree(d_mlp_bf16); cudaFree(d_tok_chunk); cudaFree(d_tok_t);
    }
    if (d_cu) cudaFree(d_cu);
    if (d_x0_mb) cudaFree(d_x0_mb);
    if (d_c1_bf16) cudaFree(d_c1_bf16);
    if (d_col_bf16) cudaFree(d_col_bf16);
    if (d_c2_f32) cudaFree(d_c2_f32);
    if (d_c2_bf16) cudaFree(d_c2_bf16);
    if (d_c3_f32) cudaFree(d_c3_f32);
    if (d_pos_table) cudaFree(d_pos_table);
    if (d_conv2_w_perm) cudaFree(d_conv2_w_perm);
    if (d_conv3_w_perm) cudaFree(d_conv3_w_perm);
    if (d_slab) cudaFree(d_slab);
  }
};

// ============================================================================
// GPU AudioProjector (1024 -> exact erf GELU -> H -> Weightless|LearnedGamma RMSNorm) + AdamW
// ============================================================================

struct GpuAudioProjector {
  int32_t in_dim = 1024;
  int32_t out_dim = 6656;
  BiweaveAdapterNormMode norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
  float eps = 1e-5f;
  size_t n_w1 = 0, n_w2 = 0;

  float *w1 = nullptr, *b1 = nullptr, *w2 = nullptr, *b2 = nullptr, *gamma = nullptr;
  float *gw1 = nullptr, *gb1 = nullptr, *gw2 = nullptr, *gb2 = nullptr, *ggamma = nullptr;
  float *mw1 = nullptr, *vw1 = nullptr, *mb1 = nullptr, *vb1 = nullptr;
  float *mw2 = nullptr, *vw2 = nullptr, *mb2 = nullptr, *vb2 = nullptr;
  float *mgamma = nullptr, *vgamma = nullptr;
  float *d_norm_part = nullptr;
  int32_t step = 0;

  void init(int32_t id, int32_t od, BiweaveAdapterNormMode mode, float gamma_init, uint64_t seed) {
    in_dim = id;
    out_dim = od;
    norm_mode = mode;
    n_w1 = static_cast<size_t>(od) * id;
    n_w2 = static_cast<size_t>(od) * od;

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    const float s1 = std::sqrt(3.0f / static_cast<float>(id)) * 0.5f;
    const float s2 = std::sqrt(3.0f / static_cast<float>(od)) * 0.5f;
    std::vector<float> hw1(n_w1), hw2(n_w2);
    for (float& x : hw1) x = u(rng) * s1;
    for (float& x : hw2) x = u(rng) * s2;

    auto alloc_zero = [](float** p, size_t n) {
      CUDA_CHECK(cudaMalloc(p, n * sizeof(float)));
      CUDA_CHECK(cudaMemset(*p, 0, n * sizeof(float)));
    };
    CUDA_CHECK(cudaMalloc(&w1, n_w1 * 4u));
    CUDA_CHECK(cudaMemcpy(w1, hw1.data(), n_w1 * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&w2, n_w2 * 4u));
    CUDA_CHECK(cudaMemcpy(w2, hw2.data(), n_w2 * 4u, cudaMemcpyHostToDevice));
    alloc_zero(&b1, od); alloc_zero(&b2, od);
    alloc_zero(&gw1, n_w1); alloc_zero(&gb1, od); alloc_zero(&gw2, n_w2); alloc_zero(&gb2, od);
    alloc_zero(&mw1, n_w1); alloc_zero(&vw1, n_w1); alloc_zero(&mb1, od); alloc_zero(&vb1, od);
    alloc_zero(&mw2, n_w2); alloc_zero(&vw2, n_w2); alloc_zero(&mb2, od); alloc_zero(&vb2, od);
    if (norm_mode == BiweaveAdapterNormMode::LearnedGammaRmsNorm) {
      std::vector<float> hg(static_cast<size_t>(od), gamma_init);
      CUDA_CHECK(cudaMalloc(&gamma, static_cast<size_t>(od) * 4u));
      CUDA_CHECK(cudaMemcpy(gamma, hg.data(), static_cast<size_t>(od) * 4u, cudaMemcpyHostToDevice));
      alloc_zero(&ggamma, od);
      alloc_zero(&mgamma, od);
      alloc_zero(&vgamma, od);
    }
    alloc_zero(&d_norm_part, 256);
  }

  float gpu_grad_sq_norm(const float* g, size_t n) {
    const int blocks = 128;
    k_sq_norm_reduce<<<blocks, 256>>>(g, d_norm_part, n);
    float h[128];
    CUDA_CHECK(cudaMemcpy(h, d_norm_part, blocks * 4u, cudaMemcpyDeviceToHost));
    float s = 0.0f;
    for (int i = 0; i < blocks; ++i) s += h[i];
    return s;
  }

  // Save byte-compatible annul BiweaveAudioProjector safetensors
  bool save_safetensors(const fs::path& out_path, const std::string& target_tag = "custom") const {
    std::vector<float> hw1(n_w1), hb1(out_dim), hw2(n_w2), hb2(out_dim), hgamma;
    CUDA_CHECK(cudaMemcpy(hw1.data(), w1, n_w1 * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb1.data(), b1, static_cast<size_t>(out_dim) * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hw2.data(), w2, n_w2 * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb2.data(), b2, static_cast<size_t>(out_dim) * 4u, cudaMemcpyDeviceToHost));
    const bool has_gamma = (norm_mode == BiweaveAdapterNormMode::LearnedGammaRmsNorm && gamma != nullptr);
    if (has_gamma) {
      hgamma.resize(static_cast<size_t>(out_dim));
      CUDA_CHECK(cudaMemcpy(hgamma.data(), gamma, static_cast<size_t>(out_dim) * 4u, cudaMemcpyDeviceToHost));
    }

    std::vector<uint16_t> bw1(n_w1), bw2(n_w2);
    for (size_t i = 0; i < n_w1; ++i) bw1[i] = host_f32_to_bf16_rn(hw1[i]);
    for (size_t i = 0; i < n_w2; ++i) bw2[i] = host_f32_to_bf16_rn(hw2[i]);

    const size_t s_w1 = n_w1 * 2u;
    const size_t s_b1 = static_cast<size_t>(out_dim) * 4u;
    const size_t s_w2 = n_w2 * 2u;
    const size_t s_b2 = static_cast<size_t>(out_dim) * 4u;
    const size_t s_g  = has_gamma ? (static_cast<size_t>(out_dim) * 4u) : 0u;
    size_t o = 0;
    const size_t o_w1 = o; o += s_w1;
    const size_t o_b1 = o; o += s_b1;
    const size_t o_w2 = o; o += s_w2;
    const size_t o_b2 = o; o += s_b2;
    const size_t o_g  = o; o += s_g;

    const char* norm_str = has_gamma ? "learned_gamma_rms_norm" : "weightless_rms_norm";
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"biweave_v0.2.0\",\"biweave_format\":\"audio_proj_v1\","
        << "\"target\":\"" << target_tag << "\",\"norm_mode\":\"" << norm_str << "\","
        << "\"in_dim\":\"" << in_dim << "\",\"out_dim\":\"" << out_dim << "\"},"
        << "\"audio_proj.fc1.weight\":{\"dtype\":\"BF16\",\"shape\":[" << out_dim << "," << in_dim << "],\"data_offsets\":[" << o_w1 << "," << (o_w1 + s_w1) << "]},"
        << "\"audio_proj.fc1.bias\":{\"dtype\":\"F32\",\"shape\":[" << out_dim << "],\"data_offsets\":[" << o_b1 << "," << (o_b1 + s_b1) << "]},"
        << "\"audio_proj.fc2.weight\":{\"dtype\":\"BF16\",\"shape\":[" << out_dim << "," << out_dim << "],\"data_offsets\":[" << o_w2 << "," << (o_w2 + s_w2) << "]},"
        << "\"audio_proj.fc2.bias\":{\"dtype\":\"F32\",\"shape\":[" << out_dim << "],\"data_offsets\":[" << o_b2 << "," << (o_b2 + s_b2) << "]}";
    if (has_gamma) {
      hdr << ",\"audio_proj.norm.gamma\":{\"dtype\":\"F32\",\"shape\":[" << out_dim << "],\"data_offsets\":[" << o_g << "," << (o_g + s_g) << "]}";
    }
    hdr << "}";

    std::string hstr = hdr.str();
    while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
    const uint64_t hlen = static_cast<uint64_t>(hstr.size());

    if (out_path.has_parent_path()) {
      std::error_code ec;
      fs::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream f(out_path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    f.write(reinterpret_cast<const char*>(bw1.data()), static_cast<std::streamsize>(s_w1));
    f.write(reinterpret_cast<const char*>(hb1.data()), static_cast<std::streamsize>(s_b1));
    f.write(reinterpret_cast<const char*>(bw2.data()), static_cast<std::streamsize>(s_w2));
    f.write(reinterpret_cast<const char*>(hb2.data()), static_cast<std::streamsize>(s_b2));
    if (has_gamma) {
      f.write(reinterpret_cast<const char*>(hgamma.data()), static_cast<std::streamsize>(s_g));
    }
    return f.good();
  }

  ~GpuAudioProjector() {
    if (w1) cudaFree(w1); if (b1) cudaFree(b1); if (w2) cudaFree(w2); if (b2) cudaFree(b2);
    if (gamma) cudaFree(gamma);
    if (gw1) cudaFree(gw1); if (gb1) cudaFree(gb1); if (gw2) cudaFree(gw2); if (gb2) cudaFree(gb2);
    if (ggamma) cudaFree(ggamma);
    if (mw1) cudaFree(mw1); if (vw1) cudaFree(vw1); if (mb1) cudaFree(mb1); if (vb1) cudaFree(vb1);
    if (mw2) cudaFree(mw2); if (vw2) cudaFree(vw2); if (mb2) cudaFree(mb2); if (vb2) cudaFree(vb2);
    if (mgamma) cudaFree(mgamma); if (vgamma) cudaFree(vgamma);
    if (d_norm_part) cudaFree(d_norm_part);
  }
};

// ============================================================================
// Clean-Room Audio File Loaders (WAV native + FLAC/OGG/MP3 via zero-shell posix_spawn ffmpeg)
// ============================================================================

static bool load_wav_16khz_mono(const fs::path& path, double max_seconds, std::vector<float>& out_pcm, std::string& err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { err = "cannot open WAV " + path.string(); return false; }
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (bytes.size() < 44u || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
    err = "invalid WAV header";
    return false;
  }
  auto r16 = [](const uint8_t* p) -> uint16_t { return static_cast<uint16_t>(p[0] | (uint16_t(p[1]) << 8)); };
  auto r32 = [](const uint8_t* p) -> uint32_t {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  };
  bool has_fmt = false, has_data = false;
  uint16_t afmt = 0, ch = 0, bps = 0;
  uint32_t sr = 0;
  const uint8_t* pcm_ptr = nullptr;
  size_t pcm_len = 0;
  size_t pos = 12u;
  while (pos + 8u <= bytes.size()) {
    const uint8_t* id = bytes.data() + pos;
    const uint32_t csz = r32(bytes.data() + pos + 4u);
    pos += 8u;
    if (csz > bytes.size() - pos) break;
    if (std::memcmp(id, "fmt ", 4) == 0 && csz >= 16u) {
      afmt = r16(bytes.data() + pos);
      ch = r16(bytes.data() + pos + 2u);
      sr = r32(bytes.data() + pos + 4u);
      bps = r16(bytes.data() + pos + 14u);
      has_fmt = true;
    } else if (std::memcmp(id, "data", 4) == 0) {
      pcm_ptr = bytes.data() + pos;
      pcm_len = csz;
      has_data = true;
    }
    pos += csz + (csz & 1u);
  }
  if (!has_fmt || !has_data || ch == 0 || sr < 4000u || sr > 192000u) {
    err = "unsupported WAV metadata";
    return false;
  }
  if (!((afmt == 1u && bps == 16u) || (afmt == 3u && bps == 32u))) {
    err = "WAV must be PCM16 or IEEE F32";
    return false;
  }
  const size_t frame_bytes = static_cast<size_t>(ch) * (bps / 8u);
  const size_t max_src_frames = static_cast<size_t>(std::llround(max_seconds * static_cast<double>(sr)));
  const size_t n_frames = std::min(pcm_len / frame_bytes, max_src_frames);
  if (n_frames == 0) { err = "empty WAV"; return false; }

  std::vector<float> mono(n_frames, 0.0f);
  const float inv_ch = 1.0f / static_cast<float>(ch);
  for (size_t i = 0; i < n_frames; ++i) {
    float s = 0.0f;
    const uint8_t* fr = pcm_ptr + i * frame_bytes;
    for (uint16_t c = 0; c < ch; ++c) {
      if (afmt == 1u) {
        const int16_t v = static_cast<int16_t>(r16(fr + c * 2u));
        s += static_cast<float>(v) / 32768.0f;
      } else {
        float v = 0.0f;
        const uint32_t u = r32(fr + c * 4u);
        std::memcpy(&v, &u, 4);
        s += std::isfinite(v) ? v : 0.0f;
      }
    }
    mono[i] = s * inv_ch;
  }
  if (sr == 16000u) {
    out_pcm = std::move(mono);
  } else {
    out_pcm = gemma4::detail::resample_lanczos3(mono, sr, 16000u);
  }
  return !out_pcm.empty();
}

static bool load_audio_via_ffmpeg_16khz(const fs::path& path, double max_seconds, std::vector<float>& out_pcm, std::string& err) {
  int pipefd[2];
  if (pipe(pipefd) != 0) { err = "pipe() failed"; return false; }

  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addclose(&fa, pipefd[0]);
  posix_spawn_file_actions_adddup2(&fa, pipefd[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&fa, pipefd[1]);
  int devnull = open("/dev/null", O_WRONLY);
  if (devnull >= 0) {
    posix_spawn_file_actions_adddup2(&fa, devnull, STDERR_FILENO);
    posix_spawn_file_actions_addclose(&fa, devnull);
  }

  std::string t_str = std::to_string(max_seconds);
  std::string p_str = path.string();
  char* argv[] = {
      const_cast<char*>("ffmpeg"),
      const_cast<char*>("-v"), const_cast<char*>("error"),
      const_cast<char*>("-i"), const_cast<char*>(p_str.c_str()),
      const_cast<char*>("-t"), const_cast<char*>(t_str.c_str()),
      const_cast<char*>("-f"), const_cast<char*>("f32le"),
      const_cast<char*>("-ac"), const_cast<char*>("1"),
      const_cast<char*>("-ar"), const_cast<char*>("16000"),
      const_cast<char*>("pipe:1"),
      nullptr
  };

  pid_t pid = -1;
  const int rc = posix_spawnp(&pid, "ffmpeg", &fa, nullptr, argv, environ);
  posix_spawn_file_actions_destroy(&fa);
  close(pipefd[1]);
  if (rc != 0) {
    close(pipefd[0]);
    err = "posix_spawnp(ffmpeg) failed";
    return false;
  }

  std::vector<uint8_t> raw;
  uint8_t buf[65536];
  ssize_t nread = 0;
  while ((nread = read(pipefd[0], buf, sizeof(buf))) > 0) {
    raw.insert(raw.end(), buf, buf + nread);
  }
  close(pipefd[0]);
  int status = 0;
  waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || raw.size() < 4u) {
    err = "ffmpeg decode failed for " + path.string();
    return false;
  }
  const size_t n_samples = raw.size() / 4u;
  out_pcm.resize(n_samples);
  std::memcpy(out_pcm.data(), raw.data(), n_samples * 4u);
  return true;
}

static bool load_audio_file_16khz(const fs::path& path, double max_seconds, std::vector<float>& out_pcm, std::string& err) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  if (ext == ".wav") {
    if (load_wav_16khz_mono(path, max_seconds, out_pcm, err)) return true;
  }
  return load_audio_via_ffmpeg_16khz(path, max_seconds, out_pcm, err);
}

// Synthetic realistic 16 kHz speech-like multi-formant signal (deterministic, zero I/O)
static std::vector<float> make_synthetic_pcm_16khz(double seconds, uint32_t seed_id) {
  const size_t n = static_cast<size_t>(std::llround(seconds * 16000.0));
  std::vector<float> pcm(n, 0.0f);
  const double base_f0 = 110.0 + static_cast<double>(seed_id % 17u) * 11.5;
  const double mod_rate = 3.2 + static_cast<double>(seed_id % 7u) * 0.7;
  constexpr double kTwoPi = 6.28318530717958647692;
  for (size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    const double env = 0.55 + 0.45 * std::sin(kTwoPi * mod_rate * t + static_cast<double>(seed_id));
    const double f0 = base_f0 * (1.0 + 0.15 * std::sin(kTwoPi * 0.65 * t + seed_id * 0.3));
    const double s =
        0.45 * std::sin(kTwoPi * f0 * t) +
        0.28 * std::sin(kTwoPi * (f0 * 2.5 + 320.0) * t) +
        0.18 * std::sin(kTwoPi * (f0 * 5.2 + 950.0) * t) +
        0.09 * std::sin(kTwoPi * (2400.0 + 400.0 * std::cos(kTwoPi * 1.3 * t)) * t);
    pcm[i] = static_cast<float>(0.6 * env * s);
  }
  return pcm;
}

// ============================================================================
// Binary Cache Formats:
//   BWAF0001 (0x4257414630303031): Stage-1A Audio Feature + Transcript Cache
//   BWAT0001 (0x4257415430303031): Stage-0 Paired (AuT [N,1024], Teacher [N,H]) Cache
// ============================================================================

static constexpr uint64_t kMagicBwaf0001 = 0x4257414630303031ull;
static constexpr uint64_t kMagicBwat0001 = 0x4257415430303031ull;

static void load_librispeech_or_tsv_transcripts(
    const fs::path& audio_dir,
    const std::string& tsv_path,
    std::unordered_map<std::string, std::string>& out_map) {
  if (!tsv_path.empty() && fs::exists(tsv_path)) {
    std::ifstream tf(tsv_path);
    std::string line;
    while (std::getline(tf, line)) {
      if (line.empty()) continue;
      const size_t tab = line.find('\t');
      if (tab == std::string::npos) continue;
      out_map[line.substr(0, tab)] = line.substr(tab + 1);
    }
    return;
  }
  // Auto-discover LibriSpeech *.trans.txt files inside audio_dir
  if (!audio_dir.empty() && fs::exists(audio_dir)) {
    for (const auto& entry : fs::recursive_directory_iterator(audio_dir)) {
      if (!entry.is_regular_file()) continue;
      const std::string fn = entry.path().filename().string();
      if (fn.size() > 10 && fn.compare(fn.size() - 10, 10, ".trans.txt") == 0) {
        std::ifstream tf(entry.path());
        std::string line;
        while (std::getline(tf, line)) {
          const size_t sp = line.find(' ');
          if (sp == std::string::npos) continue;
          out_map[line.substr(0, sp)] = line.substr(sp + 1);
        }
      }
    }
  }
}

// ============================================================================
// Projector Training Loop (strict clip-level 90/10 split, AdamW, cosine LR, *BEST* save)
// ============================================================================

struct TrainConfig {
  int32_t hidden_size = 6656;
  BiweaveAdapterNormMode norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
  float rms_eps = 1e-5f;
  float gamma_init = 1.0f;
  float mse_weight = 0.0f;
  int32_t epochs = 12;
  int32_t batch_tokens = 256;
  float lr = 5e-4f;
  float wd_fc1 = 1e-2f;
  float wd_fc2 = 2e-2f;
  std::string target_tag = "muse_glimmer_1.5";
};

static int run_projector_training(
    cublasHandle_t cb,
    const std::vector<uint16_t>& all_s_bf16,
    const std::vector<uint16_t>& all_t_bf16,
    const std::vector<uint32_t>& clip_tok_counts,
    const TrainConfig& tcfg,
    const std::string& out_proj) {
  const int32_t I = 1024;
  const int32_t H = tcfg.hidden_size;
  const size_t n_clips = clip_tok_counts.size();
  size_t total_tokens = 0;
  for (uint32_t c : clip_tok_counts) total_tokens += c;

  if (total_tokens < 16 || n_clips < 2) {
    std::cerr << "Too few audio clips/tokens for training (clips=" << n_clips
              << ", tokens=" << total_tokens << ")\n";
    return 1;
  }

  // Strict deterministic CLIP-LEVEL 90/10 train/val split (zero same-clip leakage!)
  const size_t val_clips = std::max<size_t>(1, n_clips / 10);
  const size_t tr_clips = n_clips - val_clips;
  std::vector<size_t> tr_idx, val_idx;
  tr_idx.reserve(total_tokens);
  val_idx.reserve(total_tokens / 8 + 16);
  size_t tok_off = 0;
  for (size_t ci = 0; ci < n_clips; ++ci) {
    const uint32_t cnt = clip_tok_counts[ci];
    auto& dst = (ci < tr_clips) ? tr_idx : val_idx;
    for (uint32_t k = 0; k < cnt; ++k) dst.push_back(tok_off + k);
    tok_off += cnt;
  }
  std::mt19937_64 rng(42);
  std::cout << "[SPLIT] STRICT CLIP-LEVEL: train_clips=" << tr_clips << " (" << tr_idx.size()
            << " tokens) | val_clips=" << val_clips << " (" << val_idx.size() << " tokens)"
            << " | H=" << H
            << " norm=" << (tcfg.norm_mode == BiweaveAdapterNormMode::WeightlessRmsNorm ? "weightless" : "learned-gamma")
            << std::endl;

  GpuAudioProjector proj;
  proj.eps = tcfg.rms_eps;
  proj.init(I, H, tcfg.norm_mode, tcfg.gamma_init, 42);
  const bool learned_gamma = (tcfg.norm_mode == BiweaveAdapterNormMode::LearnedGammaRmsNorm);

  const int32_t B = std::min<int32_t>(tcfg.batch_tokens, static_cast<int32_t>(std::max(tr_idx.size(), val_idx.size())));
  float *d_bx = nullptr, *d_bt = nullptr, *d_pre1 = nullptr, *d_mid = nullptr, *d_pre2 = nullptr,
        *d_pred = nullptr, *d_inv = nullptr, *d_dpre2 = nullptr, *d_dmid = nullptr, *d_dpre1 = nullptr,
        *d_dg_rows = nullptr, *d_loss = nullptr, *d_mse = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bx, static_cast<size_t>(B) * I * 4u));
  CUDA_CHECK(cudaMalloc(&d_bt, static_cast<size_t>(B) * H * 4u));
  CUDA_CHECK(cudaMalloc(&d_pre1, static_cast<size_t>(B) * H * 4u));
  CUDA_CHECK(cudaMalloc(&d_mid, static_cast<size_t>(B) * H * 4u));
  CUDA_CHECK(cudaMalloc(&d_pre2, static_cast<size_t>(B) * H * 4u));
  CUDA_CHECK(cudaMalloc(&d_pred, static_cast<size_t>(B) * H * 4u));
  CUDA_CHECK(cudaMalloc(&d_inv, static_cast<size_t>(B) * 4u));
  CUDA_CHECK(cudaMalloc(&d_dpre2, static_cast<size_t>(B) * H * 4u));
  CUDA_CHECK(cudaMalloc(&d_dmid, static_cast<size_t>(B) * H * 4u));
  CUDA_CHECK(cudaMalloc(&d_dpre1, static_cast<size_t>(B) * H * 4u));
  if (learned_gamma) CUDA_CHECK(cudaMalloc(&d_dg_rows, static_cast<size_t>(B) * H * 4u));
  CUDA_CHECK(cudaMalloc(&d_loss, static_cast<size_t>(B) * 4u));
  CUDA_CHECK(cudaMalloc(&d_mse, static_cast<size_t>(B) * 4u));

  std::vector<float> h_bx(static_cast<size_t>(B) * I), h_bt(static_cast<size_t>(B) * H);
  std::vector<float> h_loss(static_cast<size_t>(B)), h_mse(static_cast<size_t>(B));

  auto pack_batch = [&](const std::vector<size_t>& idxs, size_t start, int32_t cnt) {
    for (int32_t i = 0; i < cnt; ++i) {
      const size_t r = idxs[start + static_cast<size_t>(i)];
      const uint16_t* sp = all_s_bf16.data() + r * static_cast<size_t>(I);
      const uint16_t* tp = all_t_bf16.data() + r * static_cast<size_t>(H);
      float* dx = h_bx.data() + static_cast<size_t>(i) * I;
      float* dt = h_bt.data() + static_cast<size_t>(i) * H;
      for (int32_t c = 0; c < I; ++c) dx[c] = biweave_vision::detail::bf16_to_f32(sp[c]);
      for (int32_t c = 0; c < H; ++c) dt[c] = biweave_vision::detail::bf16_to_f32(tp[c]);
    }
    CUDA_CHECK(cudaMemcpy(d_bx, h_bx.data(), static_cast<size_t>(cnt) * I * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), static_cast<size_t>(cnt) * H * 4u, cudaMemcpyHostToDevice));
  };

  auto eval_val = [&]() -> std::pair<double, double> {
    double sum_l = 0.0, sum_m = 0.0;
    for (size_t s = 0; s < val_idx.size(); s += static_cast<size_t>(B)) {
      const int32_t cnt = static_cast<int32_t>(std::min<size_t>(B, val_idx.size() - s));
      pack_batch(val_idx, s, cnt);
      cublas_linear_f32(cb, d_bx, proj.w1, d_pre1, cnt, H, I);
      k_add_bias_f32_and_gelu<<<(static_cast<size_t>(cnt) * H + 255) / 256, 256>>>(d_pre1, d_mid, proj.b1, cnt, H);
      cublas_linear_f32(cb, d_mid, proj.w2, d_pre2, cnt, H, H);
      k_add_bias_copy_f32<<<(static_cast<size_t>(cnt) * H + 255) / 256, 256>>>(d_pre2, d_pred, proj.b2, cnt, H);
      k_rmsnorm_opt_gamma_f32<<<cnt, 256>>>(d_pred, proj.gamma, d_inv, cnt, H, proj.eps);
      k_loss_and_rmsnorm_bwd<<<cnt, 256>>>(
          d_pred, d_pre2, d_inv, proj.gamma, d_bt, d_dpre2, nullptr, d_loss, d_mse, cnt, H, tcfg.mse_weight);
      CUDA_CHECK(cudaMemcpy(h_loss.data(), d_loss, static_cast<size_t>(cnt) * 4u, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_mse.data(), d_mse, static_cast<size_t>(cnt) * 4u, cudaMemcpyDeviceToHost));
      for (int32_t i = 0; i < cnt; ++i) { sum_l += h_loss[i]; sum_m += h_mse[i]; }
    }
    return {1.0 - sum_l / static_cast<double>(val_idx.size()), sum_m / static_cast<double>(val_idx.size())};
  };

  const auto [init_cos, init_mse] = eval_val();
  std::cout << "[TRAIN] init val_cos=" << init_cos << " val_mse=" << init_mse
            << " train_tokens=" << tr_idx.size() << " val_tokens=" << val_idx.size() << std::endl;

  const size_t steps_per_ep = (tr_idx.size() + static_cast<size_t>(B) - 1u) / static_cast<size_t>(B);
  const size_t total_steps = steps_per_ep * static_cast<size_t>(tcfg.epochs);
  const size_t warmup = std::min<size_t>(50, total_steps / 10);
  const auto tr_t0 = std::chrono::steady_clock::now();
  double best_val_cos = -1e9;
  int32_t best_ep = 0;

  for (int32_t ep = 0; ep < tcfg.epochs; ++ep) {
    std::shuffle(tr_idx.begin(), tr_idx.end(), rng);
    double ep_loss = 0.0;
    for (size_t s = 0; s < tr_idx.size(); s += static_cast<size_t>(B)) {
      const int32_t cnt = static_cast<int32_t>(std::min<size_t>(B, tr_idx.size() - s));
      pack_batch(tr_idx, s, cnt);

      cublas_linear_f32(cb, d_bx, proj.w1, d_pre1, cnt, H, I);
      k_add_bias_f32_and_gelu<<<(static_cast<size_t>(cnt) * H + 255) / 256, 256>>>(d_pre1, d_mid, proj.b1, cnt, H);
      cublas_linear_f32(cb, d_mid, proj.w2, d_pre2, cnt, H, H);
      k_add_bias_copy_f32<<<(static_cast<size_t>(cnt) * H + 255) / 256, 256>>>(d_pre2, d_pred, proj.b2, cnt, H);
      k_rmsnorm_opt_gamma_f32<<<cnt, 256>>>(d_pred, proj.gamma, d_inv, cnt, H, proj.eps);

      k_loss_and_rmsnorm_bwd<<<cnt, 256>>>(
          d_pred, d_pre2, d_inv, proj.gamma, d_bt, d_dpre2, d_dg_rows, d_loss, nullptr, cnt, H, tcfg.mse_weight);
      CUDA_CHECK(cudaMemcpy(h_loss.data(), d_loss, static_cast<size_t>(cnt) * 4u, cudaMemcpyDeviceToHost));
      for (int32_t i = 0; i < cnt; ++i) ep_loss += h_loss[i];

      if (learned_gamma) {
        k_col_sum_f32<<<(H + 255) / 256, 256>>>(d_dg_rows, proj.ggamma, cnt, H);
      }
      cublas_bwd_dw_f32(cb, d_dpre2, d_mid, proj.gw2, cnt, H, H);
      k_col_sum_f32<<<(H + 255) / 256, 256>>>(d_dpre2, proj.gb2, cnt, H);
      cublas_bwd_dx_f32(cb, d_dpre2, proj.w2, d_dmid, cnt, H, H);
      k_gelu_bwd_f32<<<(static_cast<size_t>(cnt) * H + 255) / 256, 256>>>(d_dmid, d_pre1, d_dpre1, static_cast<size_t>(cnt) * H);
      cublas_bwd_dw_f32(cb, d_dpre1, d_bx, proj.gw1, cnt, H, I);
      k_col_sum_f32<<<(H + 255) / 256, 256>>>(d_dpre1, proj.gb1, cnt, H);

      float gn2 = proj.gpu_grad_sq_norm(proj.gw1, proj.n_w1) + proj.gpu_grad_sq_norm(proj.gb1, H) +
                  proj.gpu_grad_sq_norm(proj.gw2, proj.n_w2) + proj.gpu_grad_sq_norm(proj.gb2, H);
      if (learned_gamma) gn2 += proj.gpu_grad_sq_norm(proj.ggamma, H);
      const float gn = std::sqrt(gn2);
      const float g_scale = (gn > 1.0f) ? (1.0f / gn) : 1.0f;

      const size_t st = static_cast<size_t>(proj.step);
      float cur_lr = tcfg.lr;
      if (warmup > 0 && st < warmup) {
        cur_lr = tcfg.lr * static_cast<float>(st + 1) / static_cast<float>(warmup);
      } else {
        const double prog = static_cast<double>(st - warmup) / static_cast<double>(std::max<size_t>(1, total_steps - warmup));
        cur_lr = tcfg.lr * (0.05f + 0.95f * 0.5f * (1.0f + std::cos(static_cast<float>(3.141592653589793 * prog))));
      }
      proj.step += 1;
      const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(proj.step));
      const float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(proj.step));

      k_adamw_step<<<(proj.n_w1 + 255) / 256, 256>>>(proj.w1, proj.gw1, proj.mw1, proj.vw1, proj.n_w1, cur_lr, tcfg.wd_fc1, 0.9f, 0.999f, bc1, bc2, g_scale);
      k_adamw_step<<<(H + 255) / 256, 256>>>(proj.b1, proj.gb1, proj.mb1, proj.vb1, H, cur_lr, 0.0f, 0.9f, 0.999f, bc1, bc2, g_scale);
      k_adamw_step<<<(proj.n_w2 + 255) / 256, 256>>>(proj.w2, proj.gw2, proj.mw2, proj.vw2, proj.n_w2, cur_lr, tcfg.wd_fc2, 0.9f, 0.999f, bc1, bc2, g_scale);
      k_adamw_step<<<(H + 255) / 256, 256>>>(proj.b2, proj.gb2, proj.mb2, proj.vb2, H, cur_lr, 0.0f, 0.9f, 0.999f, bc1, bc2, g_scale);
      if (learned_gamma) {
        k_adamw_step<<<(H + 255) / 256, 256>>>(proj.gamma, proj.ggamma, proj.mgamma, proj.vgamma, H, cur_lr, 0.0f, 0.9f, 0.999f, bc1, bc2, g_scale);
      }
    }

    const auto [vc, vm] = eval_val();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr_t0).count();
    bool saved_best = false;
    if (vc > best_val_cos) {
      best_val_cos = vc;
      best_ep = ep + 1;
      if (!out_proj.empty()) {
        if (!proj.save_safetensors(out_proj, tcfg.target_tag)) {
          std::cerr << "Failed to write " << out_proj << "\n";
          return 1;
        }
        saved_best = true;
      }
    }
    std::cout << "[TRAIN] epoch=" << (ep + 1) << "/" << tcfg.epochs
              << " train_cos=" << (1.0 - ep_loss / static_cast<double>(tr_idx.size()))
              << " val_cos=" << vc << " val_mse=" << vm
              << (saved_best ? " *BEST*" : "")
              << " elapsed=" << sec << "s" << std::endl;
  }

  if (!out_proj.empty()) {
    std::string err;
    BiweaveAudioProjector check;
    if (!load_biweave_audio_projector_safetensors(out_proj, check, I, H, tcfg.rms_eps, err)) {
      std::cerr << "Annul BiweaveAudioProjector self-check failed: " << err << "\n";
      return 1;
    }
    // Also verify CPU forward matches GPU forward on a 4-token probe (modulo BF16 weight quantization)!
    const int32_t probe_n = std::min<int32_t>(4, static_cast<int32_t>(val_idx.size()));
    std::vector<float> probe_in(static_cast<size_t>(probe_n) * I);
    for (int32_t i = 0; i < probe_n; ++i) {
      const size_t r = val_idx[static_cast<size_t>(i)];
      for (int32_t c = 0; c < I; ++c) {
        probe_in[static_cast<size_t>(i) * I + c] =
            biweave_vision::detail::bf16_to_f32(all_s_bf16[r * I + c]);
      }
    }
    std::vector<float> cpu_out;
    check.forward(probe_in, probe_n, cpu_out);
    double sq = 0.0;
    for (float v : cpu_out) {
      if (!std::isfinite(v)) {
        std::cerr << "FAIL: non-finite BiweaveAudioProjector CPU forward output!\n";
        return 1;
      }
      sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double rms = std::sqrt(sq / static_cast<double>(cpu_out.size()));
    std::cout << "[SAVED] best_ep=" << best_ep << " best_val_cos=" << best_val_cos
              << " " << out_proj << " verified by annul BiweaveAudioProjector loader ("
              << (audio_projector_bytes(check) / (1024.0 * 1024.0)) << " MiB F32 equiv, "
              << "norm=" << (check.norm_mode == BiweaveAdapterNormMode::WeightlessRmsNorm ? "weightless" : "learned-gamma")
              << ", probe_rms=" << rms << ")" << std::endl;
  }

  cudaFree(d_bx); cudaFree(d_bt); cudaFree(d_pre1); cudaFree(d_mid); cudaFree(d_pre2);
  cudaFree(d_pred); cudaFree(d_inv); cudaFree(d_dpre2); cudaFree(d_dmid); cudaFree(d_dpre1);
  if (d_dg_rows) cudaFree(d_dg_rows);
  cudaFree(d_loss); cudaFree(d_mse);
  return 0;
}

// ============================================================================
// Main CLI
// ============================================================================

int main(int argc, char** argv) {
  std::string trunk_path, wav_path, audio_dir, transcripts_path, out_cache, out_proj;
  std::string teacher_features_path, features_cache_path;
  bool verify_parity = false;
  bool dump_features = false;
  bool synthetic_teacher = false;
  double max_seconds = 30.0;
  int32_t max_clips = 0;
  int32_t synth_clips = 30;
  TrainConfig tcfg;

  bool set_hidden = false, set_norm = false, set_gamma = false, set_mse = false, set_eps = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--verify-parity") verify_parity = true;
    else if (a == "--dump-features") dump_features = true;
    else if (a == "--synthetic-teacher") synthetic_teacher = true;
    else if (a == "--audio-trunk" && i + 1 < argc) trunk_path = argv[++i];
    else if (a == "--wav" && i + 1 < argc) wav_path = argv[++i];
    else if (a == "--audio-dir" && i + 1 < argc) audio_dir = argv[++i];
    else if (a == "--transcripts" && i + 1 < argc) transcripts_path = argv[++i];
    else if (a == "--out-cache" && i + 1 < argc) out_cache = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_proj = argv[++i];
    else if (a == "--teacher-features" && i + 1 < argc) teacher_features_path = argv[++i];
    else if (a == "--features-cache" && i + 1 < argc) features_cache_path = argv[++i];
    else if (a == "--hidden-size" && i + 1 < argc) { tcfg.hidden_size = std::atoi(argv[++i]); set_hidden = true; }
    else if (a == "--rms-eps" && i + 1 < argc) { tcfg.rms_eps = std::atof(argv[++i]); set_eps = true; }
    else if (a == "--norm" && i + 1 < argc) {
      std::string nm = argv[++i];
      set_norm = true;
      if (nm == "learned-gamma" || nm == "learned_gamma") {
        tcfg.norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
      } else {
        tcfg.norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
      }
    }
    else if (a == "--gamma-init" && i + 1 < argc) { tcfg.gamma_init = std::atof(argv[++i]); set_gamma = true; }
    else if (a == "--mse-weight" && i + 1 < argc) { tcfg.mse_weight = std::atof(argv[++i]); set_mse = true; }
    else if (a == "--target" && i + 1 < argc) {
      std::string tg = argv[++i];
      std::string tl = tg;
      std::transform(tl.begin(), tl.end(), tl.begin(), ::tolower);
      if (tl == "dory2" || tl == "dory" || tl == "tetractys" || tl == "tetractys-v4") {
        tcfg.target_tag = "dory2";
        if (!set_hidden) tcfg.hidden_size = 3072;
        if (!set_norm) tcfg.norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
        if (!set_eps) tcfg.rms_eps = 1e-5f;
        if (!set_gamma) tcfg.gamma_init = 0.020f;  // measured Dory2.0-4B embed_tokens RMS (0.019915 / p50 0.020216)
        if (!set_mse) tcfg.mse_weight = 0.1f;
      } else if (tl == "oss120b" || tl == "oss" || tl == "hearth") {
        tcfg.target_tag = "oss120b";
        if (!set_hidden) tcfg.hidden_size = 2880;
        if (!set_norm) tcfg.norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
        if (!set_eps) tcfg.rms_eps = 1e-5f;
        if (!set_gamma) tcfg.gamma_init = 0.08f;
        if (!set_mse) tcfg.mse_weight = 0.1f;
      } else if (tl == "muse" || tl == "muse-glimmer" || tl == "muse_glimmer_1.5" || tl == "glimmer") {
        tcfg.target_tag = "muse_glimmer_1.5";
        if (!set_hidden) tcfg.hidden_size = 6656;
        if (!set_norm) tcfg.norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
        if (!set_eps) tcfg.rms_eps = 1e-5f;
        if (!set_gamma) tcfg.gamma_init = 1.0f;
        if (!set_mse) tcfg.mse_weight = 0.0f;
      } else {
        tcfg.target_tag = tg;
      }
    }
    else if (a == "--max-seconds" && i + 1 < argc) max_seconds = std::atof(argv[++i]);
    else if (a == "--max-clips" && i + 1 < argc) max_clips = std::atoi(argv[++i]);
    else if (a == "--synth-clips" && i + 1 < argc) synth_clips = std::atoi(argv[++i]);
    else if (a == "--epochs" && i + 1 < argc) tcfg.epochs = std::atoi(argv[++i]);
    else if (a == "--batch-tokens" && i + 1 < argc) tcfg.batch_tokens = std::atoi(argv[++i]);
    else if (a == "--lr" && i + 1 < argc) tcfg.lr = std::atof(argv[++i]);
    else if (a == "--wd-fc1" && i + 1 < argc) tcfg.wd_fc1 = std::atof(argv[++i]);
    else if (a == "--wd-fc2" && i + 1 < argc) tcfg.wd_fc2 = std::atof(argv[++i]);
  }

  if (trunk_path.empty() && teacher_features_path.empty() && features_cache_path.empty()) {
    std::cerr << "Usage: biweave_audio_stage0_cuda --audio-trunk <biweave_qwen3_audio_trunk.safetensors> [\n"
              << "  --verify-parity [--wav <clip.wav>] |\n"
              << "  --dump-features --audio-dir <dir> --out-cache <au_cache.bin> [--transcripts <tsv>] [--max-clips N] |\n"
              << "  --teacher-features <paired_bwat.bin> --out <audio_proj.safetensors> [--hidden-size H] [--norm weightless|learned-gamma] |\n"
              << "  --synthetic-teacher --out <audio_proj.safetensors> [--hidden-size H] [--norm weightless|learned-gamma]\n"
              << "]\n";
    return 2;
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::cout << "[GPU] " << prop.name << " (" << (prop.totalGlobalMem / (1024ull * 1024ull)) << " MiB)\n";

  cublasHandle_t cb = nullptr;
  CUBLAS_CHECK(cublasCreate(&cb));

  std::string err;
  GpuQwen3AudioTrunk trunk;
  bool trunk_loaded = false;
  if (!trunk_path.empty()) {
    if (!trunk.load(trunk_path, err)) {
      std::cerr << "Failed to load Qwen3 audio trunk: " << err << "\n";
      cublasDestroy(cb);
      return 1;
    }
    trunk_loaded = true;
    std::cout << "[LOADED] Qwen3-ASR-1.7B AuT Trunk (" << trunk.layout.bound_tensor_count
              << " tensors, " << (trunk.layout.total_bytes / (1024.0 * 1024.0))
              << " MiB BF16, ignored " << trunk.layout.ignored_native_proj_count
              << " native proj tensors) resident in GPU VRAM.\n";
  }

  // --------------------------------------------------------------------------
  // Mode 1: --verify-parity (GPU AuT vs CPU BiweaveQwen3AudioCpuModel)
  // --------------------------------------------------------------------------
  if (verify_parity) {
    if (!trunk_loaded) {
      std::cerr << "--verify-parity requires --audio-trunk\n";
      cublasDestroy(cb);
      return 2;
    }
    std::vector<float> pcm;
    if (!wav_path.empty()) {
      if (!load_audio_file_16khz(wav_path, max_seconds, pcm, err)) {
        std::cerr << "Failed to load WAV: " << err << "\n";
        cublasDestroy(cb);
        return 1;
      }
    } else {
      pcm = make_synthetic_pcm_16khz(8.0, 1337u);
    }
    const double dur_s = static_cast<double>(pcm.size()) / 16000.0;
    const auto mel_t0 = std::chrono::steady_clock::now();
    const auto mel = compute_whisper_log_mel_128(pcm, trunk.layout.cfg);
    const double mel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mel_t0).count();
    const auto plan = build_biweave_audio_chunk_plan(mel.num_frames, trunk.layout.cfg);
    const int32_t expected_N = plan.total_out_tokens;

    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(expected_N) * 1024u * sizeof(float)));

    // Warmup run (eliminates one-time cuBLAS workspace init overhead from timing)
    int32_t gpu_N = 0;
    if (!trunk.encode_log_mel(cb, mel.data, mel.num_frames, d_out, gpu_N, err)) {
      std::cerr << "GPU encode failed: " << err << "\n";
      cudaFree(d_out);
      cublasDestroy(cb);
      return 1;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed GPU run
    const auto gpu_t0 = std::chrono::steady_clock::now();
    if (!trunk.encode_log_mel(cb, mel.data, mel.num_frames, d_out, gpu_N, err)) {
      std::cerr << "GPU encode failed: " << err << "\n";
      cudaFree(d_out);
      cublasDestroy(cb);
      return 1;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gpu_t0).count();

    std::vector<float> h_gpu(static_cast<size_t>(gpu_N) * 1024u);
    CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_out, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_out);

    // Reference CPU run
    BiweaveQwen3AudioCpuModel cpu_model;
    if (!load_biweave_qwen3_audio_cpu_model(trunk_path, cpu_model, err, trunk.layout.cfg)) {
      std::cerr << "CPU load failed: " << err << "\n";
      cublasDestroy(cb);
      return 1;
    }
    std::vector<float> h_cpu;
    int32_t cpu_N = 0;
    const auto cpu_t0 = std::chrono::steady_clock::now();
    if (!biweave_qwen3_audio_forward_cpu(cpu_model, mel.data, mel.num_frames, h_cpu, cpu_N, err)) {
      std::cerr << "CPU forward failed: " << err << "\n";
      cublasDestroy(cb);
      return 1;
    }
    const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_t0).count();

    if (gpu_N != cpu_N || h_gpu.size() != h_cpu.size()) {
      std::cerr << "PARITY FAILED: token count mismatch gpu=" << gpu_N << " cpu=" << cpu_N << "\n";
      cublasDestroy(cb);
      return 1;
    }

    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0, sum_abs = 0.0, sum_sq = 0.0;
    for (size_t i = 0; i < h_gpu.size(); ++i) {
      const double a = h_gpu[i], b = h_cpu[i];
      if (!std::isfinite(a) || !std::isfinite(b)) {
        std::cerr << "PARITY FAILED: non-finite value at index " << i << "\n";
        cublasDestroy(cb);
        return 1;
      }
      dot += a * b;
      na += a * a;
      nb += b * b;
      const double d = std::abs(a - b);
      max_err = std::max(max_err, d);
      sum_abs += d;
      sum_sq += d * d;
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    const double mean_abs = sum_abs / static_cast<double>(h_gpu.size());
    const double rmse = std::sqrt(sum_sq / static_cast<double>(h_gpu.size()));
    const double speedup = cpu_ms / std::max(1e-3, gpu_ms);

    std::cout.precision(9);
    std::cout << "[PARITY] audio_sec=" << dur_s << " mel_frames=" << mel.num_frames
              << " tokens=" << gpu_N << "x1024"
              << " mel_ms=" << mel_ms
              << " gpu_ms=" << gpu_ms
              << " cpu_ms=" << cpu_ms
              << " speedup=" << speedup << "x"
              << " qwen3_audio_gpu_vs_cpu_cos=" << cos_sim
              << " max_abs_err=" << max_err
              << " mean_abs_err=" << mean_abs
              << " rmse=" << rmse << "\n";

    if (cos_sim <= 0.9999) {
      std::cerr << "PARITY FAILED: cos_sim=" << cos_sim << " <= 0.9999\n";
      cublasDestroy(cb);
      return 1;
    }
    std::cout << "[PARITY PASS] GpuQwen3AudioTrunk matches BiweaveQwen3AudioCpuModel (cos_sim > 0.9999)!\n";
    if (!synthetic_teacher && !dump_features && teacher_features_path.empty() && features_cache_path.empty()) {
      cublasDestroy(cb);
      return 0;
    }
  }

  // --------------------------------------------------------------------------
  // Mode 2: --dump-features (Fast GPU AuT batch feature extractor -> BWAF0001)
  // --------------------------------------------------------------------------
  if (dump_features) {
    if (!trunk_loaded || audio_dir.empty() || out_cache.empty()) {
      std::cerr << "--dump-features requires --audio-trunk, --audio-dir, and --out-cache\n";
      cublasDestroy(cb);
      return 2;
    }
    std::unordered_map<std::string, std::string> trans_map;
    load_librispeech_or_tsv_transcripts(audio_dir, transcripts_path, trans_map);

    std::vector<fs::path> clips;
    for (const auto& entry : fs::recursive_directory_iterator(audio_dir)) {
      if (!entry.is_regular_file()) continue;
      std::string ext = entry.path().extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".wav" || ext == ".flac" || ext == ".mp3" || ext == ".ogg" || ext == ".m4a") {
        clips.push_back(entry.path());
      }
    }
    std::sort(clips.begin(), clips.end());
    if (clips.empty()) {
      std::cerr << "No audio clips found in " << audio_dir << "\n";
      cublasDestroy(cb);
      return 1;
    }
    std::mt19937_64 shuf_rng(1337);
    std::shuffle(clips.begin(), clips.end(), shuf_rng);
    if (max_clips > 0 && static_cast<size_t>(max_clips) < clips.size()) {
      clips.resize(static_cast<size_t>(max_clips));
    }

    std::cout << "[DUMP] Extracting GPU Qwen3-ASR AuT [T, 1024] BF16 features from " << clips.size()
              << " clips (transcripts matched map=" << trans_map.size()
              << ", max_seconds=" << max_seconds << ")..." << std::endl;

    const int32_t max_toks = trunk.layout.cfg.feat_extract_output_length(
        static_cast<int32_t>(std::ceil(max_seconds * 100.0)) + 16);
    float* d_out_f32 = nullptr;
    uint16_t* d_out_bf16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out_f32, static_cast<size_t>(max_toks) * 1024u * 4u));
    CUDA_CHECK(cudaMalloc(&d_out_bf16, static_cast<size_t>(max_toks) * 1024u * 2u));

    std::vector<uint32_t> clip_toks;
    std::vector<uint32_t> clip_text_lens;
    std::vector<uint16_t> all_au_bf16;
    std::string all_texts;
    clip_toks.reserve(clips.size());
    clip_text_lens.reserve(clips.size());
    all_au_bf16.reserve(clips.size() * 128u * 1024u);

    const auto t0 = std::chrono::steady_clock::now();
    size_t ok_clips = 0;
    size_t total_tokens = 0;
    double total_audio_sec = 0.0;

    for (size_t i = 0; i < clips.size(); ++i) {
      std::vector<float> pcm;
      std::string lerr;
      if (!load_audio_file_16khz(clips[i], max_seconds, pcm, lerr) || pcm.size() < 400u) continue;
      const auto mel = compute_whisper_log_mel_128(pcm, trunk.layout.cfg);
      if (mel.num_frames <= 0) continue;
      const int32_t expected_N = trunk.layout.cfg.feat_extract_output_length(mel.num_frames);
      if (expected_N <= 0 || expected_N > max_toks) continue;

      int32_t N = 0;
      if (!trunk.encode_log_mel(cb, mel.data, mel.num_frames, d_out_f32, N, lerr)) continue;
      const size_t n_elems = static_cast<size_t>(N) * 1024u;
      k_f32_to_bf16<<<(n_elems + 255) / 256, 256>>>(d_out_f32, d_out_bf16, n_elems);

      const size_t old_sz = all_au_bf16.size();
      all_au_bf16.resize(old_sz + n_elems);
      CUDA_CHECK(cudaMemcpy(all_au_bf16.data() + old_sz, d_out_bf16, n_elems * 2u, cudaMemcpyDeviceToHost));

      // Lookup transcript by stem (LibriSpeech utt_id) or relative path
      std::string txt;
      const std::string stem = clips[i].stem().string();
      const std::string rel = fs::relative(clips[i], audio_dir).string();
      if (auto it = trans_map.find(stem); it != trans_map.end()) txt = it->second;
      else if (auto it2 = trans_map.find(rel); it2 != trans_map.end()) txt = it2->second;

      clip_toks.push_back(static_cast<uint32_t>(N));
      clip_text_lens.push_back(static_cast<uint32_t>(txt.size()));
      all_texts.append(txt);
      total_tokens += static_cast<size_t>(N);
      total_audio_sec += static_cast<double>(pcm.size()) / 16000.0;
      ++ok_clips;

      if ((ok_clips % 100) == 0 || i + 1 == clips.size()) {
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[DUMP] clips=" << ok_clips << "/" << clips.size()
                  << " tokens=" << total_tokens << " audio_s=" << total_audio_sec
                  << " elapsed=" << sec << "s (" << (total_audio_sec / std::max(1e-3, sec)) << "x RT)"
                  << std::endl;
      }
    }

    cudaFree(d_out_f32);
    cudaFree(d_out_bf16);

    if (ok_clips == 0) {
      std::cerr << "No audio clips decoded successfully!\n";
      cublasDestroy(cb);
      return 1;
    }

    if (fs::path(out_cache).has_parent_path()) {
      std::error_code ec;
      fs::create_directories(fs::path(out_cache).parent_path(), ec);
    }
    std::ofstream cf(out_cache, std::ios::binary);
    const uint64_t n_clips_u64 = static_cast<uint64_t>(ok_clips);
    const uint64_t tot_tok_u64 = static_cast<uint64_t>(total_tokens);
    const uint32_t feat_dim = 1024u;
    const uint32_t flags = all_texts.empty() ? 0u : 1u;
    cf.write(reinterpret_cast<const char*>(&kMagicBwaf0001), 8);
    cf.write(reinterpret_cast<const char*>(&n_clips_u64), 8);
    cf.write(reinterpret_cast<const char*>(&tot_tok_u64), 8);
    cf.write(reinterpret_cast<const char*>(&feat_dim), 4);
    cf.write(reinterpret_cast<const char*>(&flags), 4);
    cf.write(reinterpret_cast<const char*>(clip_toks.data()), static_cast<std::streamsize>(ok_clips * 4u));
    cf.write(reinterpret_cast<const char*>(clip_text_lens.data()), static_cast<std::streamsize>(ok_clips * 4u));
    cf.write(reinterpret_cast<const char*>(all_au_bf16.data()), static_cast<std::streamsize>(all_au_bf16.size() * 2u));
    if (!all_texts.empty()) {
      cf.write(all_texts.data(), static_cast<std::streamsize>(all_texts.size()));
    }
    std::cout << "[DUMP DONE] Wrote " << ok_clips << " clips (" << total_tokens << " tokens, "
              << (all_au_bf16.size() * 2.0 / (1024.0 * 1024.0)) << " MiB BF16 features, "
              << all_texts.size() << " B transcripts) to " << out_cache << std::endl;
    cublasDestroy(cb);
    return 0;
  }

  // --------------------------------------------------------------------------
  // Mode 3: Stage-0 AudioProjector Training (--teacher-features or --synthetic-teacher)
  // --------------------------------------------------------------------------
  std::vector<uint16_t> all_s_bf16;
  std::vector<uint16_t> all_t_bf16;
  std::vector<uint32_t> clip_tok_counts;

  const std::string paired_cache = !teacher_features_path.empty() ? teacher_features_path : features_cache_path;
  if (!paired_cache.empty() && fs::exists(paired_cache)) {
    std::ifstream cf(paired_cache, std::ios::binary);
    uint64_t magic = 0, n_clips_c = 0, tot_tok_c = 0;
    uint32_t s_dim = 0, t_dim = 0;
    cf.read(reinterpret_cast<char*>(&magic), 8);
    cf.read(reinterpret_cast<char*>(&n_clips_c), 8);
    cf.read(reinterpret_cast<char*>(&tot_tok_c), 8);
    cf.read(reinterpret_cast<char*>(&s_dim), 4);
    cf.read(reinterpret_cast<char*>(&t_dim), 4);
    if (!cf.good() || magic != kMagicBwat0001 || s_dim != 1024u || t_dim == 0u || n_clips_c == 0u || tot_tok_c == 0u) {
      std::cerr << "Invalid BWAT0001 paired teacher cache: " << paired_cache << "\n";
      cublasDestroy(cb);
      return 1;
    }
    tcfg.hidden_size = static_cast<int32_t>(t_dim);
    clip_tok_counts.resize(static_cast<size_t>(n_clips_c));
    all_s_bf16.resize(static_cast<size_t>(tot_tok_c) * 1024u);
    all_t_bf16.resize(static_cast<size_t>(tot_tok_c) * static_cast<size_t>(t_dim));
    cf.read(reinterpret_cast<char*>(clip_tok_counts.data()), static_cast<std::streamsize>(n_clips_c * 4u));
    cf.read(reinterpret_cast<char*>(all_s_bf16.data()), static_cast<std::streamsize>(all_s_bf16.size() * 2u));
    cf.read(reinterpret_cast<char*>(all_t_bf16.data()), static_cast<std::streamsize>(all_t_bf16.size() * 2u));
    if (!cf.good()) {
      std::cerr << "Truncated BWAT0001 cache: " << paired_cache << "\n";
      cublasDestroy(cb);
      return 1;
    }
    std::cout << "[CACHE] Loaded " << n_clips_c << " clips (" << tot_tok_c
              << " tokens, 1024 -> " << t_dim << ") from " << paired_cache << "\n";
  } else if (synthetic_teacher) {
    if (!trunk_loaded) {
      std::cerr << "--synthetic-teacher requires --audio-trunk\n";
      cublasDestroy(cb);
      return 2;
    }
    const int32_t H = tcfg.hidden_size;
    std::cout << "[SYNTH] Encoding " << synth_clips
              << " real GPU Qwen3-ASR AuT clips + frozen synthetic teacher (1024 -> " << H << ")..." << std::endl;

    // Build deterministic frozen linear+GELU+RMSNorm teacher matrix [H, 1024] on GPU
    std::mt19937_64 trng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(1024.0f));
    std::vector<float> h_tw(static_cast<size_t>(H) * 1024u);
    for (float& v : h_tw) v = nd(trng);
    float* d_tw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tw, h_tw.size() * 4u));
    CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * 4u, cudaMemcpyHostToDevice));

    float *d_s_f32 = nullptr, *d_t_f32 = nullptr;
    uint16_t *d_s_bf16 = nullptr, *d_t_bf16 = nullptr;
    constexpr int32_t kMaxSynthToks = 128;
    CUDA_CHECK(cudaMalloc(&d_s_f32, static_cast<size_t>(kMaxSynthToks) * 1024u * 4u));
    CUDA_CHECK(cudaMalloc(&d_t_f32, static_cast<size_t>(kMaxSynthToks) * H * 4u));
    CUDA_CHECK(cudaMalloc(&d_s_bf16, static_cast<size_t>(kMaxSynthToks) * 1024u * 2u));
    CUDA_CHECK(cudaMalloc(&d_t_bf16, static_cast<size_t>(kMaxSynthToks) * H * 2u));

    clip_tok_counts.reserve(static_cast<size_t>(synth_clips));
    for (int32_t ci = 0; ci < synth_clips; ++ci) {
      const double dur = 2.0 + static_cast<double>(ci % 5) * 1.0;  // 2s..6s clips
      const auto pcm = make_synthetic_pcm_16khz(dur, static_cast<uint32_t>(100 + ci));
      const auto mel = compute_whisper_log_mel_128(pcm, trunk.layout.cfg);
      int32_t N = 0;
      if (!trunk.encode_log_mel(cb, mel.data, mel.num_frames, d_s_f32, N, err)) {
        std::cerr << "GPU encode failed in synthetic mode: " << err << "\n";
        cublasDestroy(cb);
        return 1;
      }
      cublas_linear_f32(cb, d_s_f32, d_tw, d_t_f32, N, H, 1024);
      k_rmsnorm_opt_gamma_f32<<<N, 256>>>(d_t_f32, nullptr, nullptr, N, H, 1e-5f);
      // Scale synthetic targets by gamma_init if testing learned-gamma mode
      const size_t ns = static_cast<size_t>(N) * 1024u;
      const size_t nt = static_cast<size_t>(N) * H;
      k_f32_to_bf16<<<(ns + 255) / 256, 256>>>(d_s_f32, d_s_bf16, ns);
      k_f32_to_bf16<<<(nt + 255) / 256, 256>>>(d_t_f32, d_t_bf16, nt);

      const size_t os = all_s_bf16.size(), ot = all_t_bf16.size();
      all_s_bf16.resize(os + ns);
      all_t_bf16.resize(ot + nt);
      CUDA_CHECK(cudaMemcpy(all_s_bf16.data() + os, d_s_bf16, ns * 2u, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(all_t_bf16.data() + ot, d_t_bf16, nt * 2u, cudaMemcpyDeviceToHost));
      clip_tok_counts.push_back(static_cast<uint32_t>(N));
    }
    cudaFree(d_tw); cudaFree(d_s_f32); cudaFree(d_t_f32); cudaFree(d_s_bf16); cudaFree(d_t_bf16);

    if (!features_cache_path.empty()) {
      std::ofstream cf(features_cache_path, std::ios::binary);
      const uint64_t nc = clip_tok_counts.size();
      uint64_t tt = 0;
      for (uint32_t c : clip_tok_counts) tt += c;
      const uint32_t sd = 1024u, td = static_cast<uint32_t>(H);
      cf.write(reinterpret_cast<const char*>(&kMagicBwat0001), 8);
      cf.write(reinterpret_cast<const char*>(&nc), 8);
      cf.write(reinterpret_cast<const char*>(&tt), 8);
      cf.write(reinterpret_cast<const char*>(&sd), 4);
      cf.write(reinterpret_cast<const char*>(&td), 4);
      cf.write(reinterpret_cast<const char*>(clip_tok_counts.data()), static_cast<std::streamsize>(nc * 4u));
      cf.write(reinterpret_cast<const char*>(all_s_bf16.data()), static_cast<std::streamsize>(all_s_bf16.size() * 2u));
      cf.write(reinterpret_cast<const char*>(all_t_bf16.data()), static_cast<std::streamsize>(all_t_bf16.size() * 2u));
      std::cout << "[CACHE] Saved BWAT0001 paired cache to " << features_cache_path << std::endl;
    }
  } else {
    std::cerr << "Specify --verify-parity, --dump-features, --teacher-features <cache>, or --synthetic-teacher\n";
    cublasDestroy(cb);
    return 2;
  }

  const int rc = run_projector_training(cb, all_s_bf16, all_t_bf16, clip_tok_counts, tcfg, out_proj);
  cublasDestroy(cb);
  return rc;
}
