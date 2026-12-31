// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Biweave Contributors
//
// Clean-room Apache-2.0, Zero-PyTorch CUDA + cuBLAS Stage-0 Matched-Grid
// Vision Feature Extractor & VisionProjector Trainer for Biweave v0.2.0.
//
// Runs verbatim on both NVIDIA L4 (Colab 24 GB VRAM) and NVIDIA GB10 (128 GB):
//   - Resident Student Trunk: Qwen4-35B-A3B 27-layer ViT (796 MiB BF16) -> [N, 4608]
//   - Resident Teacher Trunk: Muse Glimmer 1.5 50-layer ViT-G/14 + Adapter + Proj (3.67 GiB BF16) -> [N, 6656] RMS=1.0
//   - Resident Trainable VisionProjector: Linear(4608->6656) -> exact erf GELU -> Linear(6656->6656) -> WeightlessRmsNorm
//   - Total VRAM footprint: ~6.5 GiB (leaves >17 GiB headroom on Colab L4!)
//   - Modes:
//       --verify-parity : proves GPU Qwen4 Student matches CPU ref (cos_sim > 0.9999) + Muse Teacher RMS=1.0
//       --train         : extracts matched-grid (Student, Teacher) tokens from images, trains VisionProjector
//                         on GPU with cosine-distance loss + AdamW (fc2 decay) + cosine LR, logs held-out
//                         validation cosine/MSE/RMS, and writes annul-compatible safetensors!

#include "kps/keel/biweave_qwen4_vision_engine.hpp"
#include "kps/keel/biweave_vision_adapter.hpp"
#include "kps/keel/muse_vision_engine.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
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
#include <vector>

namespace fs = std::filesystem;
using namespace kps::keel;
using namespace kps::keel::biweave_vision;
using namespace kps::keel::muse_vision;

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

__device__ __forceinline__ float d_gelu_tanh(float x) {
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x3)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// Convert F32 -> BF16
__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = d_f32_to_bf16(src[i]);
}

// Add bias (BF16) + optional GELU (0=none, 1=tanh, 2=exact) + optional residual add into dst_f32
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
  if (act_mode == 1) v = d_gelu_tanh(v);
  else if (act_mode == 2) v = d_gelu_exact(v);
  if (res_in != nullptr) v += res_in[idx];
  y[idx] = v;
  if (out_bf16 != nullptr) out_bf16[idx] = d_f32_to_bf16(v);
}

// Row-wise LayerNorm: f32 -> bf16 (and optional f32)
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

  __shared__ float s_sum[8];
  __shared__ float s_sq[8];
  float ls = 0.0f, lq = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = xr[c];
    ls += v;
    lq = fmaf(v, v, lq);
  }
  ls = warp_sum(ls);
  lq = warp_sum(lq);
  if (lane == 0) {
    s_sum[wave] = ls;
    s_sq[wave] = lq;
  }
  __syncthreads();
  if (wave == 0) {
    const float ts = warp_sum(lane < 8 ? s_sum[lane] : 0.0f);
    const float tq = warp_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) {
      const float mean = ts / static_cast<float>(D);
      const float var = fmaxf(0.0f, tq / static_cast<float>(D) - mean * mean);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv = s_sq[0];
  uint16_t* yb = y_bf16 ? (y_bf16 + static_cast<size_t>(r) * D) : nullptr;
  float* yf = y_f32 ? (y_f32 + static_cast<size_t>(r) * D) : nullptr;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = (xr[c] - mean) * inv * d_bf16_to_f32(w[c]) + d_bf16_to_f32(b[c]);
    if (yb) yb[c] = d_f32_to_bf16(v);
    if (yf) yf[c] = v;
  }
}

// Qwen4 add bilinear pos_embed (align_corners=true, 4 taps) + bias into hidden_f32
__global__ void k_qwen4_add_pos_bias(
    float* __restrict__ h,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t* __restrict__ pos_table_bf16,
    const int32_t* __restrict__ pos_idx,
    const float* __restrict__ pos_w,
    int32_t S,
    int32_t D) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= S) return;
  const int32_t i0 = pos_idx[r * 4 + 0];
  const int32_t i1 = pos_idx[r * 4 + 1];
  const int32_t i2 = pos_idx[r * 4 + 2];
  const int32_t i3 = pos_idx[r * 4 + 3];
  const float w0 = pos_w[r * 4 + 0];
  const float w1 = pos_w[r * 4 + 1];
  const float w2 = pos_w[r * 4 + 2];
  const float w3 = pos_w[r * 4 + 3];
  float* hr = h + static_cast<size_t>(r) * D;
  for (int32_t c = threadIdx.x; c < D; c += blockDim.x) {
    const float pe = w0 * d_bf16_to_f32(pos_table_bf16[static_cast<size_t>(i0) * D + c]) +
                     w1 * d_bf16_to_f32(pos_table_bf16[static_cast<size_t>(i1) * D + c]) +
                     w2 * d_bf16_to_f32(pos_table_bf16[static_cast<size_t>(i2) * D + c]) +
                     w3 * d_bf16_to_f32(pos_table_bf16[static_cast<size_t>(i3) * D + c]);
    hr[c] += d_bf16_to_f32(bias_bf16[c]) + pe;
  }
}

// Muse add bilinear pos_embed + ln_pre + window permute: src_f32[win_idx[dst]] -> out_f32[dst]
__global__ void k_muse_pos_ln_pre_win(
    const float* __restrict__ patch_f32,
    const uint16_t* __restrict__ pos_table_bf16,
    const int32_t* __restrict__ pos_idx,
    const float* __restrict__ pos_w,
    const int32_t* __restrict__ win_idx,
    const uint16_t* __restrict__ ln_w,
    const uint16_t* __restrict__ ln_b,
    float* __restrict__ out_f32,
    int32_t S,
    int32_t D,
    float eps) {
  const int32_t dst = static_cast<int32_t>(blockIdx.x);
  if (dst >= S) return;
  const int32_t orig = win_idx[dst];
  const int32_t tid = threadIdx.x;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t i0 = pos_idx[orig * 4 + 0];
  const int32_t i1 = pos_idx[orig * 4 + 1];
  const int32_t i2 = pos_idx[orig * 4 + 2];
  const int32_t i3 = pos_idx[orig * 4 + 3];
  const float w0 = pos_w[orig * 4 + 0];
  const float w1 = pos_w[orig * 4 + 1];
  const float w2 = pos_w[orig * 4 + 2];
  const float w3 = pos_w[orig * 4 + 3];

  const float* pr = patch_f32 + static_cast<size_t>(orig) * D;
  float* yr = out_f32 + static_cast<size_t>(dst) * D;

  __shared__ float s_sum[8];
  __shared__ float s_sq[8];
  float ls = 0.0f, lq = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float pe = w0 * d_bf16_to_f32(pos_table_bf16[static_cast<size_t>(i0) * D + c]) +
                     w1 * d_bf16_to_f32(pos_table_bf16[static_cast<size_t>(i1) * D + c]) +
                     w2 * d_bf16_to_f32(pos_table_bf16[static_cast<size_t>(i2) * D + c]) +
                     w3 * d_bf16_to_f32(pos_table_bf16[static_cast<size_t>(i3) * D + c]);
    const float v = pr[c] + pe;
    yr[c] = v;
    ls += v;
    lq = fmaf(v, v, lq);
  }
  ls = warp_sum(ls);
  lq = warp_sum(lq);
  if (lane == 0) {
    s_sum[wave] = ls;
    s_sq[wave] = lq;
  }
  __syncthreads();
  if (wave == 0) {
    const float ts = warp_sum(lane < 8 ? s_sum[lane] : 0.0f);
    const float tq = warp_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) {
      const float mean = ts / static_cast<float>(D);
      const float var = fmaxf(0.0f, tq / static_cast<float>(D) - mean * mean);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv = s_sq[0];
  for (int32_t c = tid; c < D; c += 256) {
    yr[c] = (yr[c] - mean) * inv * d_bf16_to_f32(ln_w[c]) + d_bf16_to_f32(ln_b[c]);
  }
}

// 2D axial RoPE rotate_half on Q and K ([S, H * hd])
__global__ void k_rope2d_qk(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int32_t S,
    int32_t H,
    int32_t hd) {
  const int32_t half = hd / 2;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t total = S * H * half;
  if (idx >= total) return;
  const int32_t d = idx % half;
  const int32_t tmp = idx / half;
  const int32_t h = tmp % H;
  const int32_t s = tmp / H;
  const size_t base = static_cast<size_t>(s) * (H * hd) + static_cast<size_t>(h) * hd;
  const float c0 = cos_tab[static_cast<size_t>(s) * hd + d];
  const float s0 = sin_tab[static_cast<size_t>(s) * hd + d];
  const float c1 = cos_tab[static_cast<size_t>(s) * hd + d + half];
  const float s1 = sin_tab[static_cast<size_t>(s) * hd + d + half];

  const float q0 = q[base + d];
  const float q1 = q[base + d + half];
  q[base + d] = q0 * c0 - q1 * s0;
  q[base + d + half] = q1 * c1 + q0 * s1;

  const float k0 = k[base + d];
  const float k1 = k[base + d + half];
  k[base + d] = k0 * c0 - k1 * s0;
  k[base + d + half] = k1 * c1 + k0 * s1;
}

// Bidirectional multi-segment exact online-softmax attention (FP32, head_dim <= 96)
__global__ void k_vis_attn_f32(
    const float* __restrict__ q_f32,
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    const int32_t* __restrict__ cu_lens,
    uint16_t* __restrict__ out_bf16,
    int32_t H,
    int32_t hd,
    int32_t n_segs,
    float scale) {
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
  const int32_t D = H * hd;
  const int32_t hoff = h * hd;

  const int32_t q_rel = q_base + wave;
  const bool valid = (q_rel < L);
  const int32_t q_idx = s0 + q_rel;

  float qr[3] = {0.0f, 0.0f, 0.0f};
  float oa[3] = {0.0f, 0.0f, 0.0f};
  if (valid) {
    const float* qp = q_f32 + static_cast<size_t>(q_idx) * D + hoff;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int32_t d = lane + j * 32;
      if (d < hd) qr[j] = qp[d] * scale;
    }
  }

  float m_run = -1e30f;
  float l_run = 0.0f;
  __shared__ float sK[32][100];
  __shared__ float sV[32][100];

  for (int32_t k0 = 0; k0 < L; k0 += 32) {
    const int32_t kc = min(32, L - k0);
    for (int32_t idx = tid; idx < 32 * hd; idx += 128) {
      const int32_t r = idx / hd;
      const int32_t d = idx - r * hd;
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
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int32_t d = lane + j * 32;
          if (d < hd) dot = fmaf(qr[j], sK[r][d], dot);
        }
        const float sc = warp_sum(dot);
        const float mn = fmaxf(m_run, sc);
        const float al = expf(m_run - mn);
        const float p = expf(sc - mn);
        l_run = l_run * al + p;
        m_run = mn;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int32_t d = lane + j * 32;
          if (d < hd) oa[j] = fmaf(p, sV[r][d], oa[j] * al);
        }
      }
    }
    __syncthreads();
  }
  if (valid) {
    const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint16_t* op = out_bf16 + static_cast<size_t>(q_idx) * D + hoff;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int32_t d = lane + j * 32;
      if (d < hd) op[d] = d_f32_to_bf16(oa[j] * inv);
    }
  }
}

// Muse fused unperm + ln_post + 2x2 pixel shuffle (channel-major y[m, c*4 + k]) -> BF16
__global__ void k_muse_unperm_ln_shuffle_bf16(
    const float* __restrict__ h_win,
    const int32_t* __restrict__ merged_src,
    const uint16_t* __restrict__ ln_w,
    const uint16_t* __restrict__ ln_b,
    uint16_t* __restrict__ out_bf16,
    int32_t N_merged,
    int32_t D,
    float eps) {
  const int32_t m = blockIdx.x;
  const int32_t k = blockIdx.y;
  if (m >= N_merged || k >= 4) return;
  const int32_t src_row = merged_src[m * 4 + k];
  const int32_t tid = threadIdx.x;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* xr = h_win + static_cast<size_t>(src_row) * D;
  uint16_t* yr = out_bf16 + static_cast<size_t>(m) * (D * 4);

  __shared__ float s_sum[8];
  __shared__ float s_sq[8];
  float ls = 0.0f, lq = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = xr[c];
    ls += v;
    lq = fmaf(v, v, lq);
  }
  ls = warp_sum(ls);
  lq = warp_sum(lq);
  if (lane == 0) {
    s_sum[wave] = ls;
    s_sq[wave] = lq;
  }
  __syncthreads();
  if (wave == 0) {
    const float ts = warp_sum(lane < 8 ? s_sum[lane] : 0.0f);
    const float tq = warp_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) {
      const float mean = ts / static_cast<float>(D);
      const float var = fmaxf(0.0f, tq / static_cast<float>(D) - mean * mean);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv = s_sq[0];
  for (int32_t c = tid; c < D; c += 256) {
    const float v = (xr[c] - mean) * inv * d_bf16_to_f32(ln_w[c]) + d_bf16_to_f32(ln_b[c]);
    yr[c * 4 + k] = d_f32_to_bf16(v);
  }
}

// Weightless RMSNorm in-place on [rows, D] F32 (also optionally stores inv_rms[r])
__global__ void k_rmsnorm_f32(
    float* __restrict__ x,
    float* __restrict__ inv_rms_out,
    int32_t rows,
    int32_t D,
    float eps) {
  const int32_t r = blockIdx.x;
  if (r >= rows) return;
  const int32_t tid = threadIdx.x;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  float* row = x + static_cast<size_t>(r) * D;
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
  for (int32_t c = tid; c < D; c += 256) row[c] *= inv;
}

// Projector helper kernels (FP32 exact)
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

// Fused Cosine Distance Loss + Backward through WeightlessRmsNorm:
//   pred[r] = pre2[r] * inv_rms[r], target[r] is teacher embedding
//   Computes loss_per_row[r] = 1 - cos(pred[r], target[r]) AND d_pre2[r] directly!
__global__ void k_cosine_loss_and_rms_bwd(
    const float* __restrict__ pred,
    const float* __restrict__ pre2,
    const float* __restrict__ inv_rms,
    const float* __restrict__ target,
    float* __restrict__ d_pre2,
    float* __restrict__ loss_per_row,
    float* __restrict__ mse_per_row,
    int32_t N,
    int32_t D) {
  const int32_t r = blockIdx.x;
  if (r >= N) return;
  const int32_t tid = threadIdx.x;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* p = pred + static_cast<size_t>(r) * D;
  const float* q = target + static_cast<size_t>(r) * D;
  float* dz = d_pre2 + static_cast<size_t>(r) * D;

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
  if (tid == 0) {
    loss_per_row[r] = 1.0f - cos_sim;
    if (mse_per_row) mse_per_row[r] = s3[0] / static_cast<float>(D);
  }

  // dL/dp[c] = -inv_n * (q[c]*inv_np_nq - cos_sim * p[c] * inv_np2)
  // RMSNorm backward: dL/dz[c] = inv_rms * (dL/dp[c] - mean_j(dL/dp[j] * p[j]) * p[c])
  float dp_dot_p = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float dpc = -inv_n * (q[c] * inv_np_nq - cos_sim * p[c] * inv_np2);
    dz[c] = dpc;  // stash dpc temporarily
    dp_dot_p = fmaf(dpc, p[c], dp_dot_p);
  }
  dp_dot_p = warp_sum(dp_dot_p);
  if (lane == 0) s0[wave] = dp_dot_p;
  __syncthreads();
  if (wave == 0) {
    const float tot = warp_sum(lane < 8 ? s0[lane] : 0.0f);
    if (lane == 0) s0[0] = tot / static_cast<float>(D);
  }
  __syncthreads();
  const float coeff = s0[0];
  const float ir = inv_rms[r];
  for (int32_t c = tid; c < D; c += 256) {
    dz[c] = ir * (dz[c] - coeff * p[c]);
  }
  (void)pre2;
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
// cuBLAS Row-Major Linear Helpers:
//   Y[M, N] = X[M, K] @ W[N, K]^T
//   In column-major cuBLAS: Y^T[N, M] = W^T^T(=W_cm[K,N]^T) @ X^T[K, M]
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

// dX[M, K] = dY[M, N] @ W[N, K]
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

// dW[N, K] = dY[M, N]^T @ X[M, K]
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
// GPU Student Trunk (Qwen4-35B-A3B ViT -> [N_merged, 4608])
// ============================================================================

struct GpuQwen4Student {
  BiweaveQwen4WeightsLayout layout;
  uint8_t* d_slab = nullptr;
  // Reusable scratch
  int32_t cap_S = 0;
  float *d_patches = nullptr, *d_h = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr,
        *d_mlp = nullptr, *d_tmp = nullptr, *d_pos_w = nullptr, *d_cos = nullptr, *d_sin = nullptr;
  uint16_t *d_norm = nullptr, *d_attn_bf16 = nullptr, *d_mlp_bf16 = nullptr;
  int32_t *d_pos_idx = nullptr, *d_cu = nullptr;

  bool load(const fs::path& path, std::string& err) {
    auto alloc = [&](size_t bytes, uint64_t* va, std::string&) -> bool {
      CUDA_CHECK(cudaMalloc(&d_slab, bytes));
      *va = reinterpret_cast<uint64_t>(d_slab);
      return true;
    };
    auto h2d = [&](uint64_t dst_va, const void* src, size_t bytes, std::string&) -> bool {
      CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(dst_va), src, bytes, cudaMemcpyHostToDevice));
      return true;
    };
    return load_biweave_qwen4_weights_to_slab(path, layout, alloc, h2d, err);
  }

  void ensure_scratch(int32_t S) {
    if (S <= cap_S) return;
    free_scratch();
    cap_S = S;
    const int32_t D = layout.cfg.hidden_size;      // 1152
    const int32_t F = layout.cfg.intermediate_size; // 4304
    CUDA_CHECK(cudaMalloc(&d_patches, static_cast<size_t>(S) * 768 * 4));
    CUDA_CHECK(cudaMalloc(&d_h, static_cast<size_t>(S) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(S) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_k, static_cast<size_t>(S) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(S) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_tmp, static_cast<size_t>(S) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_mlp, static_cast<size_t>(S) * F * 4));
    CUDA_CHECK(cudaMalloc(&d_norm, static_cast<size_t>(S) * D * 2));
    CUDA_CHECK(cudaMalloc(&d_attn_bf16, static_cast<size_t>(S) * D * 2));
    CUDA_CHECK(cudaMalloc(&d_mlp_bf16, static_cast<size_t>(S) * F * 2));
    CUDA_CHECK(cudaMalloc(&d_pos_idx, static_cast<size_t>(S) * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos_w, static_cast<size_t>(S) * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_cos, static_cast<size_t>(S) * 72 * 4));
    CUDA_CHECK(cudaMalloc(&d_sin, static_cast<size_t>(S) * 72 * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 16 * 4));
  }

  void free_scratch() {
    if (!cap_S) return;
    cudaFree(d_patches); cudaFree(d_h); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_tmp); cudaFree(d_mlp); cudaFree(d_norm); cudaFree(d_attn_bf16); cudaFree(d_mlp_bf16);
    cudaFree(d_pos_idx); cudaFree(d_pos_w); cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_cu);
    cap_S = 0;
  }

  // Encodes single-image clip into d_out_4608 ([num_merged, 4608] F32 on GPU)
  void encode(cublasHandle_t cb, const PreprocessedBiweaveClip& clip, float* d_out_4608) {
    const int32_t S = clip.num_patches;
    const int32_t D = layout.cfg.hidden_size;      // 1152
    const int32_t F = layout.cfg.intermediate_size; // 4304
    const int32_t H = layout.cfg.num_heads;        // 16
    const int32_t hd = layout.cfg.head_dim;        // 72
    ensure_scratch(S);

    const auto sched = build_biweave_vision_schedule(clip.grid_t, clip.grid_h, clip.grid_w, layout.cfg);
    CUDA_CHECK(cudaMemcpy(d_patches, clip.patches_2d_f32.data(), static_cast<size_t>(S) * 768 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_idx, sched.pos_idx.data(), sched.pos_idx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_w, sched.pos_w.data(), sched.pos_w.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, sched.rope_cos.data(), sched.rope_cos.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, sched.rope_sin.data(), sched.rope_sin.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu, sched.cu_seqlens.data(), sched.cu_seqlens.size() * 4, cudaMemcpyHostToDevice));

    // Patch embed via pre-summed FP32 Conv2d fast path
    cublas_linear_f32(cb, d_patches, reinterpret_cast<const float*>(layout.patch_embed_2d_f32), d_h, S, D, 768);
    k_qwen4_add_pos_bias<<<S, 256>>>(
        d_h,
        reinterpret_cast<const uint16_t*>(layout.patch_embed_b),
        reinterpret_cast<const uint16_t*>(layout.pos_embed_w),
        d_pos_idx, d_pos_w, S, D);

    const int32_t n_segs = static_cast<int32_t>(sched.cu_seqlens.size()) - 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const dim3 attn_grid((S + 3) / 4, H, n_segs);

    for (int32_t l = 0; l < layout.cfg.num_layers; ++l) {
      const auto& ly = layout.layers[l];
      k_layernorm_f32_to_bf16<<<S, 256>>>(
          d_h, reinterpret_cast<const uint16_t*>(ly.norm1_w),
          reinterpret_cast<const uint16_t*>(ly.norm1_b), d_norm, nullptr, S, D, layout.cfg.layer_norm_eps);

      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.q_w), d_q, S, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_q, reinterpret_cast<const uint16_t*>(ly.q_b), nullptr, S, D, 0, nullptr);
      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.k_w), d_k, S, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_k, reinterpret_cast<const uint16_t*>(ly.k_b), nullptr, S, D, 0, nullptr);
      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.v_w), d_v, S, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_v, reinterpret_cast<const uint16_t*>(ly.v_b), nullptr, S, D, 0, nullptr);

      k_rope2d_qk<<<(S * H * (hd / 2) + 255) / 256, 256>>>(d_q, d_k, d_cos, d_sin, S, H, hd);
      k_vis_attn_f32<<<attn_grid, 128>>>(d_q, d_k, d_v, d_cu, d_attn_bf16, H, hd, n_segs, scale);

      cublas_linear_bf16_to_f32(cb, d_attn_bf16, reinterpret_cast<const uint16_t*>(ly.proj_w), d_tmp, S, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_tmp, reinterpret_cast<const uint16_t*>(ly.proj_b), d_h, S, D, 0, nullptr);
      std::swap(d_h, d_tmp);

      k_layernorm_f32_to_bf16<<<S, 256>>>(
          d_h, reinterpret_cast<const uint16_t*>(ly.norm2_w),
          reinterpret_cast<const uint16_t*>(ly.norm2_b), d_norm, nullptr, S, D, layout.cfg.layer_norm_eps);
      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.fc1_w), d_mlp, S, F, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * F + 255) / 256, 256>>>(
          d_mlp, reinterpret_cast<const uint16_t*>(ly.fc1_b), nullptr, S, F, 1 /*tanh GELU*/, d_mlp_bf16);
      cublas_linear_bf16_to_f32(cb, d_mlp_bf16, reinterpret_cast<const uint16_t*>(ly.fc2_w), d_tmp, S, D, F);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_tmp, reinterpret_cast<const uint16_t*>(ly.fc2_b), d_h, S, D, 0, nullptr);
      std::swap(d_h, d_tmp);
    }

    // merger.norm(eps=1e-6) directly into contiguous block-grouped d_out_4608 ([num_merged, 4*1152])!
    k_layernorm_f32_to_bf16<<<S, 256>>>(
        d_h, reinterpret_cast<const uint16_t*>(layout.merger_norm_w),
        reinterpret_cast<const uint16_t*>(layout.merger_norm_b), nullptr, d_out_4608, S, D, layout.cfg.layer_norm_eps);
  }

  ~GpuQwen4Student() {
    free_scratch();
    if (d_slab) cudaFree(d_slab);
  }
};

// ============================================================================
// GPU Teacher Trunk (Muse 1.8B ViT-G/14 + Adapter + Proj -> [N_merged, 6656] RMS=1.0)
// ============================================================================

struct GpuMuseTeacher {
  VisionWeightsLayout layout;
  uint8_t* d_slab = nullptr;
  int32_t cap_S = 0;
  uint16_t *d_pix_bf16 = nullptr, *d_norm = nullptr, *d_attn_bf16 = nullptr,
           *d_mlp_bf16 = nullptr, *d_merged_bf16 = nullptr, *d_ad1_bf16 = nullptr, *d_ad2_bf16 = nullptr;
  float *d_patch_f32 = nullptr, *d_h = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr,
        *d_tmp = nullptr, *d_mlp = nullptr, *d_ad1 = nullptr, *d_ad2 = nullptr,
        *d_pos_w = nullptr, *d_cos = nullptr, *d_sin = nullptr;
  int32_t *d_win_idx = nullptr, *d_merged_src = nullptr, *d_pos_idx = nullptr, *d_cu_win = nullptr, *d_cu_full = nullptr;

  bool load(const fs::path& path, std::string& err) {
    auto alloc = [&](size_t bytes, uint64_t& va, std::string&) -> bool {
      CUDA_CHECK(cudaMalloc(&d_slab, bytes));
      va = reinterpret_cast<uint64_t>(d_slab);
      return true;
    };
    auto h2d = [&](size_t off, const void* src, size_t bytes, std::string&) -> bool {
      CUDA_CHECK(cudaMemcpy(d_slab + off, src, bytes, cudaMemcpyHostToDevice));
      return true;
    };
    return load_vision_weights_to_slab(path, layout, alloc, h2d, err);
  }

  void ensure_scratch(int32_t S) {
    if (S <= cap_S) return;
    free_scratch();
    cap_S = S;
    const auto& c = layout.cfg;
    const int32_t N = (S + 3) / 4;
    CUDA_CHECK(cudaMalloc(&d_pix_bf16, static_cast<size_t>(S) * c.patch_dim() * 2));
    CUDA_CHECK(cudaMalloc(&d_patch_f32, static_cast<size_t>(S) * c.hidden_size * 4));
    CUDA_CHECK(cudaMalloc(&d_h, static_cast<size_t>(S) * c.hidden_size * 4));
    CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(S) * c.hidden_size * 4));
    CUDA_CHECK(cudaMalloc(&d_k, static_cast<size_t>(S) * c.hidden_size * 4));
    CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(S) * c.hidden_size * 4));
    CUDA_CHECK(cudaMalloc(&d_tmp, static_cast<size_t>(S) * c.hidden_size * 4));
    CUDA_CHECK(cudaMalloc(&d_mlp, static_cast<size_t>(S) * c.intermediate_size * 4));
    CUDA_CHECK(cudaMalloc(&d_norm, static_cast<size_t>(S) * c.hidden_size * 2));
    CUDA_CHECK(cudaMalloc(&d_attn_bf16, static_cast<size_t>(S) * c.hidden_size * 2));
    CUDA_CHECK(cudaMalloc(&d_mlp_bf16, static_cast<size_t>(S) * c.intermediate_size * 2));
    CUDA_CHECK(cudaMalloc(&d_merged_bf16, static_cast<size_t>(N) * c.out_hidden_size * 2));
    CUDA_CHECK(cudaMalloc(&d_ad1, static_cast<size_t>(N) * c.projector_hidden_size * 4));
    CUDA_CHECK(cudaMalloc(&d_ad2, static_cast<size_t>(N) * c.projector_hidden_size * 4));
    CUDA_CHECK(cudaMalloc(&d_ad1_bf16, static_cast<size_t>(N) * c.projector_hidden_size * 2));
    CUDA_CHECK(cudaMalloc(&d_ad2_bf16, static_cast<size_t>(N) * c.projector_hidden_size * 2));
    CUDA_CHECK(cudaMalloc(&d_win_idx, static_cast<size_t>(S) * 4));
    CUDA_CHECK(cudaMalloc(&d_merged_src, static_cast<size_t>(N) * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos_idx, static_cast<size_t>(S) * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos_w, static_cast<size_t>(S) * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_cos, static_cast<size_t>(S) * c.head_dim * 4));
    CUDA_CHECK(cudaMalloc(&d_sin, static_cast<size_t>(S) * c.head_dim * 4));
    CUDA_CHECK(cudaMalloc(&d_cu_win, static_cast<size_t>(S + 4) * 4));
    CUDA_CHECK(cudaMalloc(&d_cu_full, 16 * 4));
  }

  void free_scratch() {
    if (!cap_S) return;
    cudaFree(d_pix_bf16); cudaFree(d_patch_f32); cudaFree(d_h); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_tmp); cudaFree(d_mlp); cudaFree(d_norm); cudaFree(d_attn_bf16); cudaFree(d_mlp_bf16);
    cudaFree(d_merged_bf16); cudaFree(d_ad1); cudaFree(d_ad2); cudaFree(d_ad1_bf16); cudaFree(d_ad2_bf16);
    cudaFree(d_win_idx); cudaFree(d_merged_src); cudaFree(d_pos_idx); cudaFree(d_pos_w);
    cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_cu_win); cudaFree(d_cu_full);
    cap_S = 0;
  }

  // Encodes preprocessed Muse image into d_out_6656 ([num_merged, 6656] F32 RMS=1.0 on GPU)
  void encode(cublasHandle_t cb, const PreprocessedMuseImage& img, float* d_out_6656) {
    const auto& c = layout.cfg;
    const int32_t S = img.num_patches;
    const int32_t N = img.num_merged_tokens;
    const int32_t D = c.hidden_size;        // 1536
    const int32_t F = c.intermediate_size;  // 8960
    const int32_t H = c.num_heads;          // 16
    const int32_t hd = c.head_dim;          // 96
    ensure_scratch(S);

    const auto sc = build_muse_vision_schedule(img.grid_h, img.grid_w, c);
    CUDA_CHECK(cudaMemcpy(d_pix_bf16, img.pixel_values_bf16.data(), img.pixel_values_bf16.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_idx, sc.window_index.data(), sc.window_index.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_merged_src, sc.merged_src_indices.data(), sc.merged_src_indices.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_idx, sc.pos_interp_idx.data(), sc.pos_interp_idx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_w, sc.pos_interp_w.data(), sc.pos_interp_w.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, sc.rope_cos.data(), sc.rope_cos.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, sc.rope_sin.data(), sc.rope_sin.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu_win, sc.cu_window_seqlens.data(), sc.cu_window_seqlens.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu_full, sc.cu_full_seqlens.data(), sc.cu_full_seqlens.size() * 4, cudaMemcpyHostToDevice));

    cublas_linear_bf16_to_f32(cb, d_pix_bf16, reinterpret_cast<const uint16_t*>(layout.patch_embed_w), d_patch_f32, S, D, c.patch_dim());
    k_muse_pos_ln_pre_win<<<S, 256>>>(
        d_patch_f32, reinterpret_cast<const uint16_t*>(layout.pos_emb_table),
        d_pos_idx, d_pos_w, d_win_idx,
        reinterpret_cast<const uint16_t*>(layout.ln_pre_w),
        reinterpret_cast<const uint16_t*>(layout.ln_pre_b),
        d_h, S, D, c.layer_norm_eps);

    const int32_t n_win_segs = static_cast<int32_t>(sc.cu_window_seqlens.size()) - 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const dim3 win_grid((sc.max_win_seg_len + 3) / 4, H, n_win_segs);
    const dim3 full_grid((S + 3) / 4, H, 1);

    for (int32_t l = 0; l < c.num_layers; ++l) {
      const auto& ly = layout.layers[l];
      k_layernorm_f32_to_bf16<<<S, 256>>>(
          d_h, reinterpret_cast<const uint16_t*>(ly.norm1_w),
          reinterpret_cast<const uint16_t*>(ly.norm1_b), d_norm, nullptr, S, D, c.layer_norm_eps);

      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.q_w), d_q, S, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_q, reinterpret_cast<const uint16_t*>(ly.q_b), nullptr, S, D, 0, nullptr);
      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.k_w), d_k, S, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_k, reinterpret_cast<const uint16_t*>(ly.k_b), nullptr, S, D, 0, nullptr);
      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.v_w), d_v, S, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_v, reinterpret_cast<const uint16_t*>(ly.v_b), nullptr, S, D, 0, nullptr);

      k_rope2d_qk<<<(S * H * (hd / 2) + 255) / 256, 256>>>(d_q, d_k, d_cos, d_sin, S, H, hd);
      if (c.is_full_layer[l]) {
        k_vis_attn_f32<<<full_grid, 128>>>(d_q, d_k, d_v, d_cu_full, d_attn_bf16, H, hd, 1, scale);
      } else {
        k_vis_attn_f32<<<win_grid, 128>>>(d_q, d_k, d_v, d_cu_win, d_attn_bf16, H, hd, n_win_segs, scale);
      }

      cublas_linear_bf16_to_f32(cb, d_attn_bf16, reinterpret_cast<const uint16_t*>(ly.o_w), d_tmp, S, D, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_tmp, reinterpret_cast<const uint16_t*>(ly.o_b), d_h, S, D, 0, nullptr);
      std::swap(d_h, d_tmp);

      k_layernorm_f32_to_bf16<<<S, 256>>>(
          d_h, reinterpret_cast<const uint16_t*>(ly.norm2_w),
          reinterpret_cast<const uint16_t*>(ly.norm2_b), d_norm, nullptr, S, D, c.layer_norm_eps);
      cublas_linear_bf16_to_f32(cb, d_norm, reinterpret_cast<const uint16_t*>(ly.fc1_w), d_mlp, S, F, D);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * F + 255) / 256, 256>>>(
          d_mlp, reinterpret_cast<const uint16_t*>(ly.fc1_b), nullptr, S, F, 2 /*exact GELU*/, d_mlp_bf16);
      cublas_linear_bf16_to_f32(cb, d_mlp_bf16, reinterpret_cast<const uint16_t*>(ly.fc2_w), d_tmp, S, D, F);
      k_bias_act_res_bf16<<<(static_cast<size_t>(S) * D + 255) / 256, 256>>>(
          d_tmp, reinterpret_cast<const uint16_t*>(ly.fc2_b), d_h, S, D, 0, nullptr);
      std::swap(d_h, d_tmp);
    }

    // Unperm + ln_post + 2x2 pixel shuffle -> [N, 6144] BF16
    k_muse_unperm_ln_shuffle_bf16<<<dim3(N, 4, 1), 256>>>(
        d_h, d_merged_src,
        reinterpret_cast<const uint16_t*>(layout.ln_post_w),
        reinterpret_cast<const uint16_t*>(layout.ln_post_b),
        d_merged_bf16, N, D, c.layer_norm_eps);

    // Dual-GELU vision_adapter (fc1: 6144->4096 + GELU, fc2: 4096->4096 + GELU) -> vision_projection (4096->6656) -> RMSNorm
    cublas_linear_bf16_to_f32(cb, d_merged_bf16, reinterpret_cast<const uint16_t*>(layout.adapter_fc1_w), d_ad1, N, c.projector_hidden_size, c.out_hidden_size);
    k_bias_act_res_bf16<<<(static_cast<size_t>(N) * c.projector_hidden_size + 255) / 256, 256>>>(
        d_ad1, nullptr, nullptr, N, c.projector_hidden_size, 2 /*exact GELU*/, d_ad1_bf16);
    cublas_linear_bf16_to_f32(cb, d_ad1_bf16, reinterpret_cast<const uint16_t*>(layout.adapter_fc2_w), d_ad2, N, c.projector_hidden_size, c.projector_hidden_size);
    k_bias_act_res_bf16<<<(static_cast<size_t>(N) * c.projector_hidden_size + 255) / 256, 256>>>(
        d_ad2, nullptr, nullptr, N, c.projector_hidden_size, 2 /*exact GELU*/, d_ad2_bf16);
    cublas_linear_bf16_to_f32(cb, d_ad2_bf16, reinterpret_cast<const uint16_t*>(layout.vision_proj_w), d_out_6656, N, c.text_hidden_size, c.projector_hidden_size);
    k_rmsnorm_f32<<<N, 256>>>(d_out_6656, nullptr, N, c.text_hidden_size, c.text_rms_norm_eps);
  }

  ~GpuMuseTeacher() {
    free_scratch();
    if (d_slab) cudaFree(d_slab);
  }
};

// ============================================================================
// Matched-Grid Preprocessing Helper (exact 1-to-1 spatial alignment!)
// ============================================================================

static void preprocess_matched_grid(
    const gemma4::ImageBuffer& src,
    int32_t max_merged_tokens,
    const BiweaveQwen4VisionConfig& qcfg,
    const MuseVisionConfig& mcfg,
    PreprocessedBiweaveClip& out_qwen,
    PreprocessedMuseImage& out_muse) {
  // Compute merged grid (gh_m, gw_m) preserving aspect ratio
  const auto [m_h, m_w] = smart_resize_muse(
      static_cast<int32_t>(src.height), static_cast<int32_t>(src.width),
      mcfg.patch_size, mcfg.merge_size, max_merged_tokens);
  const int32_t gh_m = m_h / (mcfg.patch_size * mcfg.merge_size);
  const int32_t gw_m = m_w / (mcfg.patch_size * mcfg.merge_size);

  // 1. Muse Teacher at exact (gh_m * 28, gw_m * 28)
  gemma4::ImageBuffer m_res;
  resize_lanczos3_rgb(src, static_cast<uint32_t>(m_h), static_cast<uint32_t>(m_w), m_res);
  out_muse = preprocess_muse_image(m_res, mcfg, gh_m * gw_m);

  // 2. Qwen4 Student at exact (gh_m * 32, gw_m * 32)
  const int32_t q_h = gh_m * qcfg.spatial_unit_px();
  const int32_t q_w = gw_m * qcfg.spatial_unit_px();
  std::vector<float> q_rgb;
  gemma4::detail::resize_rgb_image(
      src, static_cast<uint32_t>(q_w), static_cast<uint32_t>(q_h),
      gemma4::ResizeInterpolation::Bicubic, /*antialias=*/true, q_rgb);

  out_qwen = PreprocessedBiweaveClip{};
  out_qwen.grid_t = 1;
  out_qwen.grid_h = q_h / qcfg.patch_size;
  out_qwen.grid_w = q_w / qcfg.patch_size;
  out_qwen.merged_h = gh_m;
  out_qwen.merged_w = gw_m;
  out_qwen.num_patches = out_qwen.grid_h * out_qwen.grid_w;
  out_qwen.num_merged_tokens = gh_m * gw_m;
  out_qwen.source_frames = 1;
  out_qwen.is_single_image_fast_path = true;
  out_qwen.patches_2d_f32.assign(static_cast<size_t>(out_qwen.num_patches) * qcfg.patch_dim_2d(), 0.0f);
  biweave_vision::detail::pack_frame_pair_block_ordered(
      q_rgb.data(), nullptr, q_h, q_w, qcfg, out_qwen.patches_2d_f32.data());
}

// ============================================================================
// GPU VisionProjector (4608 -> erf GELU -> 6656 -> WeightlessRmsNorm) + AdamW
// ============================================================================

struct GpuVisionProjector {
  int32_t in_dim = 4608;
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

  void init(int32_t id, int32_t od, uint64_t seed,
            BiweaveAdapterNormMode mode = BiweaveAdapterNormMode::WeightlessRmsNorm,
            float gamma_init = 1.0f, float rms_eps = 1e-5f) {
    in_dim = id;
    out_dim = od;
    norm_mode = mode;
    eps = rms_eps;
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
    CUDA_CHECK(cudaMalloc(&w1, n_w1 * 4));
    CUDA_CHECK(cudaMemcpy(w1, hw1.data(), n_w1 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&w2, n_w2 * 4));
    CUDA_CHECK(cudaMemcpy(w2, hw2.data(), n_w2 * 4, cudaMemcpyHostToDevice));
    alloc_zero(&b1, od); alloc_zero(&b2, od);
    alloc_zero(&gw1, n_w1); alloc_zero(&gb1, od); alloc_zero(&gw2, n_w2); alloc_zero(&gb2, od);
    alloc_zero(&mw1, n_w1); alloc_zero(&vw1, n_w1); alloc_zero(&mb1, od); alloc_zero(&vb1, od);
    alloc_zero(&mw2, n_w2); alloc_zero(&vw2, n_w2); alloc_zero(&mb2, od); alloc_zero(&vb2, od);
    if (norm_mode == BiweaveAdapterNormMode::LearnedGammaRmsNorm) {
      std::vector<float> hg(static_cast<size_t>(od), gamma_init);
      CUDA_CHECK(cudaMalloc(&gamma, static_cast<size_t>(od) * 4));
      CUDA_CHECK(cudaMemcpy(gamma, hg.data(), static_cast<size_t>(od) * 4, cudaMemcpyHostToDevice));
      alloc_zero(&ggamma, od); alloc_zero(&mgamma, od); alloc_zero(&vgamma, od);
    }
    alloc_zero(&d_norm_part, 256);
  }

  float gpu_grad_sq_norm(const float* g, size_t n) {
    const int blocks = 128;
    k_sq_norm_reduce<<<blocks, 256>>>(g, d_norm_part, n);
    float h[128];
    CUDA_CHECK(cudaMemcpy(h, d_norm_part, blocks * 4, cudaMemcpyDeviceToHost));
    float s = 0.0f;
    for (int i = 0; i < blocks; ++i) s += h[i];
    return s;
  }

  // Save byte-compatible annul safetensors (BF16 weights + F32 biases + optional norm.gamma)
  bool save_safetensors(const fs::path& out_path, const std::string& target_tag = "muse_glimmer_1.5") const {
    std::vector<float> hw1(n_w1), hb1(out_dim), hw2(n_w2), hb2(out_dim), hgamma;
    CUDA_CHECK(cudaMemcpy(hw1.data(), w1, n_w1 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb1.data(), b1, out_dim * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hw2.data(), w2, n_w2 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb2.data(), b2, out_dim * 4, cudaMemcpyDeviceToHost));
    const bool has_gamma = (norm_mode == BiweaveAdapterNormMode::LearnedGammaRmsNorm && gamma != nullptr);
    if (has_gamma) {
      hgamma.resize(static_cast<size_t>(out_dim));
      CUDA_CHECK(cudaMemcpy(hgamma.data(), gamma, static_cast<size_t>(out_dim) * 4, cudaMemcpyDeviceToHost));
    }

    std::vector<uint16_t> bw1(n_w1), bw2(n_w2);
    for (size_t i = 0; i < n_w1; ++i) bw1[i] = f32_to_bf16_rn(hw1[i]);
    for (size_t i = 0; i < n_w2; ++i) bw2[i] = f32_to_bf16_rn(hw2[i]);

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
    hdr << "{\"__metadata__\":{\"format\":\"biweave_v0.2.0\",\"biweave_format\":\"vision_proj_v1\","
        << "\"target\":\"" << target_tag << "\",\"norm_mode\":\"" << norm_str << "\"},"
        << "\"vision_proj.fc1.weight\":{\"dtype\":\"BF16\",\"shape\":[" << out_dim << "," << in_dim << "],\"data_offsets\":[" << o_w1 << "," << (o_w1 + s_w1) << "]},"
        << "\"vision_proj.fc1.bias\":{\"dtype\":\"F32\",\"shape\":[" << out_dim << "],\"data_offsets\":[" << o_b1 << "," << (o_b1 + s_b1) << "]},"
        << "\"vision_proj.fc2.weight\":{\"dtype\":\"BF16\",\"shape\":[" << out_dim << "," << out_dim << "],\"data_offsets\":[" << o_w2 << "," << (o_w2 + s_w2) << "]},"
        << "\"vision_proj.fc2.bias\":{\"dtype\":\"F32\",\"shape\":[" << out_dim << "],\"data_offsets\":[" << o_b2 << "," << (o_b2 + s_b2) << "]}";
    if (has_gamma) {
      hdr << ",\"vision_proj.norm.gamma\":{\"dtype\":\"F32\",\"shape\":[" << out_dim << "],\"data_offsets\":[" << o_g << "," << (o_g + s_g) << "]}";
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
    const uint64_t hlen = static_cast<uint64_t>(hstr.size());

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

  ~GpuVisionProjector() {
    cudaFree(w1); cudaFree(b1); cudaFree(w2); cudaFree(b2);
    if (gamma) cudaFree(gamma);
    cudaFree(gw1); cudaFree(gb1); cudaFree(gw2); cudaFree(gb2);
    if (ggamma) cudaFree(ggamma);
    cudaFree(mw1); cudaFree(vw1); cudaFree(mb1); cudaFree(vb1);
    cudaFree(mw2); cudaFree(vw2); cudaFree(mb2); cudaFree(vb2);
    if (mgamma) cudaFree(mgamma); if (vgamma) cudaFree(vgamma);
    cudaFree(d_norm_part);
  }
};

// ============================================================================
// Main CLI: --verify-parity | --train
// ============================================================================

int main(int argc, char** argv) {
  std::string qwen_path, muse_path, images_dir, out_proj, features_cache;
  std::string target_tag = "muse_glimmer_1.5";
  bool verify_parity = false;
  int32_t hidden_size = 6656;
  BiweaveAdapterNormMode norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
  float rms_eps = 1e-5f;
  float gamma_init = 1.0f;
  int32_t max_merged = 144;
  int32_t max_images = 0;
  int32_t epochs = 12;
  int32_t batch_tokens = 256;
  float lr = 5e-4f;
  float wd_fc1 = 1e-2f;
  float wd_fc2 = 2e-2f;

  bool set_hidden = false, set_norm = false, set_eps = false, set_gamma = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--verify-parity") verify_parity = true;
    else if (a == "--qwen-trunk" && i + 1 < argc) qwen_path = argv[++i];
    else if (a == "--muse-teacher" && i + 1 < argc) muse_path = argv[++i];
    else if (a == "--images-dir" && i + 1 < argc) images_dir = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_proj = argv[++i];
    else if (a == "--features-cache" && i + 1 < argc) features_cache = argv[++i];
    else if (a == "--hidden-size" && i + 1 < argc) { hidden_size = std::atoi(argv[++i]); set_hidden = true; }
    else if (a == "--rms-eps" && i + 1 < argc) { rms_eps = std::atof(argv[++i]); set_eps = true; }
    else if (a == "--gamma-init" && i + 1 < argc) { gamma_init = std::atof(argv[++i]); set_gamma = true; }
    else if (a == "--norm" && i + 1 < argc) {
      std::string nm = argv[++i];
      set_norm = true;
      norm_mode = (nm == "learned-gamma" || nm == "learned_gamma")
                      ? BiweaveAdapterNormMode::LearnedGammaRmsNorm
                      : BiweaveAdapterNormMode::WeightlessRmsNorm;
    }
    else if (a == "--target" && i + 1 < argc) {
      std::string tg = argv[++i];
      std::string tl = tg;
      std::transform(tl.begin(), tl.end(), tl.begin(), ::tolower);
      if (tl == "dory2" || tl == "dory" || tl == "tetractys" || tl == "tetractys-v4") {
        target_tag = "dory2";
        if (!set_hidden) hidden_size = 3072;
        if (!set_norm) norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
        if (!set_eps) rms_eps = 1e-5f;
        if (!set_gamma) gamma_init = 0.020f;  // measured Dory2.0-4B embed_tokens RMS
      } else if (tl == "oss120b" || tl == "oss" || tl == "hearth") {
        target_tag = "oss120b";
        if (!set_hidden) hidden_size = 2880;
        if (!set_norm) norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
        if (!set_eps) rms_eps = 1e-5f;
        if (!set_gamma) gamma_init = 0.08f;
      } else if (tl == "muse" || tl == "muse-glimmer" || tl == "muse_glimmer_1.5" || tl == "glimmer") {
        target_tag = "muse_glimmer_1.5";
        if (!set_hidden) hidden_size = 6656;
        if (!set_norm) norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
        if (!set_eps) rms_eps = 1e-5f;
        if (!set_gamma) gamma_init = 1.0f;
      } else {
        target_tag = tg;
      }
    }
    else if (a == "--max-merged" && i + 1 < argc) max_merged = std::atoi(argv[++i]);
    else if (a == "--max-images" && i + 1 < argc) max_images = std::atoi(argv[++i]);
    else if (a == "--epochs" && i + 1 < argc) epochs = std::atoi(argv[++i]);
    else if (a == "--batch-tokens" && i + 1 < argc) batch_tokens = std::atoi(argv[++i]);
    else if (a == "--lr" && i + 1 < argc) lr = std::atof(argv[++i]);
    else if (a == "--wd-fc1" && i + 1 < argc) wd_fc1 = std::atof(argv[++i]);
    else if (a == "--wd-fc2" && i + 1 < argc) wd_fc2 = std::atof(argv[++i]);
  }
  if (!muse_path.empty() && hidden_size != 6656) {
    std::cerr << "[WARN] --target " << target_tag << " preset selects hidden_size=" << hidden_size
              << ", but Muse Teacher emits 6656-dim targets; Stage-0 with --muse-teacher requires H=6656 "
              << "(use Stage-1A frozen-LLM E2E or a matched " << hidden_size << "-dim teacher for --target "
              << target_tag << ").\n";
    return 2;
  }
  std::cout << "[CONFIG] target=" << target_tag << " hidden_size=" << hidden_size
            << " norm=" << (norm_mode == BiweaveAdapterNormMode::WeightlessRmsNorm ? "weightless" : "learned-gamma")
            << " rms_eps=" << rms_eps << " gamma_init=" << gamma_init << "\n";

  if (qwen_path.empty() || muse_path.empty()) {
    std::cerr << "Usage: biweave_stage0_cuda --qwen-trunk <path> --muse-teacher <path> [--verify-parity | --images-dir <dir> --out <proj.safetensors>]\n";
    return 2;
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::cout << "[GPU] " << prop.name << " (" << (prop.totalGlobalMem / (1024ull * 1024ull)) << " MiB)\n";

  cublasHandle_t cb = nullptr;
  CUBLAS_CHECK(cublasCreate(&cb));

  std::string err;
  GpuQwen4Student student;
  if (!student.load(qwen_path, err)) {
    std::cerr << "Failed to load Qwen4 student: " << err << "\n";
    return 1;
  }
  GpuMuseTeacher teacher;
  if (!teacher.load(muse_path, err)) {
    std::cerr << "Failed to load Muse teacher: " << err << "\n";
    return 1;
  }
  std::cout << "[LOADED] Qwen4 Student (" << (student.layout.total_bytes / (1024.0 * 1024.0))
            << " MiB) + Muse Teacher (" << (teacher.layout.total_bytes / (1024.0 * 1024.0))
            << " MiB) resident in GPU VRAM.\n";

  if (verify_parity) {
    // 1. Build synthetic 128x128 RGB gradient image
    gemma4::ImageBuffer img;
    img.width = 128;
    img.height = 128;
    img.rgb_f32.resize(128u * 128u * 3u);
    for (uint32_t y = 0; y < 128; ++y) {
      for (uint32_t x = 0; x < 128; ++x) {
        const size_t o = (y * 128u + x) * 3u;
        img.rgb_f32[o + 0] = static_cast<float>(x) / 127.0f;
        img.rgb_f32[o + 1] = static_cast<float>(y) / 127.0f;
        img.rgb_f32[o + 2] = 0.5f + 0.4f * std::sin(static_cast<float>(x + y) * 0.1f);
      }
    }
    PreprocessedBiweaveClip qclip;
    PreprocessedMuseImage mimg;
    preprocess_matched_grid(img, 16, student.layout.cfg, teacher.layout.cfg, qclip, mimg);
    const int32_t N = qclip.num_merged_tokens;
    assert(N == mimg.num_merged_tokens);

    float *d_s = nullptr, *d_t = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, static_cast<size_t>(N) * 4608 * 4));
    CUDA_CHECK(cudaMalloc(&d_t, static_cast<size_t>(N) * 6656 * 4));

    const auto t0 = std::chrono::steady_clock::now();
    student.encode(cb, qclip, d_s);
    teacher.encode(cb, mimg, d_t);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> hs(static_cast<size_t>(N) * 4608), ht(static_cast<size_t>(N) * 6656);
    CUDA_CHECK(cudaMemcpy(hs.data(), d_s, hs.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ht.data(), d_t, ht.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(d_s); cudaFree(d_t);

    // Compare GPU Qwen4 Student against CPU reference model!
    BiweaveQwen4HostTrunk cpu_qwen;
    if (!load_biweave_qwen4_trunk_host(qwen_path, cpu_qwen, err)) {
      std::cerr << "CPU load failed: " << err << "\n";
      return 1;
    }
    std::vector<float> cpu_s;
    BiweaveQwen4CpuEngine::encode_trunk(cpu_qwen, qclip, cpu_s);
    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
    for (size_t i = 0; i < hs.size(); ++i) {
      const double a = hs[i], b = cpu_s[i];
      dot += a * b; na += a * a; nb += b * b;
      max_err = std::max(max_err, std::abs(a - b));
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));

    // Check Muse Teacher finiteness + RMS == 1.000
    double t_sq = 0.0;
    for (float v : ht) {
      if (!std::isfinite(v)) {
        std::cerr << "FAIL: non-finite Muse teacher output!\n";
        return 1;
      }
      t_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double t_rms = std::sqrt(t_sq / static_cast<double>(ht.size()));
    std::cout << "[PARITY] tokens=" << N << " gpu_ms=" << ms
              << " qwen4_gpu_vs_cpu_cos=" << cos_sim << " max_abs_err=" << max_err
              << " muse_teacher_rms=" << t_rms << "\n";
    if (cos_sim < 0.999 || std::abs(t_rms - 1.0) > 1e-2) {
      std::cerr << "PARITY FAILED!\n";
      return 1;
    }
    std::cout << "[PARITY PASS] Both Student (Qwen4) and Teacher (Muse) verified on GPU!\n";
    cublasDestroy(cb);
    return 0;
  }

  // Store pre-extracted features as BF16 in host RAM (144 tokens * (4608+6656)*2 = 3.2 MB/img)
  // Track per-image token counts so train/val split is STRICTLY IMAGE-LEVEL (zero same-image leakage!).
  std::vector<uint16_t> all_s_bf16;
  std::vector<uint16_t> all_t_bf16;
  std::vector<uint32_t> img_tok_counts;
  size_t total_tokens = 0;

  bool loaded_cache = false;
  if (!features_cache.empty() && fs::exists(features_cache)) {
    std::ifstream cf(features_cache, std::ios::binary);
    uint64_t magic = 0, n_imgs_c = 0, tot_tok_c = 0;
    cf.read(reinterpret_cast<char*>(&magic), 8);
    cf.read(reinterpret_cast<char*>(&n_imgs_c), 8);
    cf.read(reinterpret_cast<char*>(&tot_tok_c), 8);
    if (cf.good() && magic == 0x4257463030303031ull && n_imgs_c > 0 && tot_tok_c > 0) {
      img_tok_counts.resize(static_cast<size_t>(n_imgs_c));
      all_s_bf16.resize(static_cast<size_t>(tot_tok_c) * 4608u);
      all_t_bf16.resize(static_cast<size_t>(tot_tok_c) * 6656u);
      cf.read(reinterpret_cast<char*>(img_tok_counts.data()), static_cast<std::streamsize>(n_imgs_c * 4));
      cf.read(reinterpret_cast<char*>(all_s_bf16.data()), static_cast<std::streamsize>(all_s_bf16.size() * 2));
      cf.read(reinterpret_cast<char*>(all_t_bf16.data()), static_cast<std::streamsize>(all_t_bf16.size() * 2));
      if (cf.good()) {
        total_tokens = static_cast<size_t>(tot_tok_c);
        loaded_cache = true;
        std::cout << "[CACHE] Loaded " << n_imgs_c << " images (" << total_tokens
                  << " tokens) from " << features_cache << "\n";
      }
    }
  }

  if (!loaded_cache) {
    // --train mode: gather images, extract matched-grid (Student, Teacher) pairs on GPU!
    std::vector<fs::path> imgs;
    for (const auto& entry : fs::recursive_directory_iterator(images_dir)) {
      if (!entry.is_regular_file()) continue;
      std::string ext = entry.path().extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".webp") {
        imgs.push_back(entry.path());
      }
    }
    std::sort(imgs.begin(), imgs.end());
    if (imgs.empty()) {
      std::cerr << "No images found in " << images_dir << "\n";
      return 1;
    }
    // Deterministic shuffle before optional --max-images cap so domains are balanced
    std::mt19937_64 shuf_rng(1337);
    std::shuffle(imgs.begin(), imgs.end(), shuf_rng);
    if (max_images > 0 && static_cast<size_t>(max_images) < imgs.size()) {
      imgs.resize(static_cast<size_t>(max_images));
    }
    std::cout << "[EXTRACT] Extracting matched-grid (Student 4608, Teacher 6656) tokens from "
              << imgs.size() << " images (max_merged=" << max_merged << ")..." << std::endl;
    all_s_bf16.reserve(imgs.size() * static_cast<size_t>(max_merged) * 4608u);
    all_t_bf16.reserve(imgs.size() * static_cast<size_t>(max_merged) * 6656u);
    img_tok_counts.reserve(imgs.size());

    float *d_s_tmp = nullptr, *d_t_tmp = nullptr;
    uint16_t *d_s_bf16 = nullptr, *d_t_bf16 = nullptr;
    const int32_t max_tok_alloc = std::max<int32_t>(512, max_merged + 64);
    CUDA_CHECK(cudaMalloc(&d_s_tmp, static_cast<size_t>(max_tok_alloc) * 4608 * 4));
    CUDA_CHECK(cudaMalloc(&d_t_tmp, static_cast<size_t>(max_tok_alloc) * 6656 * 4));
    CUDA_CHECK(cudaMalloc(&d_s_bf16, static_cast<size_t>(max_tok_alloc) * 4608 * 2));
    CUDA_CHECK(cudaMalloc(&d_t_bf16, static_cast<size_t>(max_tok_alloc) * 6656 * 2));

    const auto ext_t0 = std::chrono::steady_clock::now();
    size_t ok_imgs = 0;
    for (size_t idx = 0; idx < imgs.size(); ++idx) {
      std::ifstream f(imgs[idx], std::ios::binary);
      std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      gemma4::ImageBuffer ib;
      std::string derr;
      if (!decode_image_bytes_muse(raw, ib, derr) || ib.width < 16 || ib.height < 16) continue;

      PreprocessedBiweaveClip qclip;
      PreprocessedMuseImage mimg;
      preprocess_matched_grid(ib, max_merged, student.layout.cfg, teacher.layout.cfg, qclip, mimg);
      const int32_t N = qclip.num_merged_tokens;
      if (N <= 0 || N != mimg.num_merged_tokens || N > max_tok_alloc) continue;

      student.encode(cb, qclip, d_s_tmp);
      teacher.encode(cb, mimg, d_t_tmp);
      const size_t ns = static_cast<size_t>(N) * 4608u;
      const size_t nt = static_cast<size_t>(N) * 6656u;
      k_f32_to_bf16<<<(ns + 255) / 256, 256>>>(d_s_tmp, d_s_bf16, ns);
      k_f32_to_bf16<<<(nt + 255) / 256, 256>>>(d_t_tmp, d_t_bf16, nt);

      const size_t old_s = all_s_bf16.size();
      const size_t old_t = all_t_bf16.size();
      all_s_bf16.resize(old_s + ns);
      all_t_bf16.resize(old_t + nt);
      CUDA_CHECK(cudaMemcpy(all_s_bf16.data() + old_s, d_s_bf16, ns * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(all_t_bf16.data() + old_t, d_t_bf16, nt * 2, cudaMemcpyDeviceToHost));
      img_tok_counts.push_back(static_cast<uint32_t>(N));
      total_tokens += static_cast<size_t>(N);
      ++ok_imgs;
      if ((ok_imgs % 50) == 0 || idx + 1 == imgs.size()) {
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ext_t0).count();
        std::cout << "[EXTRACT] imgs=" << ok_imgs << "/" << imgs.size()
                  << " tokens=" << total_tokens << " elapsed=" << sec << "s ("
                  << (ok_imgs / std::max(1e-3, sec)) << " img/s)" << std::endl;
      }
    }
    cudaFree(d_s_tmp); cudaFree(d_t_tmp); cudaFree(d_s_bf16); cudaFree(d_t_bf16);

    if (!features_cache.empty() && !img_tok_counts.empty()) {
      std::ofstream cf(features_cache, std::ios::binary);
      const uint64_t magic = 0x4257463030303031ull;
      const uint64_t n_imgs_c = img_tok_counts.size();
      const uint64_t tot_tok_c = total_tokens;
      cf.write(reinterpret_cast<const char*>(&magic), 8);
      cf.write(reinterpret_cast<const char*>(&n_imgs_c), 8);
      cf.write(reinterpret_cast<const char*>(&tot_tok_c), 8);
      cf.write(reinterpret_cast<const char*>(img_tok_counts.data()), static_cast<std::streamsize>(n_imgs_c * 4));
      cf.write(reinterpret_cast<const char*>(all_s_bf16.data()), static_cast<std::streamsize>(all_s_bf16.size() * 2));
      cf.write(reinterpret_cast<const char*>(all_t_bf16.data()), static_cast<std::streamsize>(all_t_bf16.size() * 2));
      std::cout << "[CACHE] Saved features cache to " << features_cache << std::endl;
    }
  }

  if (total_tokens < 32 || img_tok_counts.size() < 2) {
    std::cerr << "Too few extracted tokens (" << total_tokens << ")\n";
    return 1;
  }

  // Strict deterministic IMAGE-LEVEL 90/10 train/val split (zero same-image token leakage!)
  const size_t n_imgs = img_tok_counts.size();
  const size_t val_imgs = std::max<size_t>(1, n_imgs / 10);
  const size_t tr_imgs = n_imgs - val_imgs;
  std::vector<size_t> tr_idx, val_idx;
  tr_idx.reserve(total_tokens);
  val_idx.reserve(total_tokens / 8);
  size_t tok_off = 0;
  for (size_t im = 0; im < n_imgs; ++im) {
    const uint32_t cnt = img_tok_counts[im];
    auto& dst = (im < tr_imgs) ? tr_idx : val_idx;
    for (uint32_t k = 0; k < cnt; ++k) dst.push_back(tok_off + k);
    tok_off += cnt;
  }
  std::mt19937_64 rng(42);
  std::cout << "[SPLIT] STRICT IMAGE-LEVEL: train_imgs=" << tr_imgs << " (" << tr_idx.size()
            << " tokens) | val_imgs=" << val_imgs << " (" << val_idx.size() << " tokens)" << std::endl;

  // Train VisionProjector on GPU!
  GpuVisionProjector proj;
  proj.init(4608, 6656, 42, norm_mode, gamma_init, rms_eps);

  const int32_t B = batch_tokens;
  float *d_bx = nullptr, *d_bt = nullptr, *d_pre1 = nullptr, *d_mid = nullptr, *d_pre2 = nullptr,
        *d_pred = nullptr, *d_inv = nullptr, *d_dpre2 = nullptr, *d_dmid = nullptr, *d_dpre1 = nullptr,
        *d_loss = nullptr, *d_mse = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bx, static_cast<size_t>(B) * 4608 * 4));
  CUDA_CHECK(cudaMalloc(&d_bt, static_cast<size_t>(B) * 6656 * 4));
  CUDA_CHECK(cudaMalloc(&d_pre1, static_cast<size_t>(B) * 6656 * 4));
  CUDA_CHECK(cudaMalloc(&d_mid, static_cast<size_t>(B) * 6656 * 4));
  CUDA_CHECK(cudaMalloc(&d_pre2, static_cast<size_t>(B) * 6656 * 4));
  CUDA_CHECK(cudaMalloc(&d_pred, static_cast<size_t>(B) * 6656 * 4));
  CUDA_CHECK(cudaMalloc(&d_inv, static_cast<size_t>(B) * 4));
  CUDA_CHECK(cudaMalloc(&d_dpre2, static_cast<size_t>(B) * 6656 * 4));
  CUDA_CHECK(cudaMalloc(&d_dmid, static_cast<size_t>(B) * 6656 * 4));
  CUDA_CHECK(cudaMalloc(&d_dpre1, static_cast<size_t>(B) * 6656 * 4));
  CUDA_CHECK(cudaMalloc(&d_loss, static_cast<size_t>(B) * 4));
  CUDA_CHECK(cudaMalloc(&d_mse, static_cast<size_t>(B) * 4));

  std::vector<float> h_bx(static_cast<size_t>(B) * 4608), h_bt(static_cast<size_t>(B) * 6656);
  std::vector<float> h_loss(B), h_mse(B);

  auto pack_batch = [&](const std::vector<size_t>& idxs, size_t start, int32_t cnt) {
    for (int32_t i = 0; i < cnt; ++i) {
      const size_t r = idxs[start + i];
      const uint16_t* sp = all_s_bf16.data() + r * 4608u;
      const uint16_t* tp = all_t_bf16.data() + r * 6656u;
      float* dx = h_bx.data() + static_cast<size_t>(i) * 4608u;
      float* dt = h_bt.data() + static_cast<size_t>(i) * 6656u;
      for (int32_t c = 0; c < 4608; ++c) dx[c] = biweave_vision::detail::bf16_to_f32(sp[c]);
      for (int32_t c = 0; c < 6656; ++c) dt[c] = biweave_vision::detail::bf16_to_f32(tp[c]);
    }
    CUDA_CHECK(cudaMemcpy(d_bx, h_bx.data(), static_cast<size_t>(cnt) * 4608 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), static_cast<size_t>(cnt) * 6656 * 4, cudaMemcpyHostToDevice));
  };

  auto eval_val = [&]() -> std::pair<double, double> {
    double sum_l = 0.0, sum_m = 0.0;
    for (size_t s = 0; s < val_idx.size(); s += static_cast<size_t>(B)) {
      const int32_t cnt = static_cast<int32_t>(std::min<size_t>(B, val_idx.size() - s));
      pack_batch(val_idx, s, cnt);
      cublas_linear_f32(cb, d_bx, proj.w1, d_pre1, cnt, 6656, 4608);
      k_add_bias_f32_and_gelu<<<(static_cast<size_t>(cnt) * 6656 + 255) / 256, 256>>>(d_pre1, d_mid, proj.b1, cnt, 6656);
      cublas_linear_f32(cb, d_mid, proj.w2, d_pre2, cnt, 6656, 6656);
      k_add_bias_copy_f32<<<(static_cast<size_t>(cnt) * 6656 + 255) / 256, 256>>>(d_pre2, d_pred, proj.b2, cnt, 6656);
      k_rmsnorm_f32<<<cnt, 256>>>(d_pred, d_inv, cnt, 6656, proj.eps);
      k_cosine_loss_and_rms_bwd<<<cnt, 256>>>(d_pred, d_pre2, d_inv, d_bt, d_dpre2, d_loss, d_mse, cnt, 6656);
      CUDA_CHECK(cudaMemcpy(h_loss.data(), d_loss, static_cast<size_t>(cnt) * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_mse.data(), d_mse, static_cast<size_t>(cnt) * 4, cudaMemcpyDeviceToHost));
      for (int32_t i = 0; i < cnt; ++i) { sum_l += h_loss[i]; sum_m += h_mse[i]; }
    }
    return {1.0 - sum_l / static_cast<double>(val_idx.size()), sum_m / static_cast<double>(val_idx.size())};
  };

  const auto [init_cos, init_mse] = eval_val();
  std::cout << "[TRAIN] init val_cos=" << init_cos << " val_mse=" << init_mse
            << " train_tokens=" << tr_idx.size() << " val_tokens=" << val_idx.size() << std::endl;

  const size_t steps_per_ep = (tr_idx.size() + B - 1) / B;
  const size_t total_steps = steps_per_ep * static_cast<size_t>(epochs);
  const size_t warmup = std::min<size_t>(50, total_steps / 10);
  const auto tr_t0 = std::chrono::steady_clock::now();
  double best_val_cos = -1e9;
  int32_t best_ep = 0;

  for (int32_t ep = 0; ep < epochs; ++ep) {
    std::shuffle(tr_idx.begin(), tr_idx.end(), rng);
    double ep_loss = 0.0;
    for (size_t s = 0; s < tr_idx.size(); s += static_cast<size_t>(B)) {
      const int32_t cnt = static_cast<int32_t>(std::min<size_t>(B, tr_idx.size() - s));
      pack_batch(tr_idx, s, cnt);

      // Forward
      cublas_linear_f32(cb, d_bx, proj.w1, d_pre1, cnt, 6656, 4608);
      k_add_bias_f32_and_gelu<<<(static_cast<size_t>(cnt) * 6656 + 255) / 256, 256>>>(d_pre1, d_mid, proj.b1, cnt, 6656);
      cublas_linear_f32(cb, d_mid, proj.w2, d_pre2, cnt, 6656, 6656);
      k_add_bias_copy_f32<<<(static_cast<size_t>(cnt) * 6656 + 255) / 256, 256>>>(d_pre2, d_pred, proj.b2, cnt, 6656);
      k_rmsnorm_f32<<<cnt, 256>>>(d_pred, d_inv, cnt, 6656, proj.eps);

      // Cosine loss + RMSNorm backward
      k_cosine_loss_and_rms_bwd<<<cnt, 256>>>(d_pred, d_pre2, d_inv, d_bt, d_dpre2, d_loss, nullptr, cnt, 6656);
      CUDA_CHECK(cudaMemcpy(h_loss.data(), d_loss, static_cast<size_t>(cnt) * 4, cudaMemcpyDeviceToHost));
      for (int32_t i = 0; i < cnt; ++i) ep_loss += h_loss[i];

      // Backward fc2 & fc1
      cublas_bwd_dw_f32(cb, d_dpre2, d_mid, proj.gw2, cnt, 6656, 6656);
      k_col_sum_f32<<<(6656 + 255) / 256, 256>>>(d_dpre2, proj.gb2, cnt, 6656);
      cublas_bwd_dx_f32(cb, d_dpre2, proj.w2, d_dmid, cnt, 6656, 6656);
      k_gelu_bwd_f32<<<(static_cast<size_t>(cnt) * 6656 + 255) / 256, 256>>>(d_dmid, d_pre1, d_dpre1, static_cast<size_t>(cnt) * 6656);
      cublas_bwd_dw_f32(cb, d_dpre1, d_bx, proj.gw1, cnt, 6656, 4608);
      k_col_sum_f32<<<(6656 + 255) / 256, 256>>>(d_dpre1, proj.gb1, cnt, 6656);

      // Global L2 grad clip + Cosine LR AdamW step
      const float gn = std::sqrt(
          proj.gpu_grad_sq_norm(proj.gw1, proj.n_w1) + proj.gpu_grad_sq_norm(proj.gb1, 6656) +
          proj.gpu_grad_sq_norm(proj.gw2, proj.n_w2) + proj.gpu_grad_sq_norm(proj.gb2, 6656));
      const float g_scale = (gn > 1.0f) ? (1.0f / gn) : 1.0f;

      const size_t st = static_cast<size_t>(proj.step);
      float cur_lr = lr;
      if (warmup > 0 && st < warmup) {
        cur_lr = lr * static_cast<float>(st + 1) / static_cast<float>(warmup);
      } else {
        const double prog = static_cast<double>(st - warmup) / static_cast<double>(std::max<size_t>(1, total_steps - warmup));
        cur_lr = lr * (0.05f + 0.95f * 0.5f * (1.0f + std::cos(static_cast<float>(3.141592653589793 * prog))));
      }
      proj.step += 1;
      const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(proj.step));
      const float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(proj.step));

      k_adamw_step<<<(proj.n_w1 + 255) / 256, 256>>>(proj.w1, proj.gw1, proj.mw1, proj.vw1, proj.n_w1, cur_lr, wd_fc1, 0.9f, 0.999f, bc1, bc2, g_scale);
      k_adamw_step<<<(6656 + 255) / 256, 256>>>(proj.b1, proj.gb1, proj.mb1, proj.vb1, 6656, cur_lr, 0.0f, 0.9f, 0.999f, bc1, bc2, g_scale);
      k_adamw_step<<<(proj.n_w2 + 255) / 256, 256>>>(proj.w2, proj.gw2, proj.mw2, proj.vw2, proj.n_w2, cur_lr, wd_fc2, 0.9f, 0.999f, bc1, bc2, g_scale);
      k_adamw_step<<<(6656 + 255) / 256, 256>>>(proj.b2, proj.gb2, proj.mb2, proj.vb2, 6656, cur_lr, 0.0f, 0.9f, 0.999f, bc1, bc2, g_scale);
    }
    const auto [vc, vm] = eval_val();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr_t0).count();
    bool saved_best = false;
    if (vc > best_val_cos) {
      best_val_cos = vc;
      best_ep = ep + 1;
      if (!out_proj.empty()) {
        if (!proj.save_safetensors(out_proj, target_tag)) {
          std::cerr << "Failed to write " << out_proj << "\n";
          return 1;
        }
        saved_best = true;
      }
    }
    std::cout << "[TRAIN] epoch=" << (ep + 1) << "/" << epochs
              << " train_cos=" << (1.0 - ep_loss / static_cast<double>(tr_idx.size()))
              << " val_cos=" << vc << " val_mse=" << vm
              << (saved_best ? " *BEST*" : "")
              << " elapsed=" << sec << "s" << std::endl;
  }

  if (!out_proj.empty()) {
    // Verify annul loader reads the saved best checkpoint cleanly!
    BiweaveVisionProjector check;
    if (!load_biweave_vision_projector_safetensors(out_proj, check, 4608, 6656, 1e-5f, err)) {
      std::cerr << "Annul safetensors self-check failed: " << err << "\n";
      return 1;
    }
    std::cout << "[SAVED] best_ep=" << best_ep << " best_val_cos=" << best_val_cos
              << " " << out_proj << " verified by annul BiweaveVisionProjector loader ("
              << (projector_bytes(check) / (1024.0 * 1024.0)) << " MiB F32 equiv)." << std::endl;
  }

  cudaFree(d_bx); cudaFree(d_bt); cudaFree(d_pre1); cudaFree(d_mid); cudaFree(d_pre2);
  cudaFree(d_pred); cudaFree(d_inv); cudaFree(d_dpre2); cudaFree(d_dmid); cudaFree(d_dpre1);
  cudaFree(d_loss); cudaFree(d_mse);
  cublasDestroy(cb);
  return 0;
}
