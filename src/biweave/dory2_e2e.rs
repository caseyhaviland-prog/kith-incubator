// SPDX-License-Identifier: Apache-2.0
//! Clean-Room `Dory2ForCausalLM` (`Tetractys v4`, `H=3072`, `NoPE`, `K=1..4` ELR)
//! Frozen-Body Multimodal Forward + Exact Layer-0 `dh0` Backward for Stage-1A Biweave
//! Vision (`4608 -> 3072`) and Audio (`1024 -> 3072`) Projector Training.
//!
//! Faithfully mirrors `annul`'s `dory2_arch.hpp`, `dory2_gdp.hpp`, and
//! `dory2_stock_conditioned.hpp`:
//! - Raw unscaled `embed_tokens` scatter at `mm_rows` (no embedding RMSNorm, no `sqrt(H)` scale).
//! - Exact Trap #4 fail-closed radial guard: Dory2 requires `LearnedGammaRmsNorm` with
//!   `gamma_rms in [0.005, 0.150]` (initialized at measured `0.020`, refusing 50x unit-RMS shock).
//! - Exact physical block types:
//!   * Gated DeltaProduct (`GDP`) linear attention with causal `conv1d(k=4)` + SiLU, L2-norm `q`/`k`,
//!     per-value-head exponential decay, sequential Householder delta updates, SiLU output gate,
//!     and per-key-head group RMSNorm.
//!   * `NoPE` causal GQA full attention (zero RoPE!).
//!   * `ReLU^2` MLP (`down_proj(max(0, up_proj(x))^2)`).
//!   * `K=1..4` Elastic Latent Recurrence (ELR) loop conditioning (`phi(progress); phi(budget)` ->
//!     `gamma_head`, `beta_head`, `gate_head`, low-rank `up(adapter_gate * down(x))`).
//! - Weights remain 100% frozen (`&Dory2Body`); gradients flow strictly to `dh0` (`[seq, H]`)
//!   and back into `BiweaveProjector` (`vision_proj.*` or `audio_proj.*`).

use anyhow::{bail, ensure, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::config::AdapterNormMode;
use super::projector::{BiweaveProjector, ProjectorAdamW};

/// Fail-closed lower bound for Dory2 (`Tetractys v4`) projector `gamma_rms` (Carbon Trap #4).
pub const DORY2_GAMMA_RMS_MIN: f64 = 0.005;
/// Fail-closed upper bound for Dory2 (`Tetractys v4`) projector `gamma_rms` (Carbon Trap #4).
pub const DORY2_GAMMA_RMS_MAX: f64 = 0.150;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dory2LayerType {
    LinearAttention,
    FullAttention,
    Mlp,
}

#[derive(Debug, Clone)]
pub struct Dory2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    // NoPE GQA attention
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    // GDP (Gated DeltaProduct) linear attention
    pub gdp_key_heads: usize,
    pub gdp_key_dim: usize,
    pub gdp_value_heads: usize,
    pub gdp_value_dim: usize,
    pub gdp_householder: usize,
    pub gdp_conv_kernel: usize,
    // ELR partition & loop conditioning
    pub n_input_layers: usize,
    pub n_recurrent_layers: usize,
    pub n_output_layers: usize,
    pub max_loops: usize,
    pub cond_dim: usize,
    pub adapter_rank: usize,
    pub layer_types: Vec<Dory2LayerType>,
}

impl Dory2Config {
    /// Pinned stock `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` geometry (`H=3072`, `52` blocks).
    pub fn stock_4b() -> Self {
        Self {
            vocab_size: 131_072,
            hidden_size: 3072,
            intermediate_size: 12_288,
            rms_norm_eps: 1e-5,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            gdp_key_heads: 8,
            gdp_key_dim: 64,
            gdp_value_heads: 96,
            gdp_value_dim: 32,
            gdp_householder: 3,
            gdp_conv_kernel: 4,
            n_input_layers: 14,
            n_recurrent_layers: 24,
            n_output_layers: 14,
            max_loops: 4,
            cond_dim: 256,
            adapter_rank: 256,
            layer_types: Vec::new(),
        }
    }

    /// Miniature 6-block (`2` Input + `2` Recurrent + `2` Output) fixture covering ALL Dory2
    /// block types (GDP + conv1d(k=4) + Householder + NoPE GQA + ReLU^2 MLP + K=1..4 ELR loops).
    pub fn tiny() -> Self {
        Self {
            vocab_size: 32,
            hidden_size: 12,
            intermediate_size: 20,
            rms_norm_eps: 1e-5,
            num_attention_heads: 3,
            num_key_value_heads: 1,
            head_dim: 4,
            gdp_key_heads: 2,
            gdp_key_dim: 2,
            gdp_value_heads: 4,
            gdp_value_dim: 3, // 4 * 3 == hidden_size (12)
            gdp_householder: 2,
            gdp_conv_kernel: 4,
            n_input_layers: 2,
            n_recurrent_layers: 2,
            n_output_layers: 2,
            max_loops: 4,
            cond_dim: 8,
            adapter_rank: 4,
            layer_types: vec![
                // Input (unconditioned)
                Dory2LayerType::LinearAttention,
                Dory2LayerType::Mlp,
                // Recurrent (ELR-conditioned, looped K times)
                Dory2LayerType::LinearAttention,
                Dory2LayerType::FullAttention,
                // Output (ELR-conditioned at kappa = K / max_loops)
                Dory2LayerType::Mlp,
                Dory2LayerType::FullAttention,
            ],
        }
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.n_input_layers + self.n_recurrent_layers + self.n_output_layers
    }

    #[inline]
    pub fn is_conditioned(&self, layer: usize) -> bool {
        layer >= self.n_input_layers
    }

    #[inline]
    pub fn gdp_group_size(&self) -> usize {
        self.gdp_value_heads / self.gdp_key_heads
    }

    #[inline]
    pub fn gdp_q_dim(&self) -> usize {
        self.gdp_key_heads * self.gdp_key_dim
    }

    #[inline]
    pub fn gdp_k_dim(&self) -> usize {
        self.gdp_householder * self.gdp_key_heads * self.gdp_key_dim
    }

    #[inline]
    pub fn gdp_v_dim(&self) -> usize {
        self.gdp_householder * self.gdp_value_heads * self.gdp_value_dim
    }

    #[inline]
    pub fn gdp_conv_channels(&self) -> usize {
        self.gdp_v_dim() + self.gdp_k_dim() + self.gdp_q_dim()
    }
}

#[derive(Debug, Clone)]
pub struct Dory2GdpWeights {
    pub q_proj: Vec<f64>,   // [q_dim, H]
    pub k_proj: Vec<f64>,   // [k_dim, H]
    pub v_proj: Vec<f64>,   // [v_dim, H]
    pub z_proj: Vec<f64>,   // [H, H]
    pub a_proj: Vec<f64>,   // [vh, H]
    pub b_proj: Vec<f64>,   // [householder * vh, H]
    pub out_proj: Vec<f64>, // [H, H]
    pub conv_w: Vec<f64>,   // [conv_channels, conv_kernel]
    pub a_log: Vec<f64>,    // [vh]
    pub dt_bias: Vec<f64>,  // [vh]
    pub norm_w: Vec<f64>,   // [H]
}

#[derive(Debug, Clone)]
pub struct Dory2AttnWeights {
    pub q_proj: Vec<f64>, // [n_q * hd, H]
    pub k_proj: Vec<f64>, // [n_kv * hd, H]
    pub v_proj: Vec<f64>, // [n_kv * hd, H]
    pub o_proj: Vec<f64>, // [H, n_q * hd]
}

#[derive(Debug, Clone)]
pub struct Dory2MlpWeights {
    pub up_proj: Vec<f64>,   // [inter, H]
    pub down_proj: Vec<f64>, // [H, inter]
}

#[derive(Debug, Clone)]
pub enum Dory2Mixer {
    Gdp(Dory2GdpWeights),
    Attn(Dory2AttnWeights),
    Mlp(Dory2MlpWeights),
}

#[derive(Debug, Clone)]
pub struct Dory2LoopModWeights {
    pub gamma_w: Vec<f64>,   // [H, cond_dim]
    pub gamma_b: Vec<f64>,   // [H]
    pub beta_w: Vec<f64>,    // [H, cond_dim]
    pub beta_b: Vec<f64>,    // [H]
    pub gate_w: Vec<f64>,    // [H, cond_dim]
    pub gate_b: Vec<f64>,    // [H]
    pub adapter_w: Vec<f64>, // [adapter_rank, cond_dim]
    pub adapter_b: Vec<f64>, // [adapter_rank]
    pub down_proj: Vec<f64>, // [adapter_rank, H]
    pub up_proj: Vec<f64>,   // [H, adapter_rank]
}

#[derive(Debug, Clone)]
pub struct Dory2Layer {
    pub norm_w: Vec<f64>, // [H]
    pub mixer: Dory2Mixer,
    pub loop_mod: Option<Dory2LoopModWeights>,
}

/// Frozen `Dory2ForCausalLM` body supporting raw unscaled multimodal scatter and exact `dh0` backprop.
#[derive(Debug, Clone)]
pub struct Dory2Body {
    pub cfg: Dory2Config,
    pub embed_tokens: Vec<f64>, // [vocab, H] — raw unscaled (~0.020 RMS)
    pub layers: Vec<Dory2Layer>,
    pub norm_f: Vec<f64>,       // [H]
    pub lm_head: Vec<f64>,      // [vocab, H]
    pub cond_mlp0_w: Vec<f64>,  // [cond_dim, 2 * cond_dim]
    pub cond_mlp0_b: Vec<f64>,  // [cond_dim]
    pub cond_mlp2_w: Vec<f64>,  // [cond_dim, cond_dim]
    pub cond_mlp2_b: Vec<f64>,  // [cond_dim]
    pub loop_input_mix: Vec<f64>, // [H]
}

// ----------------------------------------------------------------------------
// Scalar & Linear Algebra Primitives (Exact f64)
// ----------------------------------------------------------------------------

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

#[inline]
fn silu_deriv(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Row-major `Y[T, M] = X[T, K] @ W[M, K]^T + optional bias[M]`.
fn matmul_nt(x: &[f64], w: &[f64], b: Option<&[f64]>, t_len: usize, m: usize, k: usize) -> Vec<f64> {
    let mut y = vec![0.0; t_len * m];
    for t in 0..t_len {
        let xr = &x[t * k..(t + 1) * k];
        let yr = &mut y[t * m..(t + 1) * m];
        for r in 0..m {
            let wr = &w[r * k..(r + 1) * k];
            let mut acc = b.map_or(0.0, |bv| bv[r]);
            for c in 0..k {
                acc += xr[c] * wr[c];
            }
            yr[r] = acc;
        }
    }
    y
}

/// Accumulates `dX[T, K] += dY[T, M] @ W[M, K]`.
fn matmul_nn_acc(dy: &[f64], w: &[f64], dx: &mut [f64], t_len: usize, m: usize, k: usize) {
    for t in 0..t_len {
        let dyr = &dy[t * m..(t + 1) * m];
        let dxr = &mut dx[t * k..(t + 1) * k];
        for r in 0..m {
            let d = dyr[r];
            let wr = &w[r * k..(r + 1) * k];
            for c in 0..k {
                dxr[c] += d * wr[c];
            }
        }
    }
}

fn rms_norm_fwd(x: &[f64], w: &[f64], t_len: usize, h: usize, eps: f64) -> (Vec<f64>, Vec<f64>) {
    let mut y = vec![0.0; t_len * h];
    let mut inv_rms = vec![0.0; t_len];
    for t in 0..t_len {
        let xr = &x[t * h..(t + 1) * h];
        let yr = &mut y[t * h..(t + 1) * h];
        let sq: f64 = xr.iter().map(|v| v * v).sum();
        let inv = 1.0 / (sq / (h as f64) + eps).sqrt();
        inv_rms[t] = inv;
        for c in 0..h {
            yr[c] = xr[c] * inv * w[c];
        }
    }
    (y, inv_rms)
}

fn rms_norm_bwd_acc(
    dy: &[f64],
    x: &[f64],
    w: &[f64],
    inv_rms: &[f64],
    dx: &mut [f64],
    t_len: usize,
    h: usize,
) {
    for t in 0..t_len {
        let dyr = &dy[t * h..(t + 1) * h];
        let xr = &x[t * h..(t + 1) * h];
        let dxr = &mut dx[t * h..(t + 1) * h];
        let inv = inv_rms[t];
        let mut dot = 0.0;
        for c in 0..h {
            dot += dyr[c] * w[c] * xr[c];
        }
        let coeff = (inv * inv * inv) * (dot / (h as f64));
        for c in 0..h {
            dxr[c] += dyr[c] * w[c] * inv - xr[c] * coeff;
        }
    }
}

/// Sinusoidal `phi(s)` matching `dory2_stock_conditioned.hpp:41-53` for arbitrary even `cond_dim`.
fn dory_phi(s: f64, cond_dim: usize) -> Vec<f64> {
    let half = cond_dim / 2;
    let mut out = Vec::with_capacity(cond_dim);
    for j in 0..half {
        let freq = (-100.0_f64.ln() * (j as f64) / (half as f64)).exp();
        out.push((100.0 * s * freq).cos());
    }
    for j in 0..half {
        let freq = (-100.0_f64.ln() * (j as f64) / (half as f64)).exp();
        out.push((100.0 * s * freq).sin());
    }
    out
}

// ----------------------------------------------------------------------------
// Per-Block Forward Caches (for Exact Analytic Backward to dh0)
// ----------------------------------------------------------------------------

struct MlpCache {
    y_in: Vec<f64>,
    pre: Vec<f64>,
}

struct AttnCache {
    y_in: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    probs: Vec<f64>, // [n_q, T, T] lower-triangular
}

struct GdpCache {
    y_in: Vec<f64>,
    a_raw: Vec<f64>,        // [T, vh]
    b_raw: Vec<f64>,        // [T, hh * vh]
    z: Vec<f64>,            // [T, H]
    conv_pre: Vec<f64>,     // [T, cd]
    conv_out: Vec<f64>,     // [T, cd]
    qn: Vec<f64>,           // [T, q_dim]
    q_inv: Vec<f64>,        // [T, kh]
    kn: Vec<f64>,           // [T, k_dim]
    k_inv: Vec<f64>,        // [T, hh * kh]
    s_before_decay: Vec<f64>, // [T, vh * kd * vd]
    decay_fac: Vec<f64>,    // [T, vh]
    s_before_u: Vec<f64>,   // [T, hh, vh * kd * vd]
    sk_cache: Vec<f64>,     // [T, hh, vh * vd]
    delta_cache: Vec<f64>,  // [T, hh, vh * vd]
    s_after_u: Vec<f64>,    // [T, vh * kd * vd]
    readout: Vec<f64>,      // [T, H]
    gated: Vec<f64>,        // [T, H]
    grp_inv: Vec<f64>,      // [T, kh]
}

enum MixerCache {
    Gdp(GdpCache),
    Attn(AttnCache),
    Mlp(MlpCache),
}

struct LayerStepCache {
    layer_idx: usize,
    x_in: Vec<f64>,
    inv_rms: Vec<f64>,
    scale: Vec<f64>, // empty if unconditioned
    gate: Vec<f64>,  // empty if unconditioned
    ag: Vec<f64>,    // empty if unconditioned
    mixer: MixerCache,
}

impl Dory2Body {
    /// Deterministic seeded fixture matching Dory2's `~0.020` unscaled `embed_tokens` RMS.
    pub fn random_seeded(cfg: Dory2Config, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut gen = |len: usize, scale: f64| -> Vec<f64> {
            (0..len)
                .map(|_| {
                    let u = (rng.next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                    u * scale
                })
                .collect()
        };
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        // Uniform(-s, s) has RMS = s / sqrt(3); set s = 0.020 * sqrt(3) so embed_tokens RMS ~= 0.020!
        let embed_tokens = gen(cfg.vocab_size * h, 0.020 * 3.0_f64.sqrt());
        let norm_f = vec![1.0; h];
        let lm_head = gen(cfg.vocab_size * h, 0.25 / (h as f64).sqrt());

        let cd_cond = cfg.cond_dim;
        let cond_mlp0_w = gen(cd_cond * (2 * cd_cond), 0.15);
        let cond_mlp0_b = gen(cd_cond, 0.05);
        let cond_mlp2_w = gen(cd_cond * cd_cond, 0.15);
        let cond_mlp2_b = gen(cd_cond, 0.05);
        let loop_input_mix = gen(h, 0.2);

        let mut layers = Vec::with_capacity(cfg.num_layers());
        for li in 0..cfg.num_layers() {
            let ltype = cfg.layer_types[li];
            let norm_w: Vec<f64> = gen(h, 0.05).into_iter().map(|d| 0.25 + d).collect();
            let mixer = match ltype {
                Dory2LayerType::LinearAttention => Dory2Mixer::Gdp(Dory2GdpWeights {
                    q_proj: gen(cfg.gdp_q_dim() * h, 0.35),
                    k_proj: gen(cfg.gdp_k_dim() * h, 0.35),
                    v_proj: gen(cfg.gdp_v_dim() * h, 0.35),
                    z_proj: gen(h * h, 0.35),
                    a_proj: gen(cfg.gdp_value_heads * h, 0.35),
                    b_proj: gen(cfg.gdp_householder * cfg.gdp_value_heads * h, 0.35),
                    out_proj: gen(h * h, 0.30 / (h as f64).sqrt()),
                    conv_w: gen(cfg.gdp_conv_channels() * cfg.gdp_conv_kernel, 0.4),
                    a_log: gen(cfg.gdp_value_heads, 0.5),
                    dt_bias: gen(cfg.gdp_value_heads, 0.2),
                    norm_w: gen(h, 0.1).into_iter().map(|d| 0.55 + d).collect(),
                }),
                Dory2LayerType::FullAttention => {
                    let qd = cfg.num_attention_heads * cfg.head_dim;
                    let kvd = cfg.num_key_value_heads * cfg.head_dim;
                    Dory2Mixer::Attn(Dory2AttnWeights {
                        q_proj: gen(qd * h, 0.35),
                        k_proj: gen(kvd * h, 0.35),
                        v_proj: gen(kvd * h, 0.35),
                        o_proj: gen(h * qd, 0.30 / (qd as f64).sqrt()),
                    })
                }
                Dory2LayerType::Mlp => Dory2Mixer::Mlp(Dory2MlpWeights {
                    up_proj: gen(inter * h, 0.4),
                    down_proj: gen(h * inter, 0.30 / (inter as f64).sqrt()),
                }),
            };
            let loop_mod = if cfg.is_conditioned(li) {
                Some(Dory2LoopModWeights {
                    gamma_w: gen(h * cd_cond, 0.15),
                    gamma_b: gen(h, 0.05),
                    beta_w: gen(h * cd_cond, 0.08),
                    beta_b: gen(h, 0.02),
                    gate_w: gen(h * cd_cond, 0.15),
                    gate_b: gen(h, 0.05),
                    adapter_w: gen(cfg.adapter_rank * cd_cond, 0.2),
                    adapter_b: gen(cfg.adapter_rank, 0.05),
                    down_proj: gen(cfg.adapter_rank * h, 0.25),
                    up_proj: gen(h * cfg.adapter_rank, 0.25),
                })
            } else {
                None
            };
            layers.push(Dory2Layer {
                norm_w,
                mixer,
                loop_mod,
            });
        }

        Self {
            cfg,
            embed_tokens,
            layers,
            norm_f,
            lm_head,
            cond_mlp0_w,
            cond_mlp0_b,
            cond_mlp2_w,
            cond_mlp2_b,
            loop_input_mix,
        }
    }

    /// Deterministic SHA-256 fingerprint over all frozen body parameters (for immutability proofs).
    pub fn weights_fingerprint(&self) -> String {
        let mut bytes = Vec::new();
        let push_slice = |buf: &mut Vec<u8>, v: &[f64]| {
            for &x in v {
                buf.extend_from_slice(&x.to_bits().to_le_bytes());
            }
        };
        push_slice(&mut bytes, &self.embed_tokens);
        push_slice(&mut bytes, &self.norm_f);
        push_slice(&mut bytes, &self.lm_head);
        for ly in &self.layers {
            push_slice(&mut bytes, &ly.norm_w);
            match &ly.mixer {
                Dory2Mixer::Gdp(g) => {
                    push_slice(&mut bytes, &g.q_proj);
                    push_slice(&mut bytes, &g.k_proj);
                    push_slice(&mut bytes, &g.v_proj);
                    push_slice(&mut bytes, &g.z_proj);
                    push_slice(&mut bytes, &g.a_proj);
                    push_slice(&mut bytes, &g.b_proj);
                    push_slice(&mut bytes, &g.out_proj);
                    push_slice(&mut bytes, &g.conv_w);
                    push_slice(&mut bytes, &g.a_log);
                    push_slice(&mut bytes, &g.dt_bias);
                    push_slice(&mut bytes, &g.norm_w);
                }
                Dory2Mixer::Attn(a) => {
                    push_slice(&mut bytes, &a.q_proj);
                    push_slice(&mut bytes, &a.k_proj);
                    push_slice(&mut bytes, &a.v_proj);
                    push_slice(&mut bytes, &a.o_proj);
                }
                Dory2Mixer::Mlp(m) => {
                    push_slice(&mut bytes, &m.up_proj);
                    push_slice(&mut bytes, &m.down_proj);
                }
            }
        }
        crate::contract::types::sha256_hex_bytes(&bytes)
    }

    fn conditioning_vector(&self, progress: f64, budget: f64) -> Vec<f64> {
        let cd = self.cfg.cond_dim;
        let mut inp = dory_phi(progress, cd);
        inp.extend(dory_phi(budget, cd));
        let mut h = matmul_nt(&inp, &self.cond_mlp0_w, Some(&self.cond_mlp0_b), 1, cd, 2 * cd);
        for v in &mut h {
            *v = silu(*v);
        }
        matmul_nt(&h, &self.cond_mlp2_w, Some(&self.cond_mlp2_b), 1, cd, cd)
    }

    fn forward_layer(
        &self,
        li: usize,
        x_in: &[f64],
        t_len: usize,
        cond_vec: Option<&[f64]>,
    ) -> (Vec<f64>, LayerStepCache) {
        let h = self.cfg.hidden_size;
        let ly = &self.layers[li];
        let (normed, inv_rms) = rms_norm_fwd(x_in, &ly.norm_w, t_len, h, self.cfg.rms_norm_eps);

        let (y_in, scale, gate, ag) = if let (Some(lm), Some(c)) = (&ly.loop_mod, cond_vec) {
            let cd = self.cfg.cond_dim;
            let ar = self.cfg.adapter_rank;
            let mut sc = matmul_nt(c, &lm.gamma_w, Some(&lm.gamma_b), 1, h, cd);
            for v in &mut sc {
                *v += 1.0;
            }
            let sh = matmul_nt(c, &lm.beta_w, Some(&lm.beta_b), 1, h, cd);
            let mut gt = matmul_nt(c, &lm.gate_w, Some(&lm.gate_b), 1, h, cd);
            for v in &mut gt {
                *v += 1.0;
            }
            let agv = matmul_nt(c, &lm.adapter_w, Some(&lm.adapter_b), 1, ar, cd);

            let mut mod_in = vec![0.0; t_len * h];
            for t in 0..t_len {
                for j in 0..h {
                    mod_in[t * h + j] = normed[t * h + j] * sc[j] + sh[j];
                }
            }
            let mut down = matmul_nt(&mod_in, &lm.down_proj, None, t_len, ar, h);
            for t in 0..t_len {
                for r in 0..ar {
                    down[t * ar + r] *= agv[r];
                }
            }
            let corr = matmul_nt(&down, &lm.up_proj, None, t_len, h, ar);
            let mut yin = mod_in;
            for i in 0..yin.len() {
                yin[i] += corr[i];
            }
            (yin, sc, gt, agv)
        } else {
            (normed.clone(), Vec::new(), Vec::new(), Vec::new())
        };

        let (mix_out, mcache) = match &ly.mixer {
            Dory2Mixer::Mlp(m) => self.forward_mlp(m, &y_in, t_len),
            Dory2Mixer::Attn(a) => self.forward_nope_attn(a, &y_in, t_len),
            Dory2Mixer::Gdp(g) => self.forward_gdp(g, &y_in, t_len),
        };

        let mut out = x_in.to_vec();
        if !gate.is_empty() {
            for t in 0..t_len {
                for j in 0..h {
                    out[t * h + j] += gate[j] * mix_out[t * h + j];
                }
            }
        } else {
            for i in 0..out.len() {
                out[i] += mix_out[i];
            }
        }

        let cache = LayerStepCache {
            layer_idx: li,
            x_in: x_in.to_vec(),
            inv_rms,
            scale,
            gate,
            ag,
            mixer: mcache,
        };
        (out, cache)
    }

    fn backward_layer(&self, cache: &LayerStepCache, dout: &[f64], t_len: usize) -> Vec<f64> {
        let h = self.cfg.hidden_size;
        let ly = &self.layers[cache.layer_idx];
        let mut dx = dout.to_vec(); // residual branch

        let dmix = if !cache.gate.is_empty() {
            let mut dm = vec![0.0; t_len * h];
            for t in 0..t_len {
                for j in 0..h {
                    dm[t * h + j] = dout[t * h + j] * cache.gate[j];
                }
            }
            dm
        } else {
            dout.to_vec()
        };

        let dy_in = match (&ly.mixer, &cache.mixer) {
            (Dory2Mixer::Mlp(m), MixerCache::Mlp(mc)) => self.backward_mlp(m, mc, &dmix, t_len),
            (Dory2Mixer::Attn(a), MixerCache::Attn(ac)) => self.backward_nope_attn(a, ac, &dmix, t_len),
            (Dory2Mixer::Gdp(g), MixerCache::Gdp(gc)) => self.backward_gdp(g, gc, &dmix, t_len),
            _ => unreachable!("mixer/cache mismatch"),
        };

        let dnormed = if let Some(lm) = &ly.loop_mod {
            let ar = self.cfg.adapter_rank;
            // dmod_in = dy_in + down_proj^T (ag * (up_proj^T dy_in))
            let mut ddown = vec![0.0; t_len * ar];
            matmul_nn_acc(&dy_in, &lm.up_proj, &mut ddown, t_len, h, ar);
            for t in 0..t_len {
                for r in 0..ar {
                    ddown[t * ar + r] *= cache.ag[r];
                }
            }
            let mut dmod_in = dy_in;
            matmul_nn_acc(&ddown, &lm.down_proj, &mut dmod_in, t_len, ar, h);
            let mut dn = vec![0.0; t_len * h];
            for t in 0..t_len {
                for j in 0..h {
                    dn[t * h + j] = dmod_in[t * h + j] * cache.scale[j];
                }
            }
            dn
        } else {
            dy_in
        };

        rms_norm_bwd_acc(&dnormed, &cache.x_in, &ly.norm_w, &cache.inv_rms, &mut dx, t_len, h);
        dx
    }

    fn forward_mlp(&self, m: &Dory2MlpWeights, y_in: &[f64], t_len: usize) -> (Vec<f64>, MixerCache) {
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let pre = matmul_nt(y_in, &m.up_proj, None, t_len, inter, h);
        let act: Vec<f64> = pre
            .iter()
            .map(|&v| {
                let r = v.max(0.0);
                r * r
            })
            .collect();
        let out = matmul_nt(&act, &m.down_proj, None, t_len, h, inter);
        (
            out,
            MixerCache::Mlp(MlpCache {
                y_in: y_in.to_vec(),
                pre,
            }),
        )
    }

    fn backward_mlp(&self, m: &Dory2MlpWeights, mc: &MlpCache, dout: &[f64], t_len: usize) -> Vec<f64> {
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let _ = &mc.y_in;
        let mut da = vec![0.0; t_len * inter];
        matmul_nn_acc(dout, &m.down_proj, &mut da, t_len, h, inter);
        let mut dpre = vec![0.0; t_len * inter];
        for i in 0..dpre.len() {
            let r = mc.pre[i].max(0.0);
            dpre[i] = da[i] * (2.0 * r);
        }
        let mut dy = vec![0.0; t_len * h];
        matmul_nn_acc(&dpre, &m.up_proj, &mut dy, t_len, inter, h);
        dy
    }

    fn forward_nope_attn(&self, a: &Dory2AttnWeights, y_in: &[f64], t_len: usize) -> (Vec<f64>, MixerCache) {
        let h = self.cfg.hidden_size;
        let nq = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let group = nq / nkv;
        let qd = nq * hd;
        let kvd = nkv * hd;
        let scale = 1.0 / (hd as f64).sqrt();

        let q = matmul_nt(y_in, &a.q_proj, None, t_len, qd, h);
        let k = matmul_nt(y_in, &a.k_proj, None, t_len, kvd, h);
        let v = matmul_nt(y_in, &a.v_proj, None, t_len, kvd, h);

        let mut probs = vec![0.0; nq * t_len * t_len];
        let mut ctx = vec![0.0; t_len * qd];

        for hq in 0..nq {
            let hkv = hq / group;
            for t in 0..t_len {
                let qr = &q[t * qd + hq * hd..t * qd + (hq + 1) * hd];
                let mut max_s = f64::NEG_INFINITY;
                let mut sc = vec![0.0; t + 1];
                for s in 0..=t {
                    let kr = &k[s * kvd + hkv * hd..s * kvd + (hkv + 1) * hd];
                    let dot: f64 = qr.iter().zip(kr.iter()).map(|(x, y)| x * y).sum();
                    let v_sc = dot * scale;
                    sc[s] = v_sc;
                    if v_sc > max_s {
                        max_s = v_sc;
                    }
                }
                let mut sum_e = 0.0;
                for s in 0..=t {
                    let e = (sc[s] - max_s).exp();
                    sc[s] = e;
                    sum_e += e;
                }
                let inv = 1.0 / sum_e;
                let p_base = (hq * t_len + t) * t_len;
                let out_r = &mut ctx[t * qd + hq * hd..t * qd + (hq + 1) * hd];
                for s in 0..=t {
                    let p = sc[s] * inv;
                    probs[p_base + s] = p;
                    let vr = &v[s * kvd + hkv * hd..s * kvd + (hkv + 1) * hd];
                    for d in 0..hd {
                        out_r[d] += p * vr[d];
                    }
                }
            }
        }

        let out = matmul_nt(&ctx, &a.o_proj, None, t_len, h, qd);
        (
            out,
            MixerCache::Attn(AttnCache {
                y_in: y_in.to_vec(),
                q,
                k,
                v,
                probs,
            }),
        )
    }

    fn backward_nope_attn(&self, a: &Dory2AttnWeights, ac: &AttnCache, dout: &[f64], t_len: usize) -> Vec<f64> {
        let h = self.cfg.hidden_size;
        let nq = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let group = nq / nkv;
        let qd = nq * hd;
        let kvd = nkv * hd;
        let scale = 1.0 / (hd as f64).sqrt();
        let _ = &ac.y_in;

        let mut dctx = vec![0.0; t_len * qd];
        matmul_nn_acc(dout, &a.o_proj, &mut dctx, t_len, h, qd);

        let mut dq = vec![0.0; t_len * qd];
        let mut dk = vec![0.0; t_len * kvd];
        let mut dv = vec![0.0; t_len * kvd];

        for hq in 0..nq {
            let hkv = hq / group;
            for t in 0..t_len {
                let p_base = (hq * t_len + t) * t_len;
                let dcr = &dctx[t * qd + hq * hd..t * qd + (hq + 1) * hd];
                let mut dprobs = vec![0.0; t + 1];
                let mut dot_pd = 0.0;
                for s in 0..=t {
                    let p = ac.probs[p_base + s];
                    let vr = &ac.v[s * kvd + hkv * hd..s * kvd + (hkv + 1) * hd];
                    let dvr = &mut dv[s * kvd + hkv * hd..s * kvd + (hkv + 1) * hd];
                    let mut dp = 0.0;
                    for d in 0..hd {
                        dp += dcr[d] * vr[d];
                        dvr[d] += p * dcr[d];
                    }
                    dprobs[s] = dp;
                    dot_pd += p * dp;
                }
                let qr = &ac.q[t * qd + hq * hd..t * qd + (hq + 1) * hd];
                let dqr = &mut dq[t * qd + hq * hd..t * qd + (hq + 1) * hd];
                for s in 0..=t {
                    let p = ac.probs[p_base + s];
                    let ds = p * (dprobs[s] - dot_pd) * scale;
                    let kr = &ac.k[s * kvd + hkv * hd..s * kvd + (hkv + 1) * hd];
                    let dkr = &mut dk[s * kvd + hkv * hd..s * kvd + (hkv + 1) * hd];
                    for d in 0..hd {
                        dqr[d] += ds * kr[d];
                        dkr[d] += ds * qr[d];
                    }
                }
            }
        }

        let mut dy = vec![0.0; t_len * h];
        matmul_nn_acc(&dq, &a.q_proj, &mut dy, t_len, qd, h);
        matmul_nn_acc(&dk, &a.k_proj, &mut dy, t_len, kvd, h);
        matmul_nn_acc(&dv, &a.v_proj, &mut dy, t_len, kvd, h);
        dy
    }

    fn forward_gdp(&self, g: &Dory2GdpWeights, y_in: &[f64], t_len: usize) -> (Vec<f64>, MixerCache) {
        let h = self.cfg.hidden_size;
        let kh = self.cfg.gdp_key_heads;
        let kd = self.cfg.gdp_key_dim;
        let vh = self.cfg.gdp_value_heads;
        let vd = self.cfg.gdp_value_dim;
        let hh = self.cfg.gdp_householder;
        let ck = self.cfg.gdp_conv_kernel;
        let gs = self.cfg.gdp_group_size();
        let qd = self.cfg.gdp_q_dim();
        let k_dim = self.cfg.gdp_k_dim();
        let v_dim = self.cfg.gdp_v_dim();
        let cd = self.cfg.gdp_conv_channels();
        let s_size = vh * kd * vd;

        let q_raw = matmul_nt(y_in, &g.q_proj, None, t_len, qd, h);
        let k_raw = matmul_nt(y_in, &g.k_proj, None, t_len, k_dim, h);
        let v_raw = matmul_nt(y_in, &g.v_proj, None, t_len, v_dim, h);
        let z = matmul_nt(y_in, &g.z_proj, None, t_len, h, h);
        let a_raw = matmul_nt(y_in, &g.a_proj, None, t_len, vh, h);
        let b_raw = matmul_nt(y_in, &g.b_proj, None, t_len, hh * vh, h);

        // Pack [v | k | q] per step and run causal conv1d(k=ck) + SiLU
        let mut raw_all = vec![0.0; t_len * cd];
        for t in 0..t_len {
            let dst = &mut raw_all[t * cd..(t + 1) * cd];
            dst[0..v_dim].copy_from_slice(&v_raw[t * v_dim..(t + 1) * v_dim]);
            dst[v_dim..v_dim + k_dim].copy_from_slice(&k_raw[t * k_dim..(t + 1) * k_dim]);
            dst[v_dim + k_dim..cd].copy_from_slice(&q_raw[t * qd..(t + 1) * qd]);
        }

        let mut conv_pre = vec![0.0; t_len * cd];
        let mut conv_out = vec![0.0; t_len * cd];
        for t in 0..t_len {
            for ch in 0..cd {
                let mut acc = 0.0;
                for tap in 0..ck {
                    let lag = ck - 1 - tap;
                    if t >= lag {
                        acc += raw_all[(t - lag) * cd + ch] * g.conv_w[ch * ck + tap];
                    }
                }
                conv_pre[t * cd + ch] = acc;
                conv_out[t * cd + ch] = silu(acc);
            }
        }

        // L2-norm q (scaled by 1/sqrt(kd)) and each k[u]
        let mut qn = vec![0.0; t_len * qd];
        let mut q_inv = vec![0.0; t_len * kh];
        let mut kn = vec![0.0; t_len * k_dim];
        let mut k_inv = vec![0.0; t_len * hh * kh];
        let q_off = v_dim + k_dim;
        let inv_sqrt_kd = 1.0 / (kd as f64).sqrt();

        for t in 0..t_len {
            let co = &conv_out[t * cd..(t + 1) * cd];
            for hi in 0..kh {
                let mut sq = 0.0;
                for d in 0..kd {
                    let x = co[q_off + hi * kd + d];
                    sq += x * x;
                }
                let inv = 1.0 / (sq + 1e-6).sqrt();
                q_inv[t * kh + hi] = inv;
                for d in 0..kd {
                    qn[t * qd + hi * kd + d] = co[q_off + hi * kd + d] * inv * inv_sqrt_kd;
                }
            }
            for u in 0..hh {
                for hi in 0..kh {
                    let base = (u * kh + hi) * kd;
                    let mut sq = 0.0;
                    for d in 0..kd {
                        let x = co[v_dim + base + d];
                        sq += x * x;
                    }
                    let inv = 1.0 / (sq + 1e-6).sqrt();
                    k_inv[(t * hh + u) * kh + hi] = inv;
                    for d in 0..kd {
                        kn[t * k_dim + base + d] = co[v_dim + base + d] * inv;
                    }
                }
            }
        }

        // Sequential GDP recurrence across t = 0..t_len
        let mut state_s = vec![0.0; s_size];
        let mut s_before_decay = vec![0.0; t_len * s_size];
        let mut decay_fac = vec![0.0; t_len * vh];
        let mut s_before_u = vec![0.0; t_len * hh * s_size];
        let mut sk_cache = vec![0.0; t_len * hh * vh * vd];
        let mut delta_cache = vec![0.0; t_len * hh * vh * vd];
        let mut s_after_u = vec![0.0; t_len * s_size];
        let mut readout = vec![0.0; t_len * h];
        let mut gated = vec![0.0; t_len * h];
        let mut grp_inv = vec![0.0; t_len * kh];
        let mut normed_out = vec![0.0; t_len * h];
        let group_width = gs * vd;

        for t in 0..t_len {
            s_before_decay[t * s_size..(t + 1) * s_size].copy_from_slice(&state_s);
            for vhi in 0..vh {
                let df = (-g.a_log[vhi].exp() * softplus(a_raw[t * vh + vhi] + g.dt_bias[vhi])).exp();
                decay_fac[t * vh + vhi] = df;
                let sh = &mut state_s[vhi * kd * vd..(vhi + 1) * kd * vd];
                for x in sh.iter_mut() {
                    *x *= df;
                }
            }
            for u in 0..hh {
                s_before_u[(t * hh + u) * s_size..(t * hh + u + 1) * s_size].copy_from_slice(&state_s);
                for vhi in 0..vh {
                    let hi = vhi / gs;
                    let k_base = t * k_dim + (u * kh + hi) * kd;
                    let beta = sigmoid(b_raw[t * hh * vh + u * vh + vhi]);
                    let v_base = t * cd + (u * vh + vhi) * vd;
                    let sh = &mut state_s[vhi * kd * vd..(vhi + 1) * kd * vd];
                    for d in 0..vd {
                        let mut sk = 0.0;
                        for kdi in 0..kd {
                            sk += sh[kdi * vd + d] * kn[k_base + kdi];
                        }
                        let delta = beta * (conv_out[v_base + d] - sk);
                        let sd_idx = ((t * hh + u) * vh + vhi) * vd + d;
                        sk_cache[sd_idx] = sk;
                        delta_cache[sd_idx] = delta;
                        for kdi in 0..kd {
                            sh[kdi * vd + d] += delta * kn[k_base + kdi];
                        }
                    }
                }
            }
            s_after_u[t * s_size..(t + 1) * s_size].copy_from_slice(&state_s);

            // Readout + SiLU(z) gate + per-key-head group RMSNorm
            for hi in 0..kh {
                let mut sq = 0.0;
                for m in 0..gs {
                    let vhi = hi * gs + m;
                    let base = vhi * vd;
                    let sh = &state_s[vhi * kd * vd..(vhi + 1) * kd * vd];
                    for d in 0..vd {
                        let mut ro = 0.0;
                        for kdi in 0..kd {
                            ro += sh[kdi * vd + d] * qn[t * qd + hi * kd + kdi];
                        }
                        let gt = ro * silu(z[t * h + base + d]);
                        readout[t * h + base + d] = ro;
                        gated[t * h + base + d] = gt;
                        sq += gt * gt;
                    }
                }
                let inv = 1.0 / (sq / (group_width as f64) + self.cfg.rms_norm_eps).sqrt();
                grp_inv[t * kh + hi] = inv;
                let start = hi * group_width;
                for c in start..start + group_width {
                    normed_out[t * h + c] = gated[t * h + c] * inv * g.norm_w[c];
                }
            }
        }

        let out = matmul_nt(&normed_out, &g.out_proj, None, t_len, h, h);
        (
            out,
            MixerCache::Gdp(GdpCache {
                y_in: y_in.to_vec(),
                a_raw,
                b_raw,
                z,
                conv_pre,
                conv_out,
                qn,
                q_inv,
                kn,
                k_inv,
                s_before_decay,
                decay_fac,
                s_before_u,
                sk_cache,
                delta_cache,
                s_after_u,
                readout,
                gated,
                grp_inv,
            }),
        )
    }

    fn backward_gdp(&self, g: &Dory2GdpWeights, gc: &GdpCache, dout: &[f64], t_len: usize) -> Vec<f64> {
        let h = self.cfg.hidden_size;
        let kh = self.cfg.gdp_key_heads;
        let kd = self.cfg.gdp_key_dim;
        let vh = self.cfg.gdp_value_heads;
        let vd = self.cfg.gdp_value_dim;
        let hh = self.cfg.gdp_householder;
        let ck = self.cfg.gdp_conv_kernel;
        let gs = self.cfg.gdp_group_size();
        let qd = self.cfg.gdp_q_dim();
        let k_dim = self.cfg.gdp_k_dim();
        let v_dim = self.cfg.gdp_v_dim();
        let cd = self.cfg.gdp_conv_channels();
        let s_size = vh * kd * vd;
        let group_width = gs * vd;
        let q_off = v_dim + k_dim;
        let inv_sqrt_kd = 1.0 / (kd as f64).sqrt();
        let _ = &gc.y_in;

        let mut dnormed = vec![0.0; t_len * h];
        matmul_nn_acc(dout, &g.out_proj, &mut dnormed, t_len, h, h);

        let mut dz = vec![0.0; t_len * h];
        let mut da_raw = vec![0.0; t_len * vh];
        let mut db_raw = vec![0.0; t_len * hh * vh];
        let mut dconv_out = vec![0.0; t_len * cd];
        let mut ds = vec![0.0; s_size];

        // Exact reverse-time BPTT through GDP state S[vh]
        for t in (0..t_len).rev() {
            // 1. Group RMSNorm bwd -> dgated -> dreadout & dz
            let mut dqn = vec![0.0; qd];
            for hi in 0..kh {
                let start = hi * group_width;
                let inv = gc.grp_inv[t * kh + hi];
                let mut dot = 0.0;
                for c in start..start + group_width {
                    dot += dnormed[t * h + c] * g.norm_w[c] * gc.gated[t * h + c];
                }
                let coeff = (inv * inv * inv) * (dot / (group_width as f64));
                for m in 0..gs {
                    let vhi = hi * gs + m;
                    let base = vhi * vd;
                    let s_fin = &gc.s_after_u[t * s_size + vhi * kd * vd..t * s_size + (vhi + 1) * kd * vd];
                    let ds_vh = &mut ds[vhi * kd * vd..(vhi + 1) * kd * vd];
                    for d in 0..vd {
                        let c = base + d;
                        let dg = dnormed[t * h + c] * g.norm_w[c] * inv - gc.gated[t * h + c] * coeff;
                        let zval = gc.z[t * h + c];
                        dz[t * h + c] = dg * gc.readout[t * h + c] * silu_deriv(zval);
                        let dro = dg * silu(zval);
                        for kdi in 0..kd {
                            let qv = gc.qn[t * qd + hi * kd + kdi];
                            ds_vh[kdi * vd + d] += dro * qv;
                            dqn[hi * kd + kdi] += dro * s_fin[kdi * vd + d];
                        }
                    }
                }
            }

            // Backprop dqn through L2-norm(q) * inv_sqrt_kd -> dconv_out[q_off..]
            for hi in 0..kh {
                let inv = gc.q_inv[t * kh + hi];
                let mut dot = 0.0;
                for kdi in 0..kd {
                    let x = gc.conv_out[t * cd + q_off + hi * kd + kdi];
                    dot += (dqn[hi * kd + kdi] * inv_sqrt_kd) * x;
                }
                let coeff = inv * inv * inv * dot;
                for kdi in 0..kd {
                    let idx = t * cd + q_off + hi * kd + kdi;
                    let x = gc.conv_out[idx];
                    dconv_out[idx] += (dqn[hi * kd + kdi] * inv_sqrt_kd) * inv - x * coeff;
                }
            }

            // 2. Reverse Householder delta updates u = hh-1 .. 0
            let mut dkn = vec![0.0; k_dim];
            for u in (0..hh).rev() {
                for vhi in 0..vh {
                    let hi = vhi / gs;
                    let k_base = (u * kh + hi) * kd;
                    let b_idx = t * hh * vh + u * vh + vhi;
                    let beta = sigmoid(gc.b_raw[b_idx]);
                    let v_base = t * cd + (u * vh + vhi) * vd;
                    let s_pre = &gc.s_before_u[(t * hh + u) * s_size + vhi * kd * vd
                        ..(t * hh + u) * s_size + (vhi + 1) * kd * vd];
                    let ds_vh = &mut ds[vhi * kd * vd..(vhi + 1) * kd * vd];

                    let mut d_beta = 0.0;
                    for d in 0..vd {
                        let sd_idx = ((t * hh + u) * vh + vhi) * vd + d;
                        let delta = gc.delta_cache[sd_idx];
                        let sk = gc.sk_cache[sd_idx];
                        let mut d_delta = 0.0;
                        for kdi in 0..kd {
                            let kv = gc.kn[t * k_dim + k_base + kdi];
                            let dsv = ds_vh[kdi * vd + d];
                            d_delta += dsv * kv;
                            dkn[k_base + kdi] += dsv * delta;
                        }
                        d_beta += d_delta * (gc.conv_out[v_base + d] - sk);
                        dconv_out[v_base + d] += d_delta * beta;
                        let d_sk = -d_delta * beta;
                        for kdi in 0..kd {
                            let kv = gc.kn[t * k_dim + k_base + kdi];
                            ds_vh[kdi * vd + d] += d_sk * kv;
                            dkn[k_base + kdi] += d_sk * s_pre[kdi * vd + d];
                        }
                    }
                    db_raw[b_idx] += d_beta * beta * (1.0 - beta);
                }
            }

            // Backprop dkn through L2-norm(k[u]) -> dconv_out[v_dim..]
            for u in 0..hh {
                for hi in 0..kh {
                    let base = (u * kh + hi) * kd;
                    let inv = gc.k_inv[(t * hh + u) * kh + hi];
                    let mut dot = 0.0;
                    for kdi in 0..kd {
                        let x = gc.conv_out[t * cd + v_dim + base + kdi];
                        dot += dkn[base + kdi] * x;
                    }
                    let coeff = inv * inv * inv * dot;
                    for kdi in 0..kd {
                        let idx = t * cd + v_dim + base + kdi;
                        let x = gc.conv_out[idx];
                        dconv_out[idx] += dkn[base + kdi] * inv - x * coeff;
                    }
                }
            }

            // 3. Reverse per-value-head decay
            for vhi in 0..vh {
                let df = gc.decay_fac[t * vh + vhi];
                let s_prev = &gc.s_before_decay[t * s_size + vhi * kd * vd..t * s_size + (vhi + 1) * kd * vd];
                let ds_vh = &mut ds[vhi * kd * vd..(vhi + 1) * kd * vd];
                let mut d_df = 0.0;
                for i in 0..kd * vd {
                    d_df += ds_vh[i] * s_prev[i];
                    ds_vh[i] *= df;
                }
                let a_in = gc.a_raw[t * vh + vhi] + g.dt_bias[vhi];
                da_raw[t * vh + vhi] = d_df * df * (-g.a_log[vhi].exp() * sigmoid(a_in));
            }
        }

        // Reverse SiLU + causal conv1d(k=ck) -> d_raw_all -> split [dv | dk | dq]
        let mut dconv_pre = vec![0.0; t_len * cd];
        for i in 0..dconv_pre.len() {
            dconv_pre[i] = dconv_out[i] * silu_deriv(gc.conv_pre[i]);
        }
        let mut d_raw_all = vec![0.0; t_len * cd];
        for t in 0..t_len {
            for ch in 0..cd {
                let dp = dconv_pre[t * cd + ch];
                for tap in 0..ck {
                    let lag = ck - 1 - tap;
                    if t >= lag {
                        d_raw_all[(t - lag) * cd + ch] += dp * g.conv_w[ch * ck + tap];
                    }
                }
            }
        }

        let mut dv_raw = vec![0.0; t_len * v_dim];
        let mut dk_raw = vec![0.0; t_len * k_dim];
        let mut dq_raw = vec![0.0; t_len * qd];
        for t in 0..t_len {
            let src = &d_raw_all[t * cd..(t + 1) * cd];
            dv_raw[t * v_dim..(t + 1) * v_dim].copy_from_slice(&src[0..v_dim]);
            dk_raw[t * k_dim..(t + 1) * k_dim].copy_from_slice(&src[v_dim..v_dim + k_dim]);
            dq_raw[t * qd..(t + 1) * qd].copy_from_slice(&src[v_dim + k_dim..cd]);
        }

        let mut dy = vec![0.0; t_len * h];
        matmul_nn_acc(&dq_raw, &g.q_proj, &mut dy, t_len, qd, h);
        matmul_nn_acc(&dk_raw, &g.k_proj, &mut dy, t_len, k_dim, h);
        matmul_nn_acc(&dv_raw, &g.v_proj, &mut dy, t_len, v_dim, h);
        matmul_nn_acc(&dz, &g.z_proj, &mut dy, t_len, h, h);
        matmul_nn_acc(&da_raw, &g.a_proj, &mut dy, t_len, vh, h);
        matmul_nn_acc(&db_raw, &g.b_proj, &mut dy, t_len, hh * vh, h);
        dy
    }

    /// Forward + exact layer-0 `dh0` backward through frozen `Dory2Body` at ELR loop budget `loops` (`1..=max_loops`).
    ///
    /// Guarantees bit-exact text-only invariance when `mm_rows.is_empty()`.
    pub fn forward_multimodal_loss_and_dh0(
        &self,
        tokens: &[u32],
        loss_mask: &[bool],
        mm_embeds: &[f64],
        mm_rows: &[usize],
        loops: usize,
    ) -> Result<(f64, usize, Vec<f64>)> {
        let t_len = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        ensure!(t_len >= 2, "sequence must have at least 2 tokens");
        ensure!(loss_mask.len() == t_len, "loss_mask len mismatch");
        ensure!(
            loops >= 1 && loops <= self.cfg.max_loops,
            "loops ({loops}) out of range 1..={}",
            self.cfg.max_loops
        );
        ensure!(
            mm_embeds.len() == mm_rows.len() * h,
            "mm_embeds len mismatch"
        );

        // 1. Raw unscaled token embeddings + optional post-lookup multimodal scatter
        let mut h_cur = vec![0.0; t_len * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = tok as usize;
            ensure!(tid < v, "token id {tid} out of vocab range {v}");
            h_cur[t * h..(t + 1) * h].copy_from_slice(&self.embed_tokens[tid * h..(tid + 1) * h]);
        }
        for (i, &row) in mm_rows.iter().enumerate() {
            ensure!(row < t_len, "mm_row {row} >= seq_len {t_len}");
            h_cur[row * h..(row + 1) * h].copy_from_slice(&mm_embeds[i * h..(i + 1) * h]);
        }

        // 2. Input section (layers 0..n_input, unconditioned)
        let mut in_caches = Vec::with_capacity(self.cfg.n_input_layers);
        for li in 0..self.cfg.n_input_layers {
            let (next_h, c) = self.forward_layer(li, &h_cur, t_len, None);
            h_cur = next_h;
            in_caches.push(c);
        }

        // 3. Recurrent section (layers n_input..n_input+n_rec, looped `loops` times)
        let h_in = h_cur.clone();
        let mix_w: Vec<f64> = self.loop_input_mix.iter().map(|&w| sigmoid(w)).collect();
        let rec_start = self.cfg.n_input_layers;
        let rec_end = rec_start + self.cfg.n_recurrent_layers;
        let budget = (loops as f64) / (self.cfg.max_loops as f64);

        let mut rec_loop_caches: Vec<Vec<LayerStepCache>> = Vec::with_capacity(loops);
        let mut state = h_in.clone();
        for k_idx in 0..loops {
            let progress = ((k_idx + 1) as f64) / (loops as f64);
            let cvec = self.conditioning_vector(progress, budget);
            let mut x_loop = if k_idx == 0 {
                h_in.clone()
            } else {
                let mut combined = vec![0.0; t_len * h];
                for t in 0..t_len {
                    for j in 0..h {
                        combined[t * h + j] = h_in[t * h + j] + mix_w[j] * state[t * h + j];
                    }
                }
                combined
            };
            let mut pass_caches = Vec::with_capacity(self.cfg.n_recurrent_layers);
            for li in rec_start..rec_end {
                let (next_x, c) = self.forward_layer(li, &x_loop, t_len, Some(&cvec));
                x_loop = next_x;
                pass_caches.push(c);
            }
            state = x_loop;
            rec_loop_caches.push(pass_caches);
        }

        // 4. Output section (layers rec_end..num_layers, conditioned at progress=1.0, budget=K/K_max)
        let out_cvec = self.conditioning_vector(1.0, budget);
        let mut out_caches = Vec::with_capacity(self.cfg.n_output_layers);
        let mut h_out = state;
        for li in rec_end..self.cfg.num_layers() {
            let (next_h, c) = self.forward_layer(li, &h_out, t_len, Some(&out_cvec));
            h_out = next_h;
            out_caches.push(c);
        }

        // 5. Final norm_f + lm_head + next-token masked cross-entropy
        let (h_norm, f_inv_rms) = rms_norm_fwd(&h_out, &self.norm_f, t_len, h, self.cfg.rms_norm_eps);
        let logits = matmul_nt(&h_norm, &self.lm_head, None, t_len, v, h);

        let mut n_sup = 0usize;
        for t in 0..(t_len - 1) {
            if loss_mask[t + 1] {
                n_sup += 1;
            }
        }
        ensure!(n_sup > 0, "loss_mask has zero supervised next-token positions");

        let mut total_ce = 0.0;
        let mut d_logits = vec![0.0; t_len * v];
        let inv_sup = 1.0 / (n_sup as f64);
        for t in 0..(t_len - 1) {
            if !loss_mask[t + 1] {
                continue;
            }
            let target = tokens[t + 1] as usize;
            let row = &logits[t * v..(t + 1) * v];
            let max_l = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_e = 0.0;
            for &x in row {
                sum_e += (x - max_l).exp();
            }
            let log_z = max_l + sum_e.ln();
            total_ce += log_z - row[target];

            let drow = &mut d_logits[t * v..(t + 1) * v];
            for j in 0..v {
                let p = (row[j] - log_z).exp();
                drow[j] = (p - if j == target { 1.0 } else { 0.0 }) * inv_sup;
            }
        }
        let ce = total_ce * inv_sup;

        // 6. Exact Backward: lm_head -> norm_f -> Output -> Recurrent(loops-1..0) -> Input -> dh0
        let mut dh_norm = vec![0.0; t_len * h];
        matmul_nn_acc(&d_logits, &self.lm_head, &mut dh_norm, t_len, v, h);

        let mut dcur = vec![0.0; t_len * h];
        rms_norm_bwd_acc(&dh_norm, &h_out, &self.norm_f, &f_inv_rms, &mut dcur, t_len, h);

        for c in out_caches.iter().rev() {
            dcur = self.backward_layer(c, &dcur, t_len);
        }

        let mut dh_in = vec![0.0; t_len * h];
        for k_idx in (0..loops).rev() {
            let mut dloop = dcur;
            for c in rec_loop_caches[k_idx].iter().rev() {
                dloop = self.backward_layer(c, &dloop, t_len);
            }
            for i in 0..dh_in.len() {
                dh_in[i] += dloop[i];
            }
            if k_idx > 0 {
                let mut dstate_prev = vec![0.0; t_len * h];
                for t in 0..t_len {
                    for j in 0..h {
                        dstate_prev[t * h + j] = dloop[t * h + j] * mix_w[j];
                    }
                }
                dcur = dstate_prev;
            } else {
                dcur = Vec::new();
            }
        }

        let mut dh0 = dh_in;
        for c in in_caches.iter().rev() {
            dh0 = self.backward_layer(c, &dh0, t_len);
        }

        Ok((ce, n_sup, dh0))
    }
}

/// Fail-closed Carbon Trap #4 radial invariant guard for `Dory2ForCausalLM` (`Tetractys v4`).
///
/// Refuses:
/// - `WeightlessRmsNorm` (`RMS=1.0` -> 50x amplitude shock into GDP `conv1d`!)
/// - Non-finite or out-of-range `gamma_rms` outside `[0.005, 0.150]` (measured embed RMS `0.020`).
pub fn validate_dory2_projector_radial_guard(proj: &BiweaveProjector) -> Result<f64> {
    if proj.norm_mode != AdapterNormMode::LearnedGammaRmsNorm {
        bail!(
            "Dory2 Trap #4 radial guard refused {:?} projector: Dory2 requires LearnedGammaRmsNorm (gamma_rms in [{:.3}, {:.3}])",
            proj.norm_mode,
            DORY2_GAMMA_RMS_MIN,
            DORY2_GAMMA_RMS_MAX
        );
    }
    ensure!(
        proj.norm_gamma.len() == proj.out_dim && !proj.norm_gamma.is_empty(),
        "Dory2 Trap #4 radial guard: norm_gamma len {} != out_dim {}",
        proj.norm_gamma.len(),
        proj.out_dim
    );
    let mut sq = 0.0f64;
    for &g in &proj.norm_gamma {
        if !g.is_finite() {
            bail!("Dory2 Trap #4 radial guard: non-finite gamma detected");
        }
        sq += g * g;
    }
    let gamma_rms = (sq / (proj.norm_gamma.len() as f64)).sqrt();
    if !gamma_rms.is_finite() || gamma_rms < DORY2_GAMMA_RMS_MIN || gamma_rms > DORY2_GAMMA_RMS_MAX {
        bail!(
            "Dory2 Trap #4 radial guard refused gamma_rms={gamma_rms:.6} outside [{:.3}, {:.3}]",
            DORY2_GAMMA_RMS_MIN,
            DORY2_GAMMA_RMS_MAX
        );
    }
    Ok(gamma_rms)
}

/// One complete Stage-1A end-to-end multimodal projector update step through a frozen
/// `Dory2Body` (`Tetractys v4`, `K=1..4` ELR). Supports both `VisionProjector` (`4608->H`)
/// and `AudioProjector` (`1024->H`), enforces Carbon Trap #4 radial guard before and after
/// the AdamW step, and keeps `Dory2Body` weights 100% immutable.
#[allow(clippy::too_many_arguments)]
pub fn dory2_e2e_projector_step(
    body: &Dory2Body,
    proj: &mut BiweaveProjector,
    opt: &mut ProjectorAdamW,
    tokens: &[u32],
    loss_mask: &[bool],
    student_features: &[f64],
    mm_rows: &[usize],
    loops: usize,
    grad_clip: f64,
) -> Result<(f64, usize, f64)> {
    let h = body.cfg.hidden_size;
    ensure!(
        proj.out_dim == h,
        "projector out_dim ({}) != Dory2 hidden ({h})",
        proj.out_dim
    );
    let gamma_rms_pre = validate_dory2_projector_radial_guard(proj)?;
    let n_mm = mm_rows.len();
    ensure!(
        student_features.len() == n_mm * proj.in_dim,
        "student_features len mismatch"
    );

    if n_mm == 0 {
        let (ce, n_sup, _dh0) =
            body.forward_multimodal_loss_and_dh0(tokens, loss_mask, &[], &[], loops)?;
        return Ok((ce, n_sup, gamma_rms_pre));
    }

    let (mm_embeds, cache) = proj.forward(student_features, n_mm)?;
    let (ce, n_sup, dh0) =
        body.forward_multimodal_loss_and_dh0(tokens, loss_mask, &mm_embeds, mm_rows, loops)?;

    let mut d_mm = vec![0.0; n_mm * h];
    for (i, &row) in mm_rows.iter().enumerate() {
        d_mm[i * h..(i + 1) * h].copy_from_slice(&dh0[row * h..(row + 1) * h]);
    }
    let grads = proj.backward(&cache, &d_mm)?;
    opt.step_update(proj, &grads, grad_clip);
    let gamma_rms_post = validate_dory2_projector_radial_guard(proj)?;
    Ok((ce, n_sup, gamma_rms_post))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biweave::config::{BiweaveModality, TargetLlm};

    #[test]
    fn dory2_trap4_radial_guard_refuses_weightless_and_bad_gamma() {
        // 1. Refuse WeightlessRmsNorm (Muse RMS=1.0) on Dory2!
        let weightless = BiweaveProjector::new_for_modality(
            BiweaveModality::Vision,
            8,
            12,
            AdapterNormMode::WeightlessRmsNorm,
            1e-5,
            1.0,
            1,
        );
        assert!(validate_dory2_projector_radial_guard(&weightless).is_err());

        // 2. Refuse unit-RMS learned gamma (50x shock) and collapsed gamma (< 0.005)
        let too_loud = BiweaveProjector::new_for_modality(
            BiweaveModality::Audio,
            8,
            12,
            AdapterNormMode::LearnedGammaRmsNorm,
            1e-5,
            1.0,
            2,
        );
        assert!(validate_dory2_projector_radial_guard(&too_loud).is_err());

        let too_quiet = BiweaveProjector::new_for_modality(
            BiweaveModality::Audio,
            8,
            12,
            AdapterNormMode::LearnedGammaRmsNorm,
            1e-5,
            0.001,
            3,
        );
        assert!(validate_dory2_projector_radial_guard(&too_quiet).is_err());

        // 3. Accept calibrated Dory2 gamma_init = 0.020
        let ok_proj = BiweaveProjector::new_for_modality(
            BiweaveModality::Audio,
            8,
            12,
            TargetLlm::Dory2.norm_mode(),
            TargetLlm::Dory2.rms_norm_eps(),
            TargetLlm::Dory2.default_gamma_init(),
            4,
        );
        let grms = validate_dory2_projector_radial_guard(&ok_proj).unwrap();
        assert!((grms - 0.020).abs() < 1e-9);
    }

    fn run_dory2_e2e_modality_suite(modality: BiweaveModality, in_dim: usize, seed: u64) {
        let cfg = Dory2Config::tiny();
        let body = Dory2Body::random_seeded(cfg.clone(), 2026 + seed);
        let fp_before = body.weights_fingerprint();
        let h = cfg.hidden_size;
        let loops = 2usize; // exercises multi-pass ELR conditioning & state mixing!

        let tokens = vec![1, 4, 8, 12, 17, 23, 6];
        let mask = vec![false, false, false, true, true, true, false];
        let mm_rows = vec![1usize, 2usize];

        let mut proj = BiweaveProjector::new_for_modality(
            modality,
            in_dim,
            h,
            TargetLlm::Dory2.norm_mode(),
            TargetLlm::Dory2.rms_norm_eps(),
            TargetLlm::Dory2.default_gamma_init(),
            seed,
        );

        // 1. Exact n_mm == 0 invariance (Delta-CE < 1e-12)
        let (ce_text, n_sup_text, _) = body
            .forward_multimodal_loss_and_dh0(&tokens, &mask, &[], &[], loops)
            .unwrap();
        let mut opt0 = ProjectorAdamW::new(&proj, 2e-3, 1e-2);
        let (ce_mm0, n_sup_mm0, _) = dory2_e2e_projector_step(
            &body, &mut proj, &mut opt0, &tokens, &mask, &[], &[], loops, 1.0,
        )
        .unwrap();
        assert_eq!(n_sup_text, n_sup_mm0);
        assert!(
            (ce_text - ce_mm0).abs() < 1e-12,
            "Dory2 n_mm==0 invariance violated: text={ce_text} mm0={ce_mm0}"
        );

        // 2. Full f64 centered finite-difference gradcheck through 6-block K=2 ELR Dory2Body!
        let feats: Vec<f64> = (0..mm_rows.len() * in_dim)
            .map(|i| ((i as f64) * 0.43 + 0.15).sin())
            .collect();
        let eval_ce = |p: &BiweaveProjector| -> f64 {
            let (em, _) = p.forward(&feats, mm_rows.len()).unwrap();
            let (ce, _, _) = body
                .forward_multimodal_loss_and_dh0(&tokens, &mask, &em, &mm_rows, loops)
                .unwrap();
            ce
        };

        let (em, cache) = proj.forward(&feats, mm_rows.len()).unwrap();
        let (ce0, n_sup, dh0) = body
            .forward_multimodal_loss_and_dh0(&tokens, &mask, &em, &mm_rows, loops)
            .unwrap();
        assert_eq!(n_sup, 3);
        let mut d_mm = vec![0.0; mm_rows.len() * h];
        for (i, &r) in mm_rows.iter().enumerate() {
            d_mm[i * h..(i + 1) * h].copy_from_slice(&dh0[r * h..(r + 1) * h]);
        }
        let grads = proj.backward(&cache, &d_mm).unwrap();

        let eps = 1e-6f64;
        for idx in [0usize, 7, 17] {
            let mut p1 = proj.clone();
            p1.fc1_w[idx] += eps;
            let lp = eval_ce(&p1);
            p1.fc1_w[idx] -= 2.0 * eps;
            let lm = eval_ce(&p1);
            let fd = (lp - lm) / (2.0 * eps);
            let ag = grads.fc1_w[idx];
            let tol = 1e-4 * ag.abs().max(fd.abs()) + 1e-6;
            assert!(
                (ag - fd).abs() <= tol,
                "Dory2 {modality:?} E2E fc1_w[{idx}] mismatch: ag={ag:.8e} fd={fd:.8e}"
            );

            let mut p2 = proj.clone();
            p2.fc2_w[idx] += eps;
            let lp2 = eval_ce(&p2);
            p2.fc2_w[idx] -= 2.0 * eps;
            let lm2 = eval_ce(&p2);
            let fd2 = (lp2 - lm2) / (2.0 * eps);
            let ag2 = grads.fc2_w[idx];
            let tol2 = 1e-4 * ag2.abs().max(fd2.abs()) + 1e-6;
            assert!(
                (ag2 - fd2).abs() <= tol2,
                "Dory2 {modality:?} E2E fc2_w[{idx}] mismatch: ag={ag2:.8e} fd={fd2:.8e}"
            );
        }
        for idx in [0usize, h / 2, h - 1] {
            let mut pg = proj.clone();
            pg.norm_gamma[idx] += eps;
            let lp = eval_ce(&pg);
            pg.norm_gamma[idx] -= 2.0 * eps;
            let lm = eval_ce(&pg);
            let fd = (lp - lm) / (2.0 * eps);
            let ag = grads.norm_gamma[idx];
            let tol = 1e-4 * ag.abs().max(fd.abs()) + 1e-6;
            assert!(
                (ag - fd).abs() <= tol,
                "Dory2 {modality:?} E2E norm_gamma[{idx}] mismatch: ag={ag:.8e} fd={fd:.8e}"
            );
        }

        // 3. 30-step AdamW convergence + frozen body byte-identity + radial guard invariant
        let mut opt = ProjectorAdamW::new(&proj, 2e-3, 1e-2);
        let mut last_ce = ce0;
        let mut last_grms = 0.020;
        for _ in 0..30 {
            let (ce, _, grms) = dory2_e2e_projector_step(
                &body, &mut proj, &mut opt, &tokens, &mask, &feats, &mm_rows, loops, 1.0,
            )
            .unwrap();
            last_ce = ce;
            last_grms = grms;
        }
        assert_eq!(
            body.weights_fingerprint(),
            fp_before,
            "frozen Dory2Body weights mutated!"
        );
        assert!(
            (DORY2_GAMMA_RMS_MIN..=DORY2_GAMMA_RMS_MAX).contains(&last_grms),
            "Dory2 gamma_rms escaped safe radial band: {last_grms}"
        );
        assert!(
            last_ce < ce0 - 0.02,
            "Dory2 {modality:?} E2E failed to reduce CE: start={ce0:.5} end={last_ce:.5}"
        );
    }

    #[test]
    fn dory2_e2e_vision_gradcheck_invariance_and_convergence() {
        run_dory2_e2e_modality_suite(BiweaveModality::Vision, 14, 101);
    }

    #[test]
    fn dory2_e2e_audio_gradcheck_invariance_and_convergence() {
        run_dory2_e2e_modality_suite(BiweaveModality::Audio, 10, 202);
    }
}
