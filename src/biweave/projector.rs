// SPDX-License-Identifier: Apache-2.0
//! Per-LLM trainable 2-layer MLP multimodal projector (`vision_proj` 4608->H and `audio_proj` 1024->H)
//! with exact erf GELU, exact analytic backward pass, target-specific RMSNorm calibration (`RMS_BACK`),
//! decoupled AdamW, safetensors checkpointing, and f64 finite-difference gradcheck.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;

use super::config::{AdapterNormMode, BiweaveModality, TargetLlm};

/// Abramowitz-Stegun / IEEE-accurate erf(x) in f64 (max error < 1.5e-7; exact enough for f64 gradcheck).
#[inline]
pub fn erf_f64(x: f64) -> f64 {
    // High-accuracy rational approximation (Sun/Cody erf or libc erf).
    extern "C" {
        fn erf(x: f64) -> f64;
    }
    unsafe { erf(x) }
}

/// Exact erf GELU matching `annul`'s `gelu_exact_erf` and `kith-incubator`'s `nano_ops.comp:91-92`.
#[inline]
pub fn gelu_exact_f64(x: f64) -> f64 {
    const INV_SQRT2: f64 = 0.70710678118654752440;
    0.5 * x * (1.0 + erf_f64(x * INV_SQRT2))
}

/// Exact derivative d/dx [0.5 * x * (1 + erf(x / sqrt(2)))].
#[inline]
pub fn gelu_exact_deriv_f64(x: f64) -> f64 {
    const INV_SQRT2: f64 = 0.70710678118654752440;
    const INV_SQRT2PI: f64 = 0.39894228040143267794;
    let cdf = 0.5 * (1.0 + erf_f64(x * INV_SQRT2));
    let pdf = INV_SQRT2PI * (-0.5 * x * x).exp();
    cdf + x * pdf
}

#[derive(Debug, Clone)]
pub struct VisionProjector {
    pub modality: BiweaveModality,
    pub in_dim: usize,
    pub out_dim: usize,
    pub norm_mode: AdapterNormMode,
    pub norm_eps: f64,
    /// Row-major `[out_dim, in_dim]`
    pub fc1_w: Vec<f64>,
    /// `[out_dim]`
    pub fc1_b: Vec<f64>,
    /// Row-major `[out_dim, out_dim]`
    pub fc2_w: Vec<f64>,
    /// `[out_dim]`
    pub fc2_b: Vec<f64>,
    /// `[out_dim]` (active only for `LearnedGammaRmsNorm`, e.g., oss120b=0.08, Dory2=0.020)
    pub norm_gamma: Vec<f64>,
}

/// Unified alias for Vision (`vision_proj.*`, `in_dim=4608`) and Audio (`audio_proj.*`, `in_dim=1024`).
pub type BiweaveProjector = VisionProjector;
pub type AudioProjector = VisionProjector;

#[derive(Debug, Clone)]
pub struct ProjectorCache {
    pub n_tokens: usize,
    pub x: Vec<f64>,      // [N, in_dim]
    pub pre1: Vec<f64>,   // [N, out_dim]
    pub mid: Vec<f64>,    // [N, out_dim]
    pub pre2: Vec<f64>,   // [N, out_dim]
    pub inv_rms: Vec<f64>, // [N]
}

#[derive(Debug, Clone)]
pub struct ProjectorGrads {
    pub fc1_w: Vec<f64>,
    pub fc1_b: Vec<f64>,
    pub fc2_w: Vec<f64>,
    pub fc2_b: Vec<f64>,
    pub norm_gamma: Vec<f64>,
    pub dx: Vec<f64>,
}

impl VisionProjector {
    /// Deterministic Kaiming-style init for Vision (`vision_proj.*`); `gamma_init` is used only
    /// when `LearnedGammaRmsNorm` (set to empirical `mean_tok_rms(embed_tokens)`).
    pub fn new_init(
        in_dim: usize,
        out_dim: usize,
        norm_mode: AdapterNormMode,
        norm_eps: f64,
        gamma_init: f64,
        seed: u64,
    ) -> Self {
        Self::new_for_modality(
            BiweaveModality::Vision,
            in_dim,
            out_dim,
            norm_mode,
            norm_eps,
            gamma_init,
            seed,
        )
    }

    /// Deterministic Kaiming-style init with explicit modality (`Vision` -> `vision_proj.*`,
    /// `Audio` -> `audio_proj.*`).
    pub fn new_for_modality(
        modality: BiweaveModality,
        in_dim: usize,
        out_dim: usize,
        norm_mode: AdapterNormMode,
        norm_eps: f64,
        gamma_init: f64,
        seed: u64,
    ) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut fill = |len: usize, scale: f64| -> Vec<f64> {
            (0..len)
                .map(|_| {
                    let u = (rng.next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                    u * scale
                })
                .collect()
        };
        let s1 = (3.0 / in_dim as f64).sqrt() * 0.5;
        let s2 = (3.0 / out_dim as f64).sqrt() * 0.5;
        Self {
            modality,
            in_dim,
            out_dim,
            norm_mode,
            norm_eps,
            fc1_w: fill(out_dim * in_dim, s1),
            fc1_b: vec![0.0; out_dim],
            fc2_w: fill(out_dim * out_dim, s2),
            fc2_b: vec![0.0; out_dim],
            norm_gamma: match norm_mode {
                AdapterNormMode::WeightlessRmsNorm => Vec::new(),
                AdapterNormMode::LearnedGammaRmsNorm => vec![gamma_init; out_dim],
            },
        }
    }

    /// Convenience constructor matching canonical `(modality, target)` defaults (Muse/oss120b/Dory2).
    pub fn new_for_target(modality: BiweaveModality, target: TargetLlm, seed: u64) -> Self {
        Self::new_for_modality(
            modality,
            modality.in_dim(),
            target.hidden_size(),
            target.norm_mode(),
            target.rms_norm_eps(),
            target.default_gamma_init(),
            seed,
        )
    }

    pub fn forward(&self, x: &[f64], n_tokens: usize) -> Result<(Vec<f64>, ProjectorCache)> {
        ensure!(
            x.len() == n_tokens * self.in_dim,
            "input len {} != n_tokens({}) * in_dim({})",
            x.len(),
            n_tokens,
            self.in_dim
        );
        let i_dim = self.in_dim;
        let o_dim = self.out_dim;
        let mut pre1 = vec![0.0f64; n_tokens * o_dim];
        let mut mid = vec![0.0f64; n_tokens * o_dim];
        let mut pre2 = vec![0.0f64; n_tokens * o_dim];
        let mut out = vec![0.0f64; n_tokens * o_dim];
        let mut inv_rms = vec![0.0f64; n_tokens];

        for t in 0..n_tokens {
            let xt = &x[t * i_dim..(t + 1) * i_dim];
            let p1 = &mut pre1[t * o_dim..(t + 1) * o_dim];
            let mt = &mut mid[t * o_dim..(t + 1) * o_dim];
            for r in 0..o_dim {
                let wr = &self.fc1_w[r * i_dim..(r + 1) * i_dim];
                let mut acc = self.fc1_b[r];
                for c in 0..i_dim {
                    acc += xt[c] * wr[c];
                }
                p1[r] = acc;
                mt[r] = gelu_exact_f64(acc);
            }

            let p2 = &mut pre2[t * o_dim..(t + 1) * o_dim];
            let ot = &mut out[t * o_dim..(t + 1) * o_dim];
            let mut sum_sq = 0.0f64;
            for r in 0..o_dim {
                let wr = &self.fc2_w[r * o_dim..(r + 1) * o_dim];
                let mut acc = self.fc2_b[r];
                for c in 0..o_dim {
                    acc += mt[c] * wr[c];
                }
                p2[r] = acc;
                sum_sq += acc * acc;
            }
            let ir = 1.0 / (sum_sq / o_dim as f64 + self.norm_eps).sqrt();
            inv_rms[t] = ir;
            match self.norm_mode {
                AdapterNormMode::WeightlessRmsNorm => {
                    for r in 0..o_dim {
                        ot[r] = p2[r] * ir;
                    }
                }
                AdapterNormMode::LearnedGammaRmsNorm => {
                    for r in 0..o_dim {
                        ot[r] = (p2[r] * ir) * self.norm_gamma[r];
                    }
                }
            }
        }

        let cache = ProjectorCache {
            n_tokens,
            x: x.to_vec(),
            pre1,
            mid,
            pre2,
            inv_rms,
        };
        Ok((out, cache))
    }

    /// Exact analytic backward pass through RMSNorm (`RMS_BACK`), fc2, exact-erf GELU, and fc1.
    pub fn backward(&self, cache: &ProjectorCache, dout: &[f64]) -> Result<ProjectorGrads> {
        let n = cache.n_tokens;
        let i_dim = self.in_dim;
        let o_dim = self.out_dim;
        ensure!(dout.len() == n * o_dim, "dout len mismatch");

        let mut g_fc1_w = vec![0.0f64; o_dim * i_dim];
        let mut g_fc1_b = vec![0.0f64; o_dim];
        let mut g_fc2_w = vec![0.0f64; o_dim * o_dim];
        let mut g_fc2_b = vec![0.0f64; o_dim];
        let mut g_gamma = match self.norm_mode {
            AdapterNormMode::WeightlessRmsNorm => Vec::new(),
            AdapterNormMode::LearnedGammaRmsNorm => vec![0.0f64; o_dim],
        };
        let mut dx = vec![0.0f64; n * i_dim];

        let mut d_pre2 = vec![0.0f64; o_dim];
        let mut d_mid = vec![0.0f64; o_dim];
        let mut d_pre1 = vec![0.0f64; o_dim];

        for t in 0..n {
            let p2 = &cache.pre2[t * o_dim..(t + 1) * o_dim];
            let dy = &dout[t * o_dim..(t + 1) * o_dim];
            let ir = cache.inv_rms[t];

            // 1. RMSNorm backward: y_r = (p2_r * ir) * g_r
            //    dL/dp2_r = ir * (g_r * dy_r) - (ir^3 / O) * p2_r * sum_k (g_k * dy_k * p2_k)
            let mut dot_gd_p2 = 0.0f64;
            match self.norm_mode {
                AdapterNormMode::WeightlessRmsNorm => {
                    for r in 0..o_dim {
                        dot_gd_p2 += dy[r] * p2[r];
                    }
                    let coeff = (ir * ir * ir) * (dot_gd_p2 / o_dim as f64);
                    for r in 0..o_dim {
                        d_pre2[r] = dy[r] * ir - p2[r] * coeff;
                    }
                }
                AdapterNormMode::LearnedGammaRmsNorm => {
                    for r in 0..o_dim {
                        g_gamma[r] += dy[r] * (p2[r] * ir);
                        dot_gd_p2 += (dy[r] * self.norm_gamma[r]) * p2[r];
                    }
                    let coeff = (ir * ir * ir) * (dot_gd_p2 / o_dim as f64);
                    for r in 0..o_dim {
                        d_pre2[r] = (dy[r] * self.norm_gamma[r]) * ir - p2[r] * coeff;
                    }
                }
            }

            // 2. fc2 backward: pre2 = mid @ fc2_w^T + fc2_b
            let mt = &cache.mid[t * o_dim..(t + 1) * o_dim];
            d_mid.fill(0.0);
            for r in 0..o_dim {
                let d2 = d_pre2[r];
                g_fc2_b[r] += d2;
                let gw_row = &mut g_fc2_w[r * o_dim..(r + 1) * o_dim];
                let w_row = &self.fc2_w[r * o_dim..(r + 1) * o_dim];
                for c in 0..o_dim {
                    gw_row[c] += d2 * mt[c];
                    d_mid[c] += d2 * w_row[c];
                }
            }

            // 3. Exact erf GELU backward
            let p1 = &cache.pre1[t * o_dim..(t + 1) * o_dim];
            for r in 0..o_dim {
                d_pre1[r] = d_mid[r] * gelu_exact_deriv_f64(p1[r]);
            }

            // 4. fc1 backward: pre1 = x @ fc1_w^T + fc1_b
            let xt = &cache.x[t * i_dim..(t + 1) * i_dim];
            let dxt = &mut dx[t * i_dim..(t + 1) * i_dim];
            for r in 0..o_dim {
                let d1 = d_pre1[r];
                g_fc1_b[r] += d1;
                let gw_row = &mut g_fc1_w[r * i_dim..(r + 1) * i_dim];
                let w_row = &self.fc1_w[r * i_dim..(r + 1) * i_dim];
                for c in 0..i_dim {
                    gw_row[c] += d1 * xt[c];
                    dxt[c] += d1 * w_row[c];
                }
            }
        }

        Ok(ProjectorGrads {
            fc1_w: g_fc1_w,
            fc1_b: g_fc1_b,
            fc2_w: g_fc2_w,
            fc2_b: g_fc2_b,
            norm_gamma: g_gamma,
            dx,
        })
    }

    /// Save projector weights to standalone safetensors (BF16 weights + F32 biases/gamma).
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        let to_bf16_bytes = |v: &[f64]| -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 2);
            for &x in v {
                out.extend_from_slice(&bf16::from_f32(x as f32).to_le_bytes());
            }
            out
        };
        let to_f32_bytes = |v: &[f64]| -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&(x as f32).to_le_bytes());
            }
            out
        };

        let b_fc1_w = to_bf16_bytes(&self.fc1_w);
        let b_fc1_b = to_f32_bytes(&self.fc1_b);
        let b_fc2_w = to_bf16_bytes(&self.fc2_w);
        let b_fc2_b = to_f32_bytes(&self.fc2_b);
        let b_gamma = to_f32_bytes(&self.norm_gamma);

        let pfx = self.modality.tensor_prefix();
        let mut tensors: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        tensors.insert(
            format!("{pfx}.fc1.weight"),
            TensorView::new(Dtype::BF16, vec![self.out_dim, self.in_dim], &b_fc1_w)?,
        );
        tensors.insert(
            format!("{pfx}.fc1.bias"),
            TensorView::new(Dtype::F32, vec![self.out_dim], &b_fc1_b)?,
        );
        tensors.insert(
            format!("{pfx}.fc2.weight"),
            TensorView::new(Dtype::BF16, vec![self.out_dim, self.out_dim], &b_fc2_w)?,
        );
        tensors.insert(
            format!("{pfx}.fc2.bias"),
            TensorView::new(Dtype::F32, vec![self.out_dim], &b_fc2_b)?,
        );
        if self.norm_mode == AdapterNormMode::LearnedGammaRmsNorm {
            tensors.insert(
                format!("{pfx}.norm.gamma"),
                TensorView::new(Dtype::F32, vec![self.out_dim], &b_gamma)?,
            );
        }

        let mut meta = std::collections::HashMap::new();
        meta.insert("format".to_string(), "biweave_v0.2.0".to_string());
        meta.insert(
            "biweave_format".to_string(),
            self.modality.format_tag().to_string(),
        );
        meta.insert(
            "norm_mode".to_string(),
            match self.norm_mode {
                AdapterNormMode::WeightlessRmsNorm => "weightless_rms_norm",
                AdapterNormMode::LearnedGammaRmsNorm => "learned_gamma_rms_norm",
            }
            .to_string(),
        );
        safetensors::serialize_to_file(&tensors, Some(meta), path)
            .with_context(|| format!("failed to write projector safetensors to {}", path.display()))?;
        Ok(())
    }

    pub fn load_safetensors(path: &Path, norm_eps: f64) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read projector safetensors {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes)?;
        let modality = if st.tensor("audio_proj.fc1.weight").is_ok() {
            BiweaveModality::Audio
        } else {
            BiweaveModality::Vision
        };
        let pfx = modality.tensor_prefix();
        let read_vec = |name: &str| -> Result<(Vec<usize>, Vec<f64>)> {
            let tv = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
            let shape = tv.shape().to_vec();
            let raw = tv.data();
            let vals = match tv.dtype() {
                Dtype::BF16 => raw
                    .chunks_exact(2)
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32() as f64)
                    .collect(),
                Dtype::F32 => raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                    .collect(),
                other => bail!("unsupported projector dtype {other:?} on {name}"),
            };
            Ok((shape, vals))
        };

        let (s1, fc1_w) = read_vec(&format!("{pfx}.fc1.weight"))?;
        ensure!(s1.len() == 2, "fc1.weight must be 2D");
        let (out_dim, in_dim) = (s1[0], s1[1]);
        let (_, fc1_b) = read_vec(&format!("{pfx}.fc1.bias"))?;
        let (_, fc2_w) = read_vec(&format!("{pfx}.fc2.weight"))?;
        let (_, fc2_b) = read_vec(&format!("{pfx}.fc2.bias"))?;
        let gamma_name = format!("{pfx}.norm.gamma");
        let (norm_mode, norm_gamma) = match st.tensor(&gamma_name) {
            Ok(_) => {
                let (_, g) = read_vec(&gamma_name)?;
                (AdapterNormMode::LearnedGammaRmsNorm, g)
            }
            Err(_) => (AdapterNormMode::WeightlessRmsNorm, Vec::new()),
        };

        Ok(Self {
            modality,
            in_dim,
            out_dim,
            norm_mode,
            norm_eps,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            norm_gamma,
        })
    }
}

/// Decoupled AdamW optimizer for `VisionProjector` (applies weight decay to `fc1_w` and `fc2_w`,
/// specifically preventing radial norm drift on `fc2_w` under weightless RMSNorm).
pub struct ProjectorAdamW {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay_fc1: f64,
    pub weight_decay_fc2: f64,
    pub step: u64,
    m_fc1_w: Vec<f64>,
    v_fc1_w: Vec<f64>,
    m_fc1_b: Vec<f64>,
    v_fc1_b: Vec<f64>,
    m_fc2_w: Vec<f64>,
    v_fc2_w: Vec<f64>,
    m_fc2_b: Vec<f64>,
    v_fc2_b: Vec<f64>,
    m_gamma: Vec<f64>,
    v_gamma: Vec<f64>,
}

impl ProjectorAdamW {
    pub fn new(proj: &VisionProjector, lr: f64, weight_decay_fc2: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay_fc1: 1e-4,
            weight_decay_fc2,
            step: 0,
            m_fc1_w: vec![0.0; proj.fc1_w.len()],
            v_fc1_w: vec![0.0; proj.fc1_w.len()],
            m_fc1_b: vec![0.0; proj.fc1_b.len()],
            v_fc1_b: vec![0.0; proj.fc1_b.len()],
            m_fc2_w: vec![0.0; proj.fc2_w.len()],
            v_fc2_w: vec![0.0; proj.fc2_w.len()],
            m_fc2_b: vec![0.0; proj.fc2_b.len()],
            v_fc2_b: vec![0.0; proj.fc2_b.len()],
            m_gamma: vec![0.0; proj.norm_gamma.len()],
            v_gamma: vec![0.0; proj.norm_gamma.len()],
        }
    }

    pub fn step_update(&mut self, proj: &mut VisionProjector, grads: &ProjectorGrads, grad_clip: f64) {
        self.step += 1;
        let mut sq = 0.0f64;
        for slice in [
            &grads.fc1_w,
            &grads.fc1_b,
            &grads.fc2_w,
            &grads.fc2_b,
            &grads.norm_gamma,
        ] {
            for &g in slice {
                sq += g * g;
            }
        }
        let norm = sq.sqrt();
        let scale = if grad_clip > 0.0 && norm > grad_clip {
            grad_clip / norm
        } else {
            1.0
        };

        let bc1 = 1.0 - self.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.beta2.powi(self.step as i32);
        let lr = self.lr;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let eps = self.eps;

        let update = |w: &mut [f64], g: &[f64], m: &mut [f64], v: &mut [f64], wd: f64| {
            for i in 0..w.len() {
                let gi = g[i] * scale;
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                if wd > 0.0 {
                    w[i] *= 1.0 - lr * wd;
                }
                w[i] -= lr * mh / (vh.sqrt() + eps);
            }
        };

        update(&mut proj.fc1_w, &grads.fc1_w, &mut self.m_fc1_w, &mut self.v_fc1_w, self.weight_decay_fc1);
        update(&mut proj.fc1_b, &grads.fc1_b, &mut self.m_fc1_b, &mut self.v_fc1_b, 0.0);
        update(&mut proj.fc2_w, &grads.fc2_w, &mut self.m_fc2_w, &mut self.v_fc2_w, self.weight_decay_fc2);
        update(&mut proj.fc2_b, &grads.fc2_b, &mut self.m_fc2_b, &mut self.v_fc2_b, 0.0);
        if !proj.norm_gamma.is_empty() {
            update(&mut proj.norm_gamma, &grads.norm_gamma, &mut self.m_gamma, &mut self.v_gamma, 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_gradcheck(mode: AdapterNormMode) {
        let in_dim = 8;
        let out_dim = 6;
        let n_tokens = 3;
        let mut proj = VisionProjector::new_init(in_dim, out_dim, mode, 1e-5, 0.08, 42);
        let x: Vec<f64> = (0..n_tokens * in_dim)
            .map(|i| ((i as f64) * 0.37).sin() * 0.9)
            .collect();
        let probe: Vec<f64> = (0..n_tokens * out_dim)
            .map(|i| ((i as f64) * 0.61 + 0.5).cos())
            .collect();

        let (y, cache) = proj.forward(&x, n_tokens).unwrap();
        let grads = proj.backward(&cache, &probe).unwrap();

        let eval_loss = |p: &VisionProjector, xv: &[f64]| -> f64 {
            let (yv, _) = p.forward(xv, n_tokens).unwrap();
            yv.iter().zip(probe.iter()).map(|(a, b)| a * b).sum()
        };
        let _ = y;
        let h = 1e-6;
        let rtol = 1e-5;
        let atol = 1e-7;

        let check_slice = |label: &str, analytic: &[f64], mut bump: Box<dyn FnMut(usize, f64) -> f64>| {
            for i in 0..analytic.len() {
                let lp = bump(i, h);
                let lm = bump(i, -h);
                let num = (lp - lm) / (2.0 * h);
                let diff = (analytic[i] - num).abs();
                let tol = rtol * analytic[i].abs().max(num.abs()) + atol;
                assert!(
                    diff <= tol,
                    "gradcheck failed on {label}[{i}] ({mode:?}): analytic={} numeric={} diff={} tol={}",
                    analytic[i],
                    num,
                    diff,
                    tol
                );
            }
        };

        // Check dx
        {
            let mut x_mut = x.clone();
            let p_ref = proj.clone();
            check_slice(
                "dx",
                &grads.dx,
                Box::new(move |i, d| {
                    let orig = x_mut[i];
                    x_mut[i] = orig + d;
                    let v = eval_loss(&p_ref, &x_mut);
                    x_mut[i] = orig;
                    v
                }),
            );
        }
        // Check fc1_w
        {
            let mut p_mut = proj.clone();
            let x_ref = x.clone();
            check_slice(
                "fc1_w",
                &grads.fc1_w,
                Box::new(move |i, d| {
                    let orig = p_mut.fc1_w[i];
                    p_mut.fc1_w[i] = orig + d;
                    let v = eval_loss(&p_mut, &x_ref);
                    p_mut.fc1_w[i] = orig;
                    v
                }),
            );
        }
        // Check fc1_b
        {
            let mut p_mut = proj.clone();
            let x_ref = x.clone();
            check_slice(
                "fc1_b",
                &grads.fc1_b,
                Box::new(move |i, d| {
                    let orig = p_mut.fc1_b[i];
                    p_mut.fc1_b[i] = orig + d;
                    let v = eval_loss(&p_mut, &x_ref);
                    p_mut.fc1_b[i] = orig;
                    v
                }),
            );
        }
        // Check fc2_w
        {
            let mut p_mut = proj.clone();
            let x_ref = x.clone();
            check_slice(
                "fc2_w",
                &grads.fc2_w,
                Box::new(move |i, d| {
                    let orig = p_mut.fc2_w[i];
                    p_mut.fc2_w[i] = orig + d;
                    let v = eval_loss(&p_mut, &x_ref);
                    p_mut.fc2_w[i] = orig;
                    v
                }),
            );
        }
        // Check fc2_b
        {
            let mut p_mut = proj.clone();
            let x_ref = x.clone();
            check_slice(
                "fc2_b",
                &grads.fc2_b,
                Box::new(move |i, d| {
                    let orig = p_mut.fc2_b[i];
                    p_mut.fc2_b[i] = orig + d;
                    let v = eval_loss(&p_mut, &x_ref);
                    p_mut.fc2_b[i] = orig;
                    v
                }),
            );
        }
        // Check norm_gamma (for LearnedGammaRmsNorm)
        if mode == AdapterNormMode::LearnedGammaRmsNorm {
            let mut p_mut = proj.clone();
            let x_ref = x.clone();
            check_slice(
                "norm_gamma",
                &grads.norm_gamma,
                Box::new(move |i, d| {
                    let orig = p_mut.norm_gamma[i];
                    p_mut.norm_gamma[i] = orig + d;
                    let v = eval_loss(&p_mut, &x_ref);
                    p_mut.norm_gamma[i] = orig;
                    v
                }),
            );
        }
        // Check safetensors roundtrip
        let tmp = tempfile::NamedTempFile::new().unwrap();
        proj.save_safetensors(tmp.path()).unwrap();
        let loaded = VisionProjector::load_safetensors(tmp.path(), 1e-5).unwrap();
        assert_eq!(loaded.in_dim, in_dim);
        assert_eq!(loaded.out_dim, out_dim);
        assert_eq!(loaded.norm_mode, mode);
        proj.fc1_b[0] += 0.0; // silence mut
    }

    #[test]
    fn gradcheck_muse_weightless_rmsnorm() {
        run_gradcheck(AdapterNormMode::WeightlessRmsNorm);
    }

    #[test]
    fn gradcheck_oss120b_learned_gamma_rmsnorm() {
        run_gradcheck(AdapterNormMode::LearnedGammaRmsNorm);
    }

    #[test]
    fn dory2_audio_projector_safetensors_contract_and_rms() {
        let target = TargetLlm::Dory2;
        assert_eq!(target.hidden_size(), 3072);
        assert_eq!(target.norm_mode(), AdapterNormMode::LearnedGammaRmsNorm);
        assert!((target.default_gamma_init() - 0.020).abs() < 1e-9);
        assert!((target.rms_norm_eps() - 1e-5).abs() < 1e-12);

        let proj = AudioProjector::new_for_modality(
            BiweaveModality::Audio,
            16,
            12,
            target.norm_mode(),
            target.rms_norm_eps(),
            target.default_gamma_init(),
            99,
        );
        let x: Vec<f64> = (0..3 * 16).map(|i| ((i as f64) * 0.41).sin()).collect();
        let (y, _) = proj.forward(&x, 3).unwrap();
        let rms = (y.iter().map(|v| v * v).sum::<f64>() / (y.len() as f64)).sqrt();
        assert!(
            (rms - 0.020).abs() < 1e-3,
            "Dory2 AudioProjector initial output RMS should match embed_tokens (~0.020), got {rms}"
        );

        let tmp = tempfile::NamedTempFile::new().unwrap();
        proj.save_safetensors(tmp.path()).unwrap();
        let raw = std::fs::read(tmp.path()).unwrap();
        let st = SafeTensors::deserialize(&raw).unwrap();
        assert!(st.tensor("audio_proj.fc1.weight").is_ok());
        assert!(st.tensor("audio_proj.fc1.bias").is_ok());
        assert!(st.tensor("audio_proj.fc2.weight").is_ok());
        assert!(st.tensor("audio_proj.fc2.bias").is_ok());
        assert!(st.tensor("audio_proj.norm.gamma").is_ok());
        assert!(st.tensor("vision_proj.fc1.weight").is_err());

        let loaded = AudioProjector::load_safetensors(tmp.path(), 1e-5).unwrap();
        assert_eq!(loaded.modality, BiweaveModality::Audio);
        assert_eq!(loaded.in_dim, 16);
        assert_eq!(loaded.out_dim, 12);
        assert_eq!(loaded.norm_mode, AdapterNormMode::LearnedGammaRmsNorm);
        assert_eq!(loaded.norm_gamma.len(), 12);
        assert!((loaded.norm_gamma[0] - 0.020).abs() < 1e-6);
    }
}
