// SPDX-License-Identifier: Apache-2.0
//! Stage-0 Matched-Grid Teacher-Student Cosine Feature Distillation for Biweave.
//!
//! Aligns Biweave's frozen `Qwen4-35B-A3B` ViT (`4608`-dim features) through trainable
//! `vision_proj` directly onto `Muse Glimmer 1.5`'s native 1.8B ViT+Adapter output space
//! (`6656`-dim, `RMS=1.0`) using matched merged-token grids (`(gh_m*28, gw_m*28)` Teacher vs
//! `(gh_m*32, gw_m*32)` Student) — requiring ZERO 30B LLM weights in Colab L4 VRAM (`~7.1 GiB`).

use anyhow::{ensure, Result};

use super::projector::{ProjectorAdamW, VisionProjector};

/// Mean token-wise cosine distance `mean_t [1 - cos_sim(pred_t, target_t)]`
/// plus exact analytic gradient `dL/d(pred)`.
pub fn cosine_distill_loss_and_grad(
    pred: &[f64],
    target: &[f64],
    n_tokens: usize,
    dim: usize,
) -> Result<(f64, Vec<f64>)> {
    ensure!(n_tokens > 0 && dim > 0, "empty batch");
    ensure!(pred.len() == n_tokens * dim && target.len() == n_tokens * dim, "shape mismatch");
    const EPS: f64 = 1e-12;
    let inv_n = 1.0 / (n_tokens as f64);
    let mut total_loss = 0.0f64;
    let mut dpred = vec![0.0f64; n_tokens * dim];

    for t in 0..n_tokens {
        let p = &pred[t * dim..(t + 1) * dim];
        let q = &target[t * dim..(t + 1) * dim];
        let mut dot = 0.0f64;
        let mut np2 = 0.0f64;
        let mut nq2 = 0.0f64;
        for c in 0..dim {
            dot += p[c] * q[c];
            np2 += p[c] * p[c];
            nq2 += q[c] * q[c];
        }
        let np = (np2 + EPS).sqrt();
        let nq = (nq2 + EPS).sqrt();
        let inv_np_nq = 1.0 / (np * nq);
        let cos_sim = dot * inv_np_nq;
        total_loss += (1.0 - cos_sim) * inv_n;

        // d(1 - (p.q)/(||p|| ||q||))/dp = -(q/(||p|| ||q||) - cos_sim * p / ||p||^2)
        let dp = &mut dpred[t * dim..(t + 1) * dim];
        let inv_np2 = 1.0 / (np2 + EPS);
        for c in 0..dim {
            dp[c] = -inv_n * (q[c] * inv_np_nq - cos_sim * p[c] * inv_np2);
        }
    }
    Ok((total_loss, dpred))
}

/// One Stage-0 distillation optimization step on pre-extracted frozen Qwen4 `[N, 4608]`
/// features vs matched-grid Muse teacher `[N, 6656]` features.
pub fn distill_step(
    proj: &mut VisionProjector,
    opt: &mut ProjectorAdamW,
    student_4608: &[f64],
    teacher_target: &[f64],
    n_tokens: usize,
    grad_clip: f64,
) -> Result<f64> {
    let (pred, cache) = proj.forward(student_4608, n_tokens)?;
    let (loss, dpred) = cosine_distill_loss_and_grad(&pred, teacher_target, n_tokens, proj.out_dim)?;
    let grads = proj.backward(&cache, &dpred)?;
    opt.step_update(proj, &grads, grad_clip);
    Ok(loss)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biweave::config::{AdapterNormMode, MatchedDistillGrid};

    #[test]
    fn cosine_loss_gradcheck_and_stage0_convergence() {
        let grid = MatchedDistillGrid::from_merged_grid(4, 4).unwrap();
        assert_eq!(grid.muse_teacher_h_px, 112);
        assert_eq!(grid.qwen4_student_h_px, 128);
        assert_eq!(grid.num_merged_tokens(), 16);

        let n = 4;
        let in_dim = 12;
        let out_dim = 8;
        let mut proj = VisionProjector::new_init(
            in_dim,
            out_dim,
            AdapterNormMode::WeightlessRmsNorm,
            1e-5,
            1.0,
            7,
        );
        let x: Vec<f64> = (0..n * in_dim).map(|i| ((i as f64) * 0.29).sin()).collect();
        let target: Vec<f64> = (0..n * out_dim).map(|i| ((i as f64) * 0.43 + 1.0).cos()).collect();

        // 1. Finite-difference gradcheck on cosine_distill_loss_and_grad
        let (pred, _) = proj.forward(&x, n).unwrap();
        let (_, dpred) = cosine_distill_loss_and_grad(&pred, &target, n, out_dim).unwrap();
        let h = 1e-6;
        for i in 0..pred.len() {
            let mut p_plus = pred.clone();
            let mut p_minus = pred.clone();
            p_plus[i] += h;
            p_minus[i] -= h;
            let (lp, _) = cosine_distill_loss_and_grad(&p_plus, &target, n, out_dim).unwrap();
            let (lm, _) = cosine_distill_loss_and_grad(&p_minus, &target, n, out_dim).unwrap();
            let num = (lp - lm) / (2.0 * h);
            assert!(
                (dpred[i] - num).abs() < 1e-6,
                "cosine grad mismatch at {i}: {} vs {}",
                dpred[i],
                num
            );
        }

        // 2. Stage-0 optimization convergence test
        let mut opt = ProjectorAdamW::new(&proj, 2e-2, 1e-2);
        let loss0 = distill_step(&mut proj, &mut opt, &x, &target, n, 1.0).unwrap();
        let mut last = loss0;
        for _ in 0..120 {
            last = distill_step(&mut proj, &mut opt, &x, &target, n, 1.0).unwrap();
        }
        assert!(
            last < 0.01 && last < loss0 * 0.05,
            "Stage-0 cosine distillation failed to converge: start={loss0:.4} end={last:.4}"
        );
    }
}
