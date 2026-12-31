// SPDX-License-Identifier: Apache-2.0
//! End-to-End Frozen-LLM Biweave Projector Training Step & Layer-0 `dh0` Backprop.
//!
//! Chains `VisionProjector::forward` -> post-`embed_norm` scatter onto frozen `GlimmerBody` ->
//! full Transformer + `lm_head` CE forward/backward -> exact `dL/dh0` gather at `vis_rows` ->
//! `VisionProjector::backward` -> `ProjectorAdamW::step_update`.

use anyhow::{ensure, Result};

use crate::glimmer::body::{GlimmerBackend, GlimmerBody};

use super::projector::{ProjectorAdamW, VisionProjector};
pub use super::dory2_e2e::{
    dory2_e2e_projector_step, validate_dory2_projector_radial_guard, Dory2Body, Dory2Config,
    Dory2LayerType, DORY2_GAMMA_RMS_MAX, DORY2_GAMMA_RMS_MIN,
};

/// One complete Stage-1A end-to-end multimodal projector update step through a frozen
/// `GlimmerBody` (Muse Glimmer 1.5). Zero LLM weights are modified; gradients flow strictly
/// through `dL/dh0` at `vis_rows` back into `VisionProjector`.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_e2e_projector_step(
    body: &GlimmerBody,
    proj: &mut VisionProjector,
    opt: &mut ProjectorAdamW,
    tokens: &[u32],
    loss_mask: &[bool],
    student_features: &[f64],
    vis_rows: &[usize],
    grad_clip: f64,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, usize)> {
    let n_vis = vis_rows.len();
    let h = body.cfg.hidden_size;
    ensure!(proj.out_dim == h, "projector out_dim ({}) != llm hidden ({h})", proj.out_dim);
    ensure!(
        student_features.len() == n_vis * proj.in_dim,
        "student_features len mismatch"
    );

    if n_vis == 0 {
        let (ce, n_sup, _dh0) =
            body.forward_multimodal_loss_and_dh0_on(tokens, loss_mask, &[], &[], backend)?;
        return Ok((ce, n_sup));
    }

    let (vis_embeds, cache) = proj.forward(student_features, n_vis)?;
    let (ce, n_sup, dh0) =
        body.forward_multimodal_loss_and_dh0_on(tokens, loss_mask, &vis_embeds, vis_rows, backend)?;

    let mut d_vis = vec![0.0f64; n_vis * h];
    for (i, &row) in vis_rows.iter().enumerate() {
        d_vis[i * h..(i + 1) * h].copy_from_slice(&dh0[row * h..(row + 1) * h]);
    }
    let grads = proj.backward(&cache, &d_vis)?;
    opt.step_update(proj, &grads, grad_clip);
    Ok((ce, n_sup))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biweave::config::AdapterNormMode;
    use crate::glimmer::body::GlimmerLora;
    use crate::glimmer::config::GlimmerConfig;

    #[test]
    fn glimmer_e2e_dh0_projector_gradcheck_invariance_and_convergence() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 123);
        let h = cfg.hidden_size;
        let in_dim = 12;

        let tokens = vec![1, 5, 9, 14, 22, 31, 7];
        let mask = vec![false, false, false, true, true, true, false];
        let vis_rows = vec![1usize, 2usize];

        // 1. Zero-diff text invariance when n_vis == 0 (Delta-CE == 0.000000000)
        let empty_lora = GlimmerLora::empty(&cfg);
        let (ce_text, n_sup_text, _) = body.forward_loss_and_grads(&tokens, &mask, &empty_lora).unwrap();
        let (ce_mm0, n_sup_mm0, _) = body
            .forward_multimodal_loss_and_dh0_on(&tokens, &mask, &[], &[], GlimmerBackend::Cpu)
            .unwrap();
        assert_eq!(n_sup_text, n_sup_mm0);
        assert!(
            (ce_text - ce_mm0).abs() < 1e-12,
            "n_vis==0 invariance violated: text={ce_text} mm0={ce_mm0}"
        );

        // 2. Full end-to-end f64 centered finite-difference gradcheck through 4-layer GlimmerBody!
        let mut proj = VisionProjector::new_init(
            in_dim,
            h,
            AdapterNormMode::WeightlessRmsNorm,
            1e-5,
            1.0,
            77,
        );
        let feats: Vec<f64> = (0..vis_rows.len() * in_dim)
            .map(|i| ((i as f64) * 0.37 + 0.2).sin())
            .collect();

        let eval_ce = |p: &VisionProjector| -> f64 {
            let (ve, _) = p.forward(&feats, vis_rows.len()).unwrap();
            let (ce, _, _) = body
                .forward_multimodal_loss_and_dh0_on(&tokens, &mask, &ve, &vis_rows, GlimmerBackend::Cpu)
                .unwrap();
            ce
        };

        let (ve, cache) = proj.forward(&feats, vis_rows.len()).unwrap();
        let (ce0, n_sup, dh0) = body
            .forward_multimodal_loss_and_dh0_on(&tokens, &mask, &ve, &vis_rows, GlimmerBackend::Cpu)
            .unwrap();
        assert_eq!(n_sup, 3);
        let mut d_vis = vec![0.0f64; vis_rows.len() * h];
        for (i, &r) in vis_rows.iter().enumerate() {
            d_vis[i * h..(i + 1) * h].copy_from_slice(&dh0[r * h..(r + 1) * h]);
        }
        let grads = proj.backward(&cache, &d_vis).unwrap();

        let eps = 1e-6f64;
        for idx in [0usize, 7, 19] {
            // fc1_w
            let mut p = proj.clone();
            p.fc1_w[idx] += eps;
            let lp = eval_ce(&p);
            p.fc1_w[idx] -= 2.0 * eps;
            let lm = eval_ce(&p);
            let fd = (lp - lm) / (2.0 * eps);
            let ag = grads.fc1_w[idx];
            let tol = 1e-4 * ag.abs().max(fd.abs()) + 1e-6;
            assert!(
                (ag - fd).abs() <= tol,
                "E2E fc1_w[{idx}] grad mismatch: ag={ag:.8e} fd={fd:.8e}"
            );

            // fc2_w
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
                "E2E fc2_w[{idx}] grad mismatch: ag={ag2:.8e} fd={fd2:.8e}"
            );
        }

        // 3. E2E AdamW convergence through frozen GlimmerBody (unit-RMS prefix tokens)!
        let mut opt = ProjectorAdamW::new(&proj, 5e-2, 1e-2);
        let mut last_ce = ce0;
        for _ in 0..40 {
            let (ce, _) = glimmer_e2e_projector_step(
                &body,
                &mut proj,
                &mut opt,
                &tokens,
                &mask,
                &feats,
                &vis_rows,
                1.0,
                GlimmerBackend::Cpu,
            )
            .unwrap();
            last_ce = ce;
        }
        assert!(
            last_ce < ce0 - 0.15,
            "E2E frozen-GlimmerBody projector step failed to reduce CE: start={ce0:.4} end={last_ce:.4}"
        );
    }

    #[test]
    fn glimmer_e2e_audio_projector_gradcheck_invariance_and_convergence() {
        use crate::biweave::config::{BiweaveModality, TargetLlm};
        use crate::biweave::projector::AudioProjector;

        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 456);
        let h = cfg.hidden_size;
        let aud_in_dim = 10;

        let tokens = vec![2, 6, 11, 18, 25, 33, 9];
        let mask = vec![false, false, false, true, true, true, false];
        let aud_rows = vec![1usize, 2usize];

        // 1. Exact n_aud == 0 invariance through glimmer_e2e_projector_step
        let mut proj = AudioProjector::new_for_modality(
            BiweaveModality::Audio,
            aud_in_dim,
            h,
            TargetLlm::Dory2.norm_mode(),
            TargetLlm::Dory2.rms_norm_eps(),
            TargetLlm::Dory2.default_gamma_init(),
            88,
        );
        let mut opt0 = ProjectorAdamW::new(&proj, 5e-2, 1e-2);
        let (ce_text, n_sup_text, _) = body
            .forward_multimodal_loss_and_dh0_on(&tokens, &mask, &[], &[], GlimmerBackend::Cpu)
            .unwrap();
        let (ce_aud0, n_sup_aud0) = glimmer_e2e_projector_step(
            &body,
            &mut proj,
            &mut opt0,
            &tokens,
            &mask,
            &[],
            &[],
            1.0,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert_eq!(n_sup_text, n_sup_aud0);
        assert!(
            (ce_text - ce_aud0).abs() < 1e-12,
            "n_aud==0 invariance violated: text={ce_text} aud0={ce_aud0}"
        );

        // 2. Full f64 centered finite-difference gradcheck for AudioProjector (fc1_w, fc2_w, norm_gamma)
        let feats: Vec<f64> = (0..aud_rows.len() * aud_in_dim)
            .map(|i| ((i as f64) * 0.53 - 0.1).cos())
            .collect();
        let eval_ce = |p: &AudioProjector| -> f64 {
            let (ae, _) = p.forward(&feats, aud_rows.len()).unwrap();
            let (ce, _, _) = body
                .forward_multimodal_loss_and_dh0_on(&tokens, &mask, &ae, &aud_rows, GlimmerBackend::Cpu)
                .unwrap();
            ce
        };

        let (ae, cache) = proj.forward(&feats, aud_rows.len()).unwrap();
        let (ce0, n_sup, dh0) = body
            .forward_multimodal_loss_and_dh0_on(&tokens, &mask, &ae, &aud_rows, GlimmerBackend::Cpu)
            .unwrap();
        assert_eq!(n_sup, 3);
        let mut d_aud = vec![0.0f64; aud_rows.len() * h];
        for (i, &r) in aud_rows.iter().enumerate() {
            d_aud[i * h..(i + 1) * h].copy_from_slice(&dh0[r * h..(r + 1) * h]);
        }
        let grads = proj.backward(&cache, &d_aud).unwrap();

        let eps = 1e-6f64;
        for idx in [0usize, 5, 13] {
            let mut p1 = proj.clone();
            p1.fc1_w[idx] += eps;
            let lp = eval_ce(&p1);
            p1.fc1_w[idx] -= 2.0 * eps;
            let lm = eval_ce(&p1);
            let fd = (lp - lm) / (2.0 * eps);
            let ag = grads.fc1_w[idx];
            let tol = 1e-4 * ag.abs().max(fd.abs()) + 1e-6;
            assert!((ag - fd).abs() <= tol, "Audio E2E fc1_w[{idx}] mismatch: ag={ag:.8e} fd={fd:.8e}");

            let mut p2 = proj.clone();
            p2.fc2_w[idx] += eps;
            let lp2 = eval_ce(&p2);
            p2.fc2_w[idx] -= 2.0 * eps;
            let lm2 = eval_ce(&p2);
            let fd2 = (lp2 - lm2) / (2.0 * eps);
            let ag2 = grads.fc2_w[idx];
            let tol2 = 1e-4 * ag2.abs().max(fd2.abs()) + 1e-6;
            assert!((ag2 - fd2).abs() <= tol2, "Audio E2E fc2_w[{idx}] mismatch: ag={ag2:.8e} fd={fd2:.8e}");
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
            assert!((ag - fd).abs() <= tol, "Audio E2E norm_gamma[{idx}] mismatch: ag={ag:.8e} fd={fd:.8e}");
        }

        // 3. E2E AdamW convergence for AudioProjector (LearnedGammaRmsNorm, Dory2 gamma_init=0.020)
        let mut opt = ProjectorAdamW::new(&proj, 5e-2, 1e-2);
        let mut last_ce = ce0;
        for _ in 0..40 {
            let (ce, _) = glimmer_e2e_projector_step(
                &body,
                &mut proj,
                &mut opt,
                &tokens,
                &mask,
                &feats,
                &aud_rows,
                1.0,
                GlimmerBackend::Cpu,
            )
            .unwrap();
            last_ce = ce;
        }
        assert!(
            last_ce < ce0 - 0.15,
            "E2E frozen-GlimmerBody AudioProjector failed to reduce CE: start={ce0:.4} end={last_ce:.4}"
        );
    }
}
