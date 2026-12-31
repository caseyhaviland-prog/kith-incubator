// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Stage-0 Matched-Grid Teacher-Student Vision/Audio Projector Distillation CLI.
//!
//! Reads pre-extracted matched-grid safetensors shards containing:
//!   - `student_features`: `[N, in_dim]`  (`BF16` or `F32`, e.g., frozen Qwen4 ViT `4608` or Qwen3 AuT `1024`)
//!   - `teacher_features`: `[N, out_dim]` (`BF16` or `F32`, e.g., Muse 1.8B ViT+Adapter `6656` RMS=1.0)
//! Trains `VisionProjector` (`in_dim -> exact erf GELU -> out_dim -> TargetRMSNorm`) with
//! cosine-distance loss + linear warmup / cosine LR decay + decoupled AdamW (`fc2` weight decay),
//! evaluates held-out validation cosine similarity / MSE / RMS drift, and saves a safetensors
//! checkpoint directly loadable by `annul`'s `load_biweave_vision_projector_safetensors`.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use half::bf16;
use memmap2::Mmap;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::Dtype;
use safetensors::SafeTensors;
use serde::Serialize;

use super::config::{BiweaveModality, TargetLlm};
use super::distill::{cosine_distill_loss_and_grad, distill_step};
use super::projector::{ProjectorAdamW, VisionProjector};

#[derive(Args, Debug, Clone)]
pub struct BiweaveDistillCli {
    /// One or more matched-grid feature shards (.safetensors with `student_features` & `teacher_features`)
    #[arg(long = "shard", required = true)]
    pub shards: Vec<PathBuf>,
    /// Output projector safetensors path (loadable by annul `BiweaveVisionPipeline` / `BiweaveAudioPipeline`)
    #[arg(long)]
    pub out: PathBuf,
    /// Target LLM architecture: `muse` (H=6656 WeightlessRmsNorm), `oss120b` (H=2880 LearnedGamma 0.08),
    /// or `dory2` (H=3072 LearnedGamma 0.020, Tetractys v4)
    #[arg(long, default_value = "muse")]
    pub target: String,
    /// Modality projector contract: `vision` (`vision_proj.*`, in=4608) or `audio` (`audio_proj.*`, in=1024)
    #[arg(long, default_value = "vision")]
    pub modality: String,
    /// Optional existing projector checkpoint to resume from
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Optional initial learned RMS gamma override (defaults to target's measured embed_tokens RMS:
    /// oss120b=0.08, dory2=0.020, muse=1.0)
    #[arg(long)]
    pub gamma_init: Option<f64>,
    /// Mini-batch size in merged tokens per optimizer step
    #[arg(long, default_value_t = 256)]
    pub batch_tokens: usize,
    /// Number of full passes over training tokens
    #[arg(long, default_value_t = 3)]
    pub epochs: usize,
    /// Peak AdamW learning rate
    #[arg(long, default_value_t = 1e-3)]
    pub lr: f64,
    /// Linear warmup steps before cosine decay
    #[arg(long, default_value_t = 50)]
    pub warmup_steps: usize,
    /// Decoupled weight decay on fc2 (prevents radial drift under WeightlessRmsNorm)
    #[arg(long, default_value_t = 1e-2)]
    pub weight_decay_fc2: f64,
    /// Global L2 gradient clip norm
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f64,
    /// Fraction of tokens reserved for deterministic held-out validation (0.0..0.5)
    #[arg(long, default_value_t = 0.05)]
    pub val_frac: f64,
    /// Deterministic PRNG seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BiweaveDistillReceipt {
    pub target: String,
    pub modality: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub norm_mode: String,
    pub total_tokens: usize,
    pub train_tokens: usize,
    pub val_tokens: usize,
    pub steps: usize,
    pub init_val_cos_sim: f64,
    pub final_val_cos_sim: f64,
    pub init_val_loss: f64,
    pub final_val_loss: f64,
    pub final_val_mse: f64,
    pub pred_rms_mean: f64,
    pub teacher_rms_mean: f64,
    pub elapsed_sec: f64,
    pub out_path: String,
}

fn read_2d_tensor_f64(st: &SafeTensors<'_>, name: &str) -> Result<(usize, usize, Vec<f64>)> {
    let tv = st
        .tensor(name)
        .with_context(|| format!("missing tensor `{name}` in feature shard"))?;
    ensure!(
        tv.shape().len() == 2,
        "expected 2D tensor `{name}`, got {:?}",
        tv.shape()
    );
    let rows = tv.shape()[0];
    let cols = tv.shape()[1];
    let n = rows * cols;
    let raw = tv.data();
    let mut out = Vec::with_capacity(n);
    match tv.dtype() {
        Dtype::F32 => {
            ensure!(raw.len() == n * 4, "F32 byte size mismatch on `{name}`");
            for chunk in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(v as f64);
            }
        }
        Dtype::BF16 => {
            ensure!(raw.len() == n * 2, "BF16 byte size mismatch on `{name}`");
            for chunk in raw.chunks_exact(2) {
                let v = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                out.push(v as f64);
            }
        }
        Dtype::F64 => {
            ensure!(raw.len() == n * 8, "F64 byte size mismatch on `{name}`");
            for chunk in raw.chunks_exact(8) {
                let v = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(v);
            }
        }
        other => bail!("unsupported dtype {other:?} on `{name}` (expected BF16/F32/F64)"),
    }
    Ok((rows, cols, out))
}

fn load_feature_shards(shards: &[PathBuf]) -> Result<(usize, usize, usize, Vec<f64>, Vec<f64>)> {
    ensure!(!shards.is_empty(), "provide at least one --shard");
    let mut in_dim = 0usize;
    let mut out_dim = 0usize;
    let mut total_rows = 0usize;
    let mut all_student = Vec::new();
    let mut all_teacher = Vec::new();

    for p in shards {
        let f = File::open(p).with_context(|| format!("open shard {}", p.display()))?;
        let mmap = unsafe { Mmap::map(&f)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let (ns, id, sv) = read_2d_tensor_f64(&st, "student_features")?;
        let (nt, od, tv) = read_2d_tensor_f64(&st, "teacher_features")?;
        ensure!(
            ns == nt && ns > 0,
            "row mismatch in {}: student={ns} teacher={nt}",
            p.display()
        );
        if total_rows == 0 {
            in_dim = id;
            out_dim = od;
        } else {
            ensure!(
                id == in_dim && od == out_dim,
                "dim mismatch in {}: got ({id},{od}), expected ({in_dim},{out_dim})",
                p.display()
            );
        }
        total_rows += ns;
        all_student.extend_from_slice(&sv);
        all_teacher.extend_from_slice(&tv);
    }
    Ok((total_rows, in_dim, out_dim, all_student, all_teacher))
}

fn eval_split(
    proj: &VisionProjector,
    student: &[f64],
    teacher: &[f64],
    indices: &[usize],
    chunk_size: usize,
) -> Result<(f64, f64, f64, f64, f64)> {
    ensure!(!indices.is_empty(), "empty eval split");
    let id = proj.in_dim;
    let od = proj.out_dim;
    let mut total_loss = 0.0f64;
    let mut total_mse = 0.0f64;
    let mut pred_rms_sum = 0.0f64;
    let mut teach_rms_sum = 0.0f64;
    let mut count = 0usize;

    let mut bx = Vec::with_capacity(chunk_size * id);
    let mut bt = Vec::with_capacity(chunk_size * od);

    for chunk in indices.chunks(chunk_size.max(1)) {
        bx.clear();
        bt.clear();
        for &idx in chunk {
            bx.extend_from_slice(&student[idx * id..(idx + 1) * id]);
            bt.extend_from_slice(&teacher[idx * od..(idx + 1) * od]);
        }
        let n = chunk.len();
        let (pred, _) = proj.forward(&bx, n)?;
        let (loss, _) = cosine_distill_loss_and_grad(&pred, &bt, n, od)?;
        total_loss += loss * (n as f64);

        for r in 0..n {
            let pr = &pred[r * od..(r + 1) * od];
            let tr = &bt[r * od..(r + 1) * od];
            let mut mse_r = 0.0f64;
            let mut psq = 0.0f64;
            let mut tsq = 0.0f64;
            for c in 0..od {
                let d = pr[c] - tr[c];
                mse_r += d * d;
                psq += pr[c] * pr[c];
                tsq += tr[c] * tr[c];
            }
            total_mse += mse_r / (od as f64);
            pred_rms_sum += (psq / (od as f64)).sqrt();
            teach_rms_sum += (tsq / (od as f64)).sqrt();
        }
        count += n;
    }

    let mean_loss = total_loss / (count as f64);
    let mean_cos = 1.0 - mean_loss;
    let mean_mse = total_mse / (count as f64);
    Ok((
        mean_loss,
        mean_cos,
        mean_mse,
        pred_rms_sum / (count as f64),
        teach_rms_sum / (count as f64),
    ))
}

fn cosine_lr(base_lr: f64, step: usize, total_steps: usize, warmup: usize) -> f64 {
    if total_steps == 0 {
        return base_lr;
    }
    if warmup > 0 && step < warmup {
        return base_lr * ((step + 1) as f64 / warmup as f64);
    }
    let decay_steps = total_steps.saturating_sub(warmup).max(1);
    let prog = ((step.saturating_sub(warmup)) as f64 / decay_steps as f64).clamp(0.0, 1.0);
    let min_lr = base_lr * 0.05;
    min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
}

pub fn run_biweave_distill_cli(cli: BiweaveDistillCli) -> Result<BiweaveDistillReceipt> {
    let t0 = Instant::now();
    ensure!(cli.epochs > 0 && cli.batch_tokens > 0, "epochs and batch_tokens must be > 0");
    ensure!(cli.val_frac >= 0.0 && cli.val_frac < 0.5, "val_frac must be in [0.0, 0.5)");

    let target = TargetLlm::parse(&cli.target)?;
    let modality = BiweaveModality::parse(&cli.modality)?;
    let norm_mode = target.norm_mode();
    let gamma_init = cli.gamma_init.unwrap_or_else(|| target.default_gamma_init());
    let norm_eps = target.rms_norm_eps();

    let (total_tokens, in_dim, out_dim, student, teacher) = load_feature_shards(&cli.shards)?;
    ensure!(total_tokens >= 2, "need at least 2 tokens to train");

    // Deterministic shuffled train/val split
    let mut rng = ChaCha8Rng::seed_from_u64(cli.seed);
    let mut perm: Vec<usize> = (0..total_tokens).collect();
    for i in (1..perm.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let val_count = if cli.val_frac == 0.0 {
        1.min(total_tokens)
    } else {
        ((total_tokens as f64 * cli.val_frac).round() as usize)
            .max(1)
            .min(total_tokens - 1)
    };
    let val_idx = perm[..val_count].to_vec();
    let mut train_idx = perm[val_count..].to_vec();
    if train_idx.is_empty() {
        train_idx = val_idx.clone();
    }

    let mut proj = if let Some(ref res_p) = cli.resume {
        let mut loaded = VisionProjector::load_safetensors(res_p, norm_eps)?;
        ensure!(
            loaded.in_dim == in_dim && loaded.out_dim == out_dim,
            "resume checkpoint dims ({},{}) != shard dims ({in_dim},{out_dim})",
            loaded.in_dim,
            loaded.out_dim
        );
        loaded.modality = modality;
        loaded
    } else {
        VisionProjector::new_for_modality(modality, in_dim, out_dim, norm_mode, norm_eps, gamma_init, cli.seed)
    };

    let (init_val_loss, init_val_cos, _, _, _) =
        eval_split(&proj, &student, &teacher, &val_idx, cli.batch_tokens)?;

    let mut opt = ProjectorAdamW::new(&proj, cli.lr, cli.weight_decay_fc2);
    let steps_per_epoch = train_idx.len().div_ceil(cli.batch_tokens);
    let total_steps = steps_per_epoch * cli.epochs;
    let mut global_step = 0usize;

    let mut bx = Vec::with_capacity(cli.batch_tokens * in_dim);
    let mut bt = Vec::with_capacity(cli.batch_tokens * out_dim);

    for epoch in 0..cli.epochs {
        for i in (1..train_idx.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            train_idx.swap(i, j);
        }
        let mut ep_loss = 0.0f64;
        let mut ep_steps = 0usize;
        for chunk in train_idx.chunks(cli.batch_tokens) {
            bx.clear();
            bt.clear();
            for &idx in chunk {
                bx.extend_from_slice(&student[idx * in_dim..(idx + 1) * in_dim]);
                bt.extend_from_slice(&teacher[idx * out_dim..(idx + 1) * out_dim]);
            }
            opt.lr = cosine_lr(cli.lr, global_step, total_steps, cli.warmup_steps);
            let loss = distill_step(&mut proj, &mut opt, &bx, &bt, chunk.len(), cli.grad_clip)?;
            ep_loss += loss;
            ep_steps += 1;
            global_step += 1;
        }
        let (vl, vc, vmse, prms, trms) =
            eval_split(&proj, &student, &teacher, &val_idx, cli.batch_tokens)?;
        eprintln!(
            "[biweave-distill] epoch={}/{} train_loss={:.5} val_loss={:.5} val_cos={:.5} val_mse={:.5} rms(pred/teach)={:.3}/{:.3}",
            epoch + 1,
            cli.epochs,
            ep_loss / (ep_steps.max(1) as f64),
            vl,
            vc,
            vmse,
            prms,
            trms
        );
    }

    let (final_val_loss, final_val_cos, final_val_mse, pred_rms_mean, teacher_rms_mean) =
        eval_split(&proj, &student, &teacher, &val_idx, cli.batch_tokens)?;

    if let Some(parent) = cli.out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    proj.save_safetensors(Path::new(&cli.out))?;

    Ok(BiweaveDistillReceipt {
        target: target.as_str().to_string(),
        modality: modality.as_str().to_string(),
        in_dim,
        out_dim,
        norm_mode: format!("{norm_mode:?}"),
        total_tokens,
        train_tokens: train_idx.len(),
        val_tokens: val_idx.len(),
        steps: global_step,
        init_val_cos_sim: init_val_cos,
        final_val_cos_sim: final_val_cos,
        init_val_loss,
        final_val_loss,
        final_val_mse,
        pred_rms_mean,
        teacher_rms_mean,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        out_path: cli.out.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use std::collections::BTreeMap;

    #[test]
    fn biweave_distill_cli_roundtrip_and_val_convergence() {
        let dir = tempfile::tempdir().unwrap();
        let shard_path = dir.path().join("shard0.safetensors");
        let out_path = dir.path().join("muse_vision_proj.safetensors");

        let n = 32usize;
        let in_dim = 16usize;
        let out_dim = 12usize;
        // Generate linearly-projected + unit-RMS teacher targets so held-out validation converges cleanly
        let student_f32: Vec<f32> = (0..n * in_dim)
            .map(|i| (((i * 17 + 3) as f32) * 0.23).sin())
            .collect();
        let mut teacher_f32 = vec![0.0f32; n * out_dim];
        for r in 0..n {
            let mut sq = 0.0f32;
            for o in 0..out_dim {
                let mut acc = 0.0f32;
                for k in 0..in_dim {
                    let w = (((o * 31 + k * 7) as f32) * 0.19).cos() * 0.4;
                    acc += student_f32[r * in_dim + k] * w;
                }
                teacher_f32[r * out_dim + o] = acc;
                sq += acc * acc;
            }
            let inv = 1.0 / (sq / out_dim as f32 + 1e-5).sqrt();
            for o in 0..out_dim {
                teacher_f32[r * out_dim + o] *= inv;
            }
        }

        let sb: Vec<u8> = student_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tb: Vec<u8> = teacher_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut map = BTreeMap::new();
        map.insert(
            "student_features".to_string(),
            TensorView::new(Dtype::F32, vec![n, in_dim], &sb).unwrap(),
        );
        map.insert(
            "teacher_features".to_string(),
            TensorView::new(Dtype::F32, vec![n, out_dim], &tb).unwrap(),
        );
        let bytes = safetensors::serialize(&map, None).unwrap();
        std::fs::write(&shard_path, bytes).unwrap();

        let receipt = run_biweave_distill_cli(BiweaveDistillCli {
            shards: vec![shard_path],
            out: out_path.clone(),
            target: "muse".to_string(),
            modality: "vision".to_string(),
            resume: None,
            gamma_init: None,
            batch_tokens: 8,
            epochs: 25,
            lr: 2e-2,
            warmup_steps: 5,
            weight_decay_fc2: 1e-2,
            grad_clip: 1.0,
            val_frac: 0.2,
            seed: 7,
        })
        .unwrap();

        assert!(out_path.is_file());
        assert_eq!(receipt.modality, "vision");
        assert!(
            receipt.final_val_cos_sim > 0.90 && receipt.final_val_cos_sim > receipt.init_val_cos_sim + 0.5,
            "held-out val cosine failed to lift: init={:.4} final={:.4}",
            receipt.init_val_cos_sim,
            receipt.final_val_cos_sim
        );
        assert!((receipt.pred_rms_mean - 1.0).abs() < 1e-3);
        let loaded = VisionProjector::load_safetensors(&out_path, 1e-5).unwrap();
        assert_eq!(loaded.modality, BiweaveModality::Vision);
        assert_eq!(loaded.in_dim, in_dim);
        assert_eq!(loaded.out_dim, out_dim);
    }

    #[test]
    fn biweave_distill_cli_audio_dory2_roundtrip_and_val_convergence() {
        let dir = tempfile::tempdir().unwrap();
        let shard_path = dir.path().join("audio_shard0.safetensors");
        let out_path = dir.path().join("dory2_audio_proj.safetensors");

        let n = 32usize;
        let in_dim = 16usize;
        let out_dim = 12usize;
        let student_f32: Vec<f32> = (0..n * in_dim)
            .map(|i| (((i * 13 + 5) as f32) * 0.21).cos())
            .collect();
        let mut teacher_f32 = vec![0.0f32; n * out_dim];
        for r in 0..n {
            let mut sq = 0.0f32;
            for o in 0..out_dim {
                let mut acc = 0.0f32;
                for k in 0..in_dim {
                    let w = (((o * 29 + k * 11) as f32) * 0.17).sin() * 0.4;
                    acc += student_f32[r * in_dim + k] * w;
                }
                teacher_f32[r * out_dim + o] = acc;
                sq += acc * acc;
            }
            // Scale teacher targets to Dory2's measured embed_tokens RMS (~0.020)
            let inv = 0.020f32 / (sq / out_dim as f32 + 1e-5).sqrt();
            for o in 0..out_dim {
                teacher_f32[r * out_dim + o] *= inv;
            }
        }

        let sb: Vec<u8> = student_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tb: Vec<u8> = teacher_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut map = BTreeMap::new();
        map.insert(
            "student_features".to_string(),
            TensorView::new(Dtype::F32, vec![n, in_dim], &sb).unwrap(),
        );
        map.insert(
            "teacher_features".to_string(),
            TensorView::new(Dtype::F32, vec![n, out_dim], &tb).unwrap(),
        );
        let bytes = safetensors::serialize(&map, None).unwrap();
        std::fs::write(&shard_path, bytes).unwrap();

        let receipt = run_biweave_distill_cli(BiweaveDistillCli {
            shards: vec![shard_path],
            out: out_path.clone(),
            target: "dory2".to_string(),
            modality: "audio".to_string(),
            resume: None,
            gamma_init: None,
            batch_tokens: 8,
            epochs: 25,
            lr: 2e-2,
            warmup_steps: 5,
            weight_decay_fc2: 1e-2,
            grad_clip: 1.0,
            val_frac: 0.2,
            seed: 11,
        })
        .unwrap();

        assert!(out_path.is_file());
        assert_eq!(receipt.target, "dory2");
        assert_eq!(receipt.modality, "audio");
        assert!(
            receipt.final_val_cos_sim > 0.90 && receipt.final_val_cos_sim > receipt.init_val_cos_sim + 0.5,
            "Dory2 audio held-out val cosine failed to lift: init={:.4} final={:.4}",
            receipt.init_val_cos_sim,
            receipt.final_val_cos_sim
        );
        let raw = std::fs::read(&out_path).unwrap();
        let st = SafeTensors::deserialize(&raw).unwrap();
        assert!(st.tensor("audio_proj.fc1.weight").is_ok());
        assert!(st.tensor("audio_proj.norm.gamma").is_ok());
        let loaded = VisionProjector::load_safetensors(&out_path, 1e-5).unwrap();
        assert_eq!(loaded.modality, BiweaveModality::Audio);
        assert_eq!(loaded.in_dim, in_dim);
        assert_eq!(loaded.out_dim, out_dim);
    }
}
