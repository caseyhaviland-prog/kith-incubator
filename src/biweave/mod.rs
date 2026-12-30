// SPDX-License-Identifier: Apache-2.0
//! Biweave v0.2.0 — Shared All-Modality Trunk & Per-LLM Vision Projector Trainer.
//!
//! Pure-Rust, zero-Python implementation matching `annul`'s `kps::keel::biweave_vision`:
//! - Frozen 329-tensor `Qwen/Qwen4-35B-A3B` ViT trunk (`model.visual.*`, ignoring 4 native
//!   Qwen4 `merger.linear_fc{1,2}.*` tensors) with FP32-summed single-image Conv2d fast path.
//! - Per-LLM trainable 2-layer MLP `vision_proj` (`4608 -> exact erf GELU -> llm_hidden`)
//!   with target-specific output RMSNorm calibration:
//!   * `Muse Glimmer 1.5` (`H=6656`): weightless RMSNorm (`RMS=1.0`, `eps=1e-5`) + `fc2` decay.
//!   * `oss120b` (`H=2880`): `RMSNorm(eps=1e-5) * learned_gamma` initialized to `mean_tok_rms`.
//! - Stage-0 matched-grid (`(gh_m*28, gw_m*28)` vs `(gh_m*32, gw_m*32)`) Teacher-Student
//!   cosine feature distillation so `Muse 30B` vision alignment trains on a 24 GB Colab L4
//!   with zero 30B LLM weights loaded.

pub mod config;
pub mod distill;
pub mod projector;
pub mod trunk;
