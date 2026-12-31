// SPDX-License-Identifier: Apache-2.0
//! Biweave v0.2.0 — Shared All-Modality Trunk & Per-LLM Vision/Audio Projector Trainer.
//!
//! Pure-Rust, zero-Python implementation matching `annul`'s `kps::keel::biweave_vision`:
//! - Track 1 (Vision): Frozen 329-tensor `Qwen/Qwen4-35B-A3B` ViT trunk (`model.visual.*`,
//!   ignoring 4 native Qwen4 `merger.linear_fc{1,2}.*` tensors) with FP32-summed Conv2d fast path.
//! - Track 2 (Audio): Frozen 393-tensor `Qwen/Qwen3-ASR-1.7B` AuT trunk (`thinker.audio_tower.*`,
//!   ignoring 4 native `proj{1,2}.*` tensors) with 12.5 Hz `8x` Conv2d downsampling clock.
//! - Per-LLM trainable 2-layer MLP `vision_proj` (`4608 -> exact erf GELU -> H`) and
//!   `audio_proj` (`1024 -> exact erf GELU -> H`) with target-specific output RMSNorm calibration:
//!   * `Muse Glimmer 1.5` (`H=6656`): weightless RMSNorm (`RMS=1.0`, `eps=1e-5`) + `fc2` decay.
//!   * `oss120b` (`H=2880`): `RMSNorm(eps=1e-5) * learned_gamma` initialized to `0.08`.
//!   * `Dory 2.0-4B / Tetractys v4` (`H=3072`, NoPE): `RMSNorm(eps=1e-5) * learned_gamma`
//!     initialized to `0.020` (measured `model.embed_tokens.weight` RMS: mean `0.019915`, p50 `0.020216`).
//! - Stage-0 matched-grid (`(gh_m*28, gw_m*28)` vs `(gh_m*32, gw_m*32)`) Teacher-Student
//!   cosine feature distillation + Stage-1A frozen-`GlimmerBody` Layer-0 `dh0` E2E backprop.

pub mod audio_trunk;
pub mod cli;
pub mod config;
pub mod distill;
pub mod dory2_e2e;
pub mod e2e;
pub mod projector;
pub mod provenance;
pub mod trunk;
