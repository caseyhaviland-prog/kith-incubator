// SPDX-License-Identifier: Apache-2.0
//! Canonical Biweave v0.2.0 Qwen4-35B-A3B ViT, Qwen3-ASR-1.7B AuT & Per-LLM Adapter configuration.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterNormMode {
    /// Muse Glimmer 1.5 (H=6656): text tokens undergo weightless RMSNorm (RMS=1.0, eps=1e-5);
    /// multimodal tokens scatter after embed_norm, so projector ends with weightless RMSNorm.
    WeightlessRmsNorm,
    /// Unnormalized residual-stream LLMs (e.g. oss120b H=2880 RMS~0.08, Dory2/Tetractys v4
    /// H=3072 measured embed_tokens RMS=0.019915 / p50=0.020216): projector ends with
    /// RMSNorm(eps) * learned_gamma initialized to empirical mean_tok_rms(embed_tokens).
    LearnedGammaRmsNorm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BiweaveModality {
    Vision,
    Audio,
}

impl BiweaveModality {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "vision" | "image" | "video" => Ok(Self::Vision),
            "audio" | "hearing" | "speech" => Ok(Self::Audio),
            other => bail!("unsupported --modality `{other}` (expected `vision` or `audio`)"),
        }
    }

    #[inline]
    pub const fn in_dim(self) -> usize {
        match self {
            Self::Vision => 4608,
            Self::Audio => 1024,
        }
    }

    #[inline]
    pub const fn tensor_prefix(self) -> &'static str {
        match self {
            Self::Vision => "vision_proj",
            Self::Audio => "audio_proj",
        }
    }

    #[inline]
    pub const fn format_tag(self) -> &'static str {
        match self {
            Self::Vision => "vision_proj_v1",
            Self::Audio => "audio_proj_v1",
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vision => "vision",
            Self::Audio => "audio",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetLlm {
    /// Muse Glimmer 1.5 (H=6656, WeightlessRmsNorm RMS=1.0, eps=1e-5)
    Muse,
    /// oss120b / Hearth (H=2880, LearnedGammaRmsNorm gamma_init=0.08, eps=1e-5)
    Oss120b,
    /// Dory 2.0-4B / Tetractys v4 (H=3072, NoPE, LearnedGammaRmsNorm gamma_init=0.020, eps=1e-5)
    /// Exact measured `model.embed_tokens.weight` RMS on rows 0..4096: mean=0.019915, p50=0.020216.
    Dory2,
}

impl TargetLlm {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "muse" | "muse-glimmer" | "muse_glimmer_1.5" | "glimmer" => Ok(Self::Muse),
            "oss120b" | "oss" | "hearth" => Ok(Self::Oss120b),
            "dory2" | "dory" | "tetractys" | "tetractys-v4" | "tetractys_v4" => Ok(Self::Dory2),
            other => bail!("unsupported --target `{other}` (expected `muse`, `oss120b`, or `dory2`)"),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Muse => "muse_glimmer_1.5",
            Self::Oss120b => "oss120b",
            Self::Dory2 => "dory2",
        }
    }

    #[inline]
    pub const fn hidden_size(self) -> usize {
        match self {
            Self::Muse => 6656,
            Self::Oss120b => 2880,
            Self::Dory2 => 3072,
        }
    }

    #[inline]
    pub const fn rms_norm_eps(self) -> f64 {
        1e-5
    }

    #[inline]
    pub const fn norm_mode(self) -> AdapterNormMode {
        match self {
            Self::Muse => AdapterNormMode::WeightlessRmsNorm,
            Self::Oss120b | Self::Dory2 => AdapterNormMode::LearnedGammaRmsNorm,
        }
    }

    #[inline]
    pub const fn default_gamma_init(self) -> f64 {
        match self {
            Self::Muse => 1.0,
            Self::Oss120b => 0.08,
            Self::Dory2 => 0.020,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiweaveVisionConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub num_position_embeddings: usize,
    pub pos_grid_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub text_hidden_size: usize,
    pub adapter_norm_mode: AdapterNormMode,
    pub adapter_norm_eps: f32,
}

impl BiweaveVisionConfig {
    pub fn for_muse_glimmer_15() -> Self {
        Self {
            hidden_size: 1152,
            num_heads: 16,
            head_dim: 72,
            intermediate_size: 4304,
            num_layers: 27,
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            num_position_embeddings: 2304,
            pos_grid_size: 48,
            layer_norm_eps: 1e-6,
            rope_theta: 10000.0,
            text_hidden_size: 6656,
            adapter_norm_mode: AdapterNormMode::WeightlessRmsNorm,
            adapter_norm_eps: 1e-5,
        }
    }

    pub fn for_oss120b() -> Self {
        let mut c = Self::for_muse_glimmer_15();
        c.text_hidden_size = 2880;
        c.adapter_norm_mode = AdapterNormMode::LearnedGammaRmsNorm;
        c
    }

    pub fn for_dory2() -> Self {
        let mut c = Self::for_muse_glimmer_15();
        c.text_hidden_size = 3072;
        c.adapter_norm_mode = AdapterNormMode::LearnedGammaRmsNorm;
        c.adapter_norm_eps = 1e-5;
        c
    }

    #[inline]
    pub fn merge_area(&self) -> usize {
        self.spatial_merge_size * self.spatial_merge_size
    }

    #[inline]
    pub fn merged_hidden_size(&self) -> usize {
        self.hidden_size * self.merge_area()
    }

    #[inline]
    pub fn patch_dim_2d(&self) -> usize {
        self.in_channels * self.patch_size * self.patch_size
    }

    #[inline]
    pub fn patch_dim_3d(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

/// Exact matched-grid geometry for Stage-0 Teacher-Student distillation from Muse's
/// native ViT-G/14 (stride = 14 * 2 = 28 px/token) to Biweave's Qwen4 ViT (stride = 16 * 2 = 32 px/token).
/// Both teacher and student emit the exact same `(merged_h, merged_w)` token grid so token `(y, x)`
/// aligns 1:1 spatially with zero spatial interpolation distortion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatchedDistillGrid {
    pub merged_h: usize,
    pub merged_w: usize,
    pub muse_teacher_h_px: usize,
    pub muse_teacher_w_px: usize,
    pub qwen4_student_h_px: usize,
    pub qwen4_student_w_px: usize,
}

impl MatchedDistillGrid {
    pub fn from_merged_grid(merged_h: usize, merged_w: usize) -> Option<Self> {
        if merged_h == 0 || merged_w == 0 {
            return None;
        }
        Some(Self {
            merged_h,
            merged_w,
            muse_teacher_h_px: merged_h * 28,
            muse_teacher_w_px: merged_w * 28,
            qwen4_student_h_px: merged_h * 32,
            qwen4_student_w_px: merged_w * 32,
        })
    }

    #[inline]
    pub fn num_merged_tokens(&self) -> usize {
        self.merged_h * self.merged_w
    }
}
