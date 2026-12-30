// SPDX-License-Identifier: Apache-2.0
//! Canonical Biweave v0.2.0 Qwen4-35B-A3B ViT & Per-LLM Adapter configuration.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterNormMode {
    /// Muse Glimmer 1.5 (H=6656): text tokens undergo weightless RMSNorm (RMS=1.0, eps=1e-5);
    /// vision tokens scatter after embed_norm, so vision_proj ends with weightless RMSNorm.
    WeightlessRmsNorm,
    /// oss120b / Hearth (H=2880): raw Q8_0 token_embd enters layer 0 with NO embedding RMSNorm
    /// (empirical RMS ~0.04-0.12). vision_proj ends with RMSNorm * learned_gamma(init=sigma_emb).
    LearnedGammaRmsNorm,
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
