// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust mmap `Qwen4-35B-A3B` Vision Trunk loader (329 bound BF16 tensors, 4 ignored
//! native Qwen4 merger MLPs), FP32-summed single-image Conv2d fast path (`w_sum_f32`),
//! and binary BF16 `4608`-dim feature cache I/O for zero-ViT-VRAM Colab L4 training.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use memmap2::Mmap;
use safetensors::tensor::Dtype;
use safetensors::SafeTensors;

use super::config::BiweaveVisionConfig;

pub const FEATURE_CACHE_MAGIC: &[u8; 8] = b"BWVF0200";

pub struct Qwen4TrunkMeta {
    pub bound_tensors: usize,
    pub ignored_native_mergers: usize,
    pub trunk_bf16_bytes: usize,
    /// Pre-summed FP32 Conv2d weight `[1152, 768]` (3.38 MiB) matching Conv3d `< 1e-5`.
    pub w_sum_f32: Vec<f32>,
}

/// Validates all 329 canonical `Qwen/Qwen4-35B-A3B` ViT trunk tensors in a safetensors file
/// (supporting both `model.visual.*` and stripped names), counts the 4 ignored native merger MLPs,
/// and computes the FP32 single-image summed Conv2d kernel `w_sum_f32`.
pub fn inspect_and_prepare_qwen4_trunk(
    path: &Path,
    cfg: &BiweaveVisionConfig,
) -> Result<Qwen4TrunkMeta> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)?;

    let find = |bare: &str| -> Result<safetensors::tensor::TensorView<'_>> {
        let full = format!("model.visual.{bare}");
        if let Ok(tv) = st.tensor(&full) {
            return Ok(tv);
        }
        st.tensor(bare)
            .with_context(|| format!("missing required Qwen4 trunk tensor `{bare}`"))
    };

    let mut bound = 0usize;
    let mut total_bytes = 0usize;
    let mut check = |bare: &str, expected: &[usize]| -> Result<Vec<u8>> {
        let tv = find(bare)?;
        ensure!(
            tv.dtype() == Dtype::BF16,
            "expected BF16 on `{bare}`, got {:?}",
            tv.dtype()
        );
        ensure!(
            tv.shape() == expected,
            "shape mismatch on `{bare}`: got {:?}, expected {:?}",
            tv.shape(),
            expected
        );
        bound += 1;
        total_bytes += tv.data().len();
        Ok(if bare == "patch_embed.proj.weight" {
            tv.data().to_vec()
        } else {
            Vec::new()
        })
    };

    let d = cfg.hidden_size;
    let f = cfg.intermediate_size;
    let p = cfg.patch_size;

    let pe_bytes = check(
        "patch_embed.proj.weight",
        &[d, cfg.in_channels, cfg.temporal_patch_size, p, p],
    )?;
    check("patch_embed.proj.bias", &[d])?;
    check("pos_embed.weight", &[cfg.num_position_embeddings, d])?;

    for l in 0..cfg.num_layers {
        let pfx = format!("blocks.{l}.");
        check(&format!("{pfx}norm1.weight"), &[d])?;
        check(&format!("{pfx}norm1.bias"), &[d])?;
        check(&format!("{pfx}attn.qkv.weight"), &[3 * d, d])?;
        check(&format!("{pfx}attn.qkv.bias"), &[3 * d])?;
        check(&format!("{pfx}attn.proj.weight"), &[d, d])?;
        check(&format!("{pfx}attn.proj.bias"), &[d])?;
        check(&format!("{pfx}norm2.weight"), &[d])?;
        check(&format!("{pfx}norm2.bias"), &[d])?;
        check(&format!("{pfx}mlp.linear_fc1.weight"), &[f, d])?;
        check(&format!("{pfx}mlp.linear_fc1.bias"), &[f])?;
        check(&format!("{pfx}mlp.linear_fc2.weight"), &[d, f])?;
        check(&format!("{pfx}mlp.linear_fc2.bias"), &[d])?;
    }
    check("merger.norm.weight", &[d])?;
    check("merger.norm.bias", &[d])?;

    let mut ignored = 0usize;
    for native in [
        "merger.linear_fc1.weight",
        "merger.linear_fc1.bias",
        "merger.linear_fc2.weight",
        "merger.linear_fc2.bias",
    ] {
        if find(native).is_ok() {
            ignored += 1;
        }
    }

    // Build FP32-summed single-image Conv2d kernel [d, 3 * 16 * 16]
    let plane = p * p;
    let stride_c_3d = cfg.temporal_patch_size * plane;
    let row_3d = cfg.in_channels * stride_c_3d;
    let row_2d = cfg.in_channels * plane;
    let mut w_sum_f32 = vec![0.0f32; d * row_2d];
    for o in 0..d {
        let src_row = &pe_bytes[o * row_3d * 2..(o + 1) * row_3d * 2];
        let dst_row = &mut w_sum_f32[o * row_2d..(o + 1) * row_2d];
        for c in 0..cfg.in_channels {
            let s0 = &src_row[c * stride_c_3d * 2..(c * stride_c_3d + plane) * 2];
            let s1 = &src_row[(c * stride_c_3d + plane) * 2..(c * stride_c_3d + 2 * plane) * 2];
            let dst_c = &mut dst_row[c * plane..(c + 1) * plane];
            for i in 0..plane {
                let a = bf16::from_le_bytes([s0[2 * i], s0[2 * i + 1]]).to_f32();
                let b = bf16::from_le_bytes([s1[2 * i], s1[2 * i + 1]]).to_f32();
                dst_c[i] = a + b;
            }
        }
    }

    ensure!(bound == 329, "expected 329 bound trunk tensors, got {bound}");
    Ok(Qwen4TrunkMeta {
        bound_tensors: bound,
        ignored_native_mergers: ignored,
        trunk_bf16_bytes: total_bytes,
        w_sum_f32,
    })
}

/// Write pre-extracted frozen `4608`-dim BF16 vision features to a compact NVMe cache file
/// (eliminating ViT VRAM overhead during Colab L4 projector & LLM training).
pub fn write_feature_cache_bf16(
    path: &Path,
    n_tokens: u32,
    dim: u32,
    features_f32: &[f32],
) -> Result<()> {
    ensure!(
        features_f32.len() == (n_tokens as usize) * (dim as usize),
        "feature slice length mismatch"
    );
    let mut f = File::create(path)?;
    f.write_all(FEATURE_CACHE_MAGIC)?;
    f.write_all(&n_tokens.to_le_bytes())?;
    f.write_all(&dim.to_le_bytes())?;
    let mut buf = Vec::with_capacity(features_f32.len() * 2);
    for &v in features_f32 {
        buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    f.write_all(&buf)?;
    Ok(())
}

/// Read a compact BF16 feature cache file back as f64 rows ready for projector training.
pub fn read_feature_cache_f64(path: &Path) -> Result<(usize, usize, Vec<f64>)> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr)?;
    if &hdr[0..8] != FEATURE_CACHE_MAGIC {
        bail!("invalid Biweave feature cache magic");
    }
    let n_tokens = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let dim = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    let mut raw = vec![0u8; n_tokens * dim * 2];
    f.read_exact(&mut raw)?;
    let vals = raw
        .chunks_exact(2)
        .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32() as f64)
        .collect();
    Ok((n_tokens, dim, vals))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_cache_roundtrip_and_optional_live_trunk_check() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let src: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.125).collect();
        write_feature_cache_bf16(tmp.path(), 4, 4, &src).unwrap();
        let (n, d, dst) = read_feature_cache_f64(tmp.path()).unwrap();
        assert_eq!((n, d), (4, 4));
        for (a, b) in src.iter().zip(dst.iter()) {
            assert!((*a as f64 - *b).abs() < 1e-2);
        }

        if let Ok(p) = std::env::var("BIWEAVE_QWEN4_TRUNK_PATH") {
            let cfg = BiweaveVisionConfig::for_muse_glimmer_15();
            let meta = inspect_and_prepare_qwen4_trunk(Path::new(&p), &cfg).unwrap();
            assert_eq!(meta.bound_tensors, 329);
            assert_eq!(meta.ignored_native_mergers, 4);
            assert_eq!(meta.w_sum_f32.len(), 1152 * 768);
        }
    }
}
