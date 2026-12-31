// SPDX-License-Identifier: Apache-2.0
//! Track 2 (Audio / STT In): `Qwen/Qwen3-ASR-1.7B` AuT Audio Trunk (`thinker.audio_tower.`)
//! validator and 12.5 Hz Conv2d downsampling geometry.
//!
//! Strict 393-tensor frozen trunk contract:
//! - Binds 393 canonical BF16 tensors:
//!   * `conv2d1.{weight [480,1,3,3], bias [480]}`
//!   * `conv2d2.{weight [480,480,3,3], bias [480]}`
//!   * `conv2d3.{weight [480,480,3,3], bias [480]}`
//!   * `conv_out.weight [1024, 7680]` (`480 * (128 / 8) = 7680`)
//!   * 24 x 16 transformer block tensors (`d_model=1024, heads=16, ffn=4096`)
//!   * `ln_post.{weight [1024], bias [1024]}`
//! - Explicitly ignores the 4 native Qwen3-ASR `proj{1,2}.{weight,bias}` tensors so
//!   per-LLM `audio_proj` (`1024 -> GELU -> llm_hidden`) replaces them cleanly.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use memmap2::Mmap;
use safetensors::tensor::Dtype;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

/// Magic header for `biweave_audio_stage0_cuda --dump-features` binary feature + transcript caches.
pub const BWAF0001_MAGIC: u64 = 0x4257_4146_3030_3031;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiweaveAudioConfig {
    pub num_mel_bins: usize,
    pub downsample_hidden_size: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub conv_chunksize: usize,
    pub sample_rate_hz: usize,
    pub hop_length: usize,
}

impl BiweaveAudioConfig {
    pub fn for_qwen3_asr_17b() -> Self {
        Self {
            num_mel_bins: 128,
            downsample_hidden_size: 480,
            d_model: 1024,
            encoder_layers: 24,
            encoder_attention_heads: 16,
            encoder_ffn_dim: 4096,
            conv_chunksize: 500,
            sample_rate_hz: 16_000,
            hop_length: 160,
        }
    }

    /// Output length after one `Conv2d(kernel=3, stride=2, padding=1)` stage.
    #[inline]
    pub fn conv2d_stride2_len(n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (n + 1) / 2
        }
    }

    /// Output length after all three `Conv2d(k=3, s=2, p=1)` stages (`8x` downsample).
    /// Maps 100 Hz mel frames (`16 kHz / 160 hop`) to the exact **12.5 Hz** Biweave audio clock.
    #[inline]
    pub fn output_frames_after_8x_conv(mel_frames: usize) -> usize {
        let s1 = Self::conv2d_stride2_len(mel_frames);
        let s2 = Self::conv2d_stride2_len(s1);
        Self::conv2d_stride2_len(s2)
    }

    /// Mel-frequency bins after the 3 stride-2 Conv2d stages (`128 -> 64 -> 32 -> 16`).
    #[inline]
    pub fn mel_bins_after_8x_conv(&self) -> usize {
        Self::output_frames_after_8x_conv(self.num_mel_bins)
    }

    /// Flattened channel*freq dimension entering `conv_out.weight` (`480 * 16 = 7680`).
    #[inline]
    pub fn conv_out_in_features(&self) -> usize {
        self.downsample_hidden_size * self.mel_bins_after_8x_conv()
    }

    /// Compute total 12.5 Hz output tokens for a 16 kHz PCM buffer chunked into `8.0s` windows
    /// (`800` mel frames per full window -> exact `100` tokens = `12.5 Hz`).
    pub fn tokens_for_pcm_samples(&self, n_samples: usize) -> usize {
        if n_samples == 0 {
            return 0;
        }
        let mel_frames = n_samples / self.hop_length;
        Self::output_frames_after_8x_conv(mel_frames)
    }
}

pub struct Qwen3AudioTrunkMeta {
    pub bound_tensors: usize,
    pub ignored_native_projs: usize,
    pub trunk_bf16_bytes: usize,
}

/// Validates all 393 canonical `Qwen/Qwen3-ASR-1.7B` `thinker.audio_tower.*` BF16 tensors
/// (supporting prefixed or stripped names) and verifies the 4 ignored native projector tensors.
pub fn inspect_qwen3_audio_trunk(
    path: &Path,
    cfg: &BiweaveAudioConfig,
) -> Result<Qwen3AudioTrunkMeta> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)?;

    let find = |bare: &str| -> Result<safetensors::tensor::TensorView<'_>> {
        let full = format!("thinker.audio_tower.{bare}");
        if let Ok(tv) = st.tensor(&full) {
            return Ok(tv);
        }
        st.tensor(bare)
            .with_context(|| format!("missing required Qwen3 audio trunk tensor `{bare}`"))
    };

    let mut bound = 0usize;
    let mut total_bytes = 0usize;
    let mut check = |bare: &str, expected: &[usize]| -> Result<()> {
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
        Ok(())
    };

    let c = cfg.downsample_hidden_size;
    let d = cfg.d_model;
    let f = cfg.encoder_ffn_dim;
    let conv_in = cfg.conv_out_in_features();

    check("conv2d1.weight", &[c, 1, 3, 3])?;
    check("conv2d1.bias", &[c])?;
    check("conv2d2.weight", &[c, c, 3, 3])?;
    check("conv2d2.bias", &[c])?;
    check("conv2d3.weight", &[c, c, 3, 3])?;
    check("conv2d3.bias", &[c])?;
    check("conv_out.weight", &[d, conv_in])?;

    for l in 0..cfg.encoder_layers {
        let pfx = format!("layers.{l}.");
        check(&format!("{pfx}self_attn_layer_norm.weight"), &[d])?;
        check(&format!("{pfx}self_attn_layer_norm.bias"), &[d])?;
        check(&format!("{pfx}self_attn.q_proj.weight"), &[d, d])?;
        check(&format!("{pfx}self_attn.q_proj.bias"), &[d])?;
        check(&format!("{pfx}self_attn.k_proj.weight"), &[d, d])?;
        check(&format!("{pfx}self_attn.k_proj.bias"), &[d])?;
        check(&format!("{pfx}self_attn.v_proj.weight"), &[d, d])?;
        check(&format!("{pfx}self_attn.v_proj.bias"), &[d])?;
        check(&format!("{pfx}self_attn.out_proj.weight"), &[d, d])?;
        check(&format!("{pfx}self_attn.out_proj.bias"), &[d])?;
        check(&format!("{pfx}final_layer_norm.weight"), &[d])?;
        check(&format!("{pfx}final_layer_norm.bias"), &[d])?;
        check(&format!("{pfx}fc1.weight"), &[f, d])?;
        check(&format!("{pfx}fc1.bias"), &[f])?;
        check(&format!("{pfx}fc2.weight"), &[d, f])?;
        check(&format!("{pfx}fc2.bias"), &[d])?;
    }

    check("ln_post.weight", &[d])?;
    check("ln_post.bias", &[d])?;

    let mut ignored = 0usize;
    for native in ["proj1.weight", "proj1.bias", "proj2.weight", "proj2.bias"] {
        if find(native).is_ok() {
            ignored += 1;
        }
    }

    ensure!(bound == 393, "expected 393 bound audio trunk tensors, got {bound}");
    Ok(Qwen3AudioTrunkMeta {
        bound_tensors: bound,
        ignored_native_projs: ignored,
        trunk_bf16_bytes: total_bytes,
    })
}

/// Pure-Rust reader for `BWAF0001` binary audio feature + transcript caches emitted by
/// `tools/biweave_audio_stage0_cuda.cu --dump-features`.
///
/// Exact on-disk layout (little-endian):
/// - `magic: u64 = 0x4257414630303031` (`"BWAF0001"`)
/// - `num_clips: u64`
/// - `total_tokens: u64`
/// - `feat_dim: u32` (typically `1024`)
/// - `flags: u32` (`1` when UTF-8 transcripts are present, `0` otherwise)
/// - `clip_toks: [u32; num_clips]`
/// - `clip_text_lens: [u32; num_clips]`
/// - `all_au_bf16: [u16; total_tokens * feat_dim]`
/// - `all_texts: [u8; sum(clip_text_lens)]`
#[derive(Debug, Clone)]
pub struct BwafCacheReader {
    feat_dim: usize,
    flags: u32,
    clip_tok_offsets: Vec<usize>,
    clip_tok_counts: Vec<usize>,
    clip_text_offsets: Vec<usize>,
    clip_text_lens: Vec<usize>,
    features_bf16: Vec<u16>,
    texts_utf8: String,
}

impl BwafCacheReader {
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read BWAF0001 cache {}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= 32, "BWAF0001 cache truncated header ({} bytes)", bytes.len());
        let r_u64 = |off: usize| -> u64 {
            u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
        };
        let r_u32 = |off: usize| -> u32 {
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };

        let magic = r_u64(0);
        if magic != BWAF0001_MAGIC {
            bail!("invalid BWAF0001 magic: got 0x{magic:016x}, expected 0x{BWAF0001_MAGIC:016x}");
        }
        let num_clips = usize::try_from(r_u64(8)).context("num_clips overflow")?;
        let total_tokens = usize::try_from(r_u64(16)).context("total_tokens overflow")?;
        let feat_dim = r_u32(24) as usize;
        let flags = r_u32(28);
        ensure!(feat_dim > 0, "BWAF0001 feat_dim must be > 0");

        let table_bytes = num_clips
            .checked_mul(4)
            .and_then(|v| v.checked_mul(2))
            .context("BWAF0001 clip table byte overflow")?;
        let feat_elems = total_tokens
            .checked_mul(feat_dim)
            .context("BWAF0001 feature element count overflow")?;
        let feat_bytes = feat_elems
            .checked_mul(2)
            .context("BWAF0001 feature byte count overflow")?;
        let meta_end = 32usize
            .checked_add(table_bytes)
            .context("BWAF0001 header+table overflow")?;
        ensure!(
            bytes.len() >= meta_end,
            "BWAF0001 truncated clip tables (need {meta_end}, have {})",
            bytes.len()
        );

        let mut clip_tok_counts = Vec::with_capacity(num_clips);
        let mut clip_tok_offsets = Vec::with_capacity(num_clips);
        let mut tok_sum = 0usize;
        for i in 0..num_clips {
            let cnt = r_u32(32 + i * 4) as usize;
            clip_tok_offsets.push(tok_sum);
            clip_tok_counts.push(cnt);
            tok_sum = tok_sum.checked_add(cnt).context("BWAF0001 token sum overflow")?;
        }
        ensure!(
            tok_sum == total_tokens,
            "BWAF0001 token sum mismatch: header={total_tokens}, table_sum={tok_sum}"
        );

        let text_len_off = 32 + num_clips * 4;
        let mut clip_text_lens = Vec::with_capacity(num_clips);
        let mut clip_text_offsets = Vec::with_capacity(num_clips);
        let mut text_sum = 0usize;
        for i in 0..num_clips {
            let len = r_u32(text_len_off + i * 4) as usize;
            clip_text_offsets.push(text_sum);
            clip_text_lens.push(len);
            text_sum = text_sum.checked_add(len).context("BWAF0001 text sum overflow")?;
        }

        let feat_end = meta_end
            .checked_add(feat_bytes)
            .context("BWAF0001 feature end overflow")?;
        let total_expected = feat_end
            .checked_add(text_sum)
            .context("BWAF0001 total size overflow")?;
        ensure!(
            bytes.len() == total_expected,
            "BWAF0001 byte size mismatch: expected {total_expected}, got {}",
            bytes.len()
        );

        let mut features_bf16 = Vec::with_capacity(feat_elems);
        for chunk in bytes[meta_end..feat_end].chunks_exact(2) {
            features_bf16.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        let texts_utf8 = std::str::from_utf8(&bytes[feat_end..total_expected])
            .context("BWAF0001 transcript payload is not valid UTF-8")?
            .to_string();

        Ok(Self {
            feat_dim,
            flags,
            clip_tok_offsets,
            clip_tok_counts,
            clip_text_offsets,
            clip_text_lens,
            features_bf16,
            texts_utf8,
        })
    }

    #[inline]
    pub fn num_clips(&self) -> usize {
        self.clip_tok_counts.len()
    }

    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.features_bf16.len() / self.feat_dim
    }

    #[inline]
    pub fn feat_dim(&self) -> usize {
        self.feat_dim
    }

    #[inline]
    pub fn has_transcripts(&self) -> bool {
        (self.flags & 1) != 0
    }

    pub fn clip_num_tokens(&self, clip_idx: usize) -> Result<usize> {
        self.clip_tok_counts
            .get(clip_idx)
            .copied()
            .with_context(|| format!("clip_idx {clip_idx} out of range ({})", self.num_clips()))
    }

    pub fn clip_transcript(&self, clip_idx: usize) -> Result<&str> {
        ensure!(clip_idx < self.num_clips(), "clip_idx {clip_idx} out of range");
        let off = self.clip_text_offsets[clip_idx];
        let len = self.clip_text_lens[clip_idx];
        Ok(&self.texts_utf8[off..off + len])
    }

    /// Decode clip `[T, feat_dim]` BF16 features into FP32.
    pub fn clip_features_f32(&self, clip_idx: usize) -> Result<Vec<f32>> {
        ensure!(clip_idx < self.num_clips(), "clip_idx {clip_idx} out of range");
        let start = self.clip_tok_offsets[clip_idx] * self.feat_dim;
        let count = self.clip_tok_counts[clip_idx] * self.feat_dim;
        Ok(self.features_bf16[start..start + count]
            .iter()
            .map(|&raw| bf16::from_bits(raw).to_f32())
            .collect())
    }

    /// Decode clip `[T, feat_dim]` BF16 features into FP64 (ready for `AudioProjector::forward`).
    pub fn clip_features_f64(&self, clip_idx: usize) -> Result<Vec<f64>> {
        Ok(self
            .clip_features_f32(clip_idx)?
            .into_iter()
            .map(|v| v as f64)
            .collect())
    }
}

/// Write a `BWAF0001` binary audio feature + transcript cache matching `biweave_audio_stage0_cuda.cu`.
pub fn write_bwaf_cache(
    path: &Path,
    feat_dim: usize,
    clips: &[(&[f32], &str)],
) -> Result<()> {
    ensure!(feat_dim > 0, "feat_dim must be > 0");
    let mut tok_counts = Vec::with_capacity(clips.len());
    let mut text_lens = Vec::with_capacity(clips.len());
    let mut all_bf16: Vec<u16> = Vec::new();
    let mut all_text = String::new();
    let mut total_tokens = 0u64;

    for (feats, txt) in clips {
        ensure!(
            feats.len() % feat_dim == 0,
            "clip feature len {} not divisible by feat_dim {}",
            feats.len(),
            feat_dim
        );
        let nt = feats.len() / feat_dim;
        tok_counts.push(u32::try_from(nt).context("clip token count overflow")?);
        text_lens.push(u32::try_from(txt.len()).context("clip text len overflow")?);
        total_tokens += nt as u64;
        all_bf16.extend(feats.iter().map(|&v| bf16::from_f32(v).to_bits()));
        all_text.push_str(txt);
    }

    let flags: u32 = if all_text.is_empty() { 0 } else { 1 };
    let mut f = File::create(path).with_context(|| format!("create {}", path.display()))?;
    f.write_all(&BWAF0001_MAGIC.to_le_bytes())?;
    f.write_all(&(clips.len() as u64).to_le_bytes())?;
    f.write_all(&total_tokens.to_le_bytes())?;
    f.write_all(&(feat_dim as u32).to_le_bytes())?;
    f.write_all(&flags.to_le_bytes())?;
    for c in &tok_counts {
        f.write_all(&c.to_le_bytes())?;
    }
    for l in &text_lens {
        f.write_all(&l.to_le_bytes())?;
    }
    for b in &all_bf16 {
        f.write_all(&b.to_le_bytes())?;
    }
    if !all_text.is_empty() {
        f.write_all(all_text.as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_aut_12_5hz_geometry_and_optional_live_trunk() {
        let cfg = BiweaveAudioConfig::for_qwen3_asr_17b();
        assert_eq!(cfg.mel_bins_after_8x_conv(), 16);
        assert_eq!(cfg.conv_out_in_features(), 7680);

        // 8.0s @ 16 kHz = 128,000 samples = 800 mel frames @ 100 Hz -> exact 100 tokens = 12.5 Hz!
        assert_eq!(cfg.tokens_for_pcm_samples(16_000 * 8), 100);
        // 16.0s -> exact 200 tokens = 12.5 Hz
        assert_eq!(cfg.tokens_for_pcm_samples(16_000 * 16), 200);
        // 1.0s -> 100 mel frames -> 50 -> 25 -> 13 tokens
        assert_eq!(BiweaveAudioConfig::output_frames_after_8x_conv(100), 13);

        if let Ok(p) = std::env::var("BIWEAVE_QWEN3_AUDIO_TRUNK_PATH") {
            let meta = inspect_qwen3_audio_trunk(Path::new(&p), &cfg).unwrap();
            assert_eq!(meta.bound_tensors, 393);
            assert_eq!(meta.ignored_native_projs, 4);
            // Must fit comfortably under 620 MiB BF16 (~599.6 MiB)
            assert!(
                meta.trunk_bf16_bytes < 620 * 1024 * 1024,
                "audio trunk unexpectedly large: {} bytes",
                meta.trunk_bf16_bytes
            );
        }
    }

    #[test]
    fn bwaf0001_cache_reader_roundtrip_and_corruption_guards() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let dim = 8usize;
        let c0: Vec<f32> = (0..3 * dim).map(|i| (i as f32) * 0.125 - 1.0).collect();
        let c1: Vec<f32> = (0..2 * dim).map(|i| ((i as f32) * 0.31).sin()).collect();
        write_bwaf_cache(
            tmp.path(),
            dim,
            &[
                (&c0, "HELLO FROM BIWEAVE TRACK TWO"),
                (&c1, "TETRACTYS HEARING AT TWELVE POINT FIVE HERTZ"),
            ],
        )
        .unwrap();

        let reader = BwafCacheReader::open(tmp.path()).unwrap();
        assert_eq!(reader.num_clips(), 2);
        assert_eq!(reader.total_tokens(), 5);
        assert_eq!(reader.feat_dim(), dim);
        assert!(reader.has_transcripts());
        assert_eq!(reader.clip_num_tokens(0).unwrap(), 3);
        assert_eq!(reader.clip_num_tokens(1).unwrap(), 2);
        assert_eq!(reader.clip_transcript(0).unwrap(), "HELLO FROM BIWEAVE TRACK TWO");
        assert_eq!(
            reader.clip_transcript(1).unwrap(),
            "TETRACTYS HEARING AT TWELVE POINT FIVE HERTZ"
        );

        let f0 = reader.clip_features_f32(0).unwrap();
        assert_eq!(f0.len(), c0.len());
        for (a, b) in f0.iter().zip(c0.iter()) {
            assert!((a - b).abs() < 1e-2, "bf16 roundtrip drift {a} vs {b}");
        }
        let f1_64 = reader.clip_features_f64(1).unwrap();
        assert_eq!(f1_64.len(), c1.len());

        // Reject bad magic and truncated payload
        let mut raw = std::fs::read(tmp.path()).unwrap();
        assert!(BwafCacheReader::from_bytes(&raw[..raw.len() - 5]).is_err());
        raw[0] ^= 0xff;
        assert!(BwafCacheReader::from_bytes(&raw).is_err());
    }
}
