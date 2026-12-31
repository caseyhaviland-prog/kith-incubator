// SPDX-License-Identifier: Apache-2.0
//! Fail-Closed Multimodal Provenance Locking for Biweave v0.2.0 & Tetractys v4.
//!
//! Binds `(target, modality, media_sha256, trunk_sha256, projector_sha256, norm_mode, gamma_rms)`
//! under a canonical SHA-256 seal (`lock_sha256`) and enforces:
//! - Non-empty, non-zero-byte SHA-256 digests for media, frozen trunk, and projector weights.
//! - Carbon Trap #4 fail-closed radial invariant on `TargetLlm::Dory2` (refuses Weightless
//!   `RMS=1.0` projectors and enforces `gamma_rms in [0.005, 0.150]`).
//! - Exercise-vs-restraint multimodal capability-mass balance (`CapabilityMassReport`).

use serde::{Deserialize, Serialize};

use crate::contract::gates::{CapabilityMassReport, SEVERE_MASS_SKEW_RATIO};
use crate::contract::types::sha256_hex_bytes;

use super::config::{AdapterNormMode, BiweaveModality, TargetLlm};
use super::dory2_e2e::{DORY2_GAMMA_RMS_MAX, DORY2_GAMMA_RMS_MIN};
use super::projector::BiweaveProjector;

pub const SCHEMA_MM_PROVENANCE_V1: &str = "biweave.multimodal_provenance.v1";
const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

fn is_valid_nonempty_sha256(hex: &str) -> bool {
    let s = hex.trim();
    s.len() == 64
        && s.bytes().all(|b| b.is_ascii_hexdigit())
        && !s.eq_ignore_ascii_case(EMPTY_SHA256)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultimodalProvenanceLock {
    pub schema: String,
    pub target: TargetLlm,
    pub modality: BiweaveModality,
    pub media_sha256: String,
    pub trunk_sha256: String,
    pub projector_sha256: String,
    pub norm_mode: AdapterNormMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma_rms: Option<f64>,
    pub lock_sha256: String,
}

impl MultimodalProvenanceLock {
    pub fn new(
        target: TargetLlm,
        modality: BiweaveModality,
        media_sha256: impl Into<String>,
        trunk_sha256: impl Into<String>,
        projector_sha256: impl Into<String>,
        norm_mode: AdapterNormMode,
        gamma_rms: Option<f64>,
    ) -> Self {
        let mut lock = Self {
            schema: SCHEMA_MM_PROVENANCE_V1.to_string(),
            target,
            modality,
            media_sha256: media_sha256.into().trim().to_ascii_lowercase(),
            trunk_sha256: trunk_sha256.into().trim().to_ascii_lowercase(),
            projector_sha256: projector_sha256.into().trim().to_ascii_lowercase(),
            norm_mode,
            gamma_rms,
            lock_sha256: String::new(),
        };
        lock.lock_sha256 = lock.compute_lock_sha256();
        lock
    }

    pub fn compute_lock_sha256(&self) -> String {
        let gamma_bits = self
            .gamma_rms
            .map(|g| format!("{:016x}", g.to_bits()))
            .unwrap_or_else(|| "none".to_string());
        let canonical = format!(
            "{}|{}|{}|{}|{}|{}|{:?}|{}",
            self.schema,
            self.target.as_str(),
            self.modality.as_str(),
            self.media_sha256.trim().to_ascii_lowercase(),
            self.trunk_sha256.trim().to_ascii_lowercase(),
            self.projector_sha256.trim().to_ascii_lowercase(),
            self.norm_mode,
            gamma_bits
        );
        sha256_hex_bytes(canonical.as_bytes())
    }

    /// Fail-closed validation of schema, SHA-256 digests, seal integrity, and target radial norm guard.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut violations = Vec::new();
        if self.schema != SCHEMA_MM_PROVENANCE_V1 {
            violations.push(format!(
                "invalid provenance schema '{}' (expected '{}')",
                self.schema, SCHEMA_MM_PROVENANCE_V1
            ));
        }
        for (label, digest) in [
            ("media_sha256", self.media_sha256.as_str()),
            ("trunk_sha256", self.trunk_sha256.as_str()),
            ("projector_sha256", self.projector_sha256.as_str()),
        ] {
            if !is_valid_nonempty_sha256(digest) {
                violations.push(format!(
                    "{label} must be a non-empty 64-hex SHA-256 digest (not empty-payload hash)"
                ));
            }
        }
        let expected_seal = self.compute_lock_sha256();
        if self.lock_sha256 != expected_seal {
            violations.push(format!(
                "multimodal provenance lock_sha256 mismatch: recorded '{}', computed '{}'",
                self.lock_sha256, expected_seal
            ));
        }

        // Target-specific norm & radial invariant (Carbon Trap #4)
        match self.target {
            TargetLlm::Dory2 => {
                if self.norm_mode != AdapterNormMode::LearnedGammaRmsNorm {
                    violations.push(
                        "Dory2 refuses WeightlessRmsNorm (RMS=1.0) projector; LearnedGammaRmsNorm required"
                            .to_string(),
                    );
                }
                match self.gamma_rms {
                    Some(g) if g.is_finite() && (DORY2_GAMMA_RMS_MIN..=DORY2_GAMMA_RMS_MAX).contains(&g) => {}
                    Some(g) => violations.push(format!(
                        "Dory2 gamma_rms={g:.6} outside fail-closed radial band [{DORY2_GAMMA_RMS_MIN:.3}, {DORY2_GAMMA_RMS_MAX:.3}]"
                    )),
                    None => violations.push("Dory2 provenance lock missing required gamma_rms".to_string()),
                }
            }
            TargetLlm::Oss120b => {
                if self.norm_mode != AdapterNormMode::LearnedGammaRmsNorm {
                    violations.push(
                        "oss120b refuses WeightlessRmsNorm projector; LearnedGammaRmsNorm required"
                            .to_string(),
                    );
                }
                match self.gamma_rms {
                    Some(g) if g.is_finite() && (0.01..=0.50).contains(&g) => {}
                    Some(g) => violations.push(format!(
                        "oss120b gamma_rms={g:.6} outside safe band [0.010, 0.500]"
                    )),
                    None => violations.push("oss120b provenance lock missing required gamma_rms".to_string()),
                }
            }
            TargetLlm::Muse => {
                if self.norm_mode != AdapterNormMode::WeightlessRmsNorm {
                    violations.push(
                        "Muse Glimmer 1.5 requires WeightlessRmsNorm (RMS=1.0)".to_string(),
                    );
                }
            }
        }

        if violations.is_empty() {
            Ok(())
        } else {
            Err(violations)
        }
    }

    /// Cross-check a live `BiweaveProjector` against this provenance lock.
    pub fn verify_against_projector(&self, proj: &BiweaveProjector) -> Result<(), Vec<String>> {
        let mut violations = match self.validate() {
            Ok(()) => Vec::new(),
            Err(v) => v,
        };
        if proj.modality != self.modality {
            violations.push(format!(
                "projector modality {:?} != lock modality {:?}",
                proj.modality, self.modality
            ));
        }
        if proj.norm_mode != self.norm_mode {
            violations.push(format!(
                "projector norm_mode {:?} != lock norm_mode {:?}",
                proj.norm_mode, self.norm_mode
            ));
        }
        if self.norm_mode == AdapterNormMode::LearnedGammaRmsNorm {
            if proj.norm_gamma.is_empty() {
                violations.push("projector missing norm_gamma for LearnedGammaRmsNorm".to_string());
            } else {
                let sq: f64 = proj.norm_gamma.iter().map(|v| v * v).sum();
                let live_rms = (sq / (proj.norm_gamma.len() as f64)).sqrt();
                if let Some(expected_rms) = self.gamma_rms {
                    if !live_rms.is_finite() || (live_rms - expected_rms).abs() > 1e-3 {
                        violations.push(format!(
                            "projector live gamma_rms={live_rms:.6} drifted from locked {expected_rms:.6}"
                        ));
                    }
                }
            }
        }
        if violations.is_empty() {
            Ok(())
        } else {
            Err(violations)
        }
    }
}

/// Fail-closed multimodal exercise-vs-restraint balance gate (`skew <= 5.0`, both sides present).
pub fn gate_multimodal_capability_mass(report: &CapabilityMassReport) -> Result<(), Vec<String>> {
    let mut violations = Vec::new();
    if report.missing_side {
        violations.push(format!(
            "multimodal capability mass missing a side (exercise_turns={}, restraint_turns={})",
            report.exercise.turns, report.restraint.turns
        ));
    }
    if report.severe_skew {
        violations.push(format!(
            "multimodal capability mass skew {:.2} exceeds SEVERE_MASS_SKEW_RATIO ({:.1})",
            report.token_skew_ratio.unwrap_or(f64::INFINITY),
            SEVERE_MASS_SKEW_RATIO
        ));
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multimodal_provenance_lock_enforces_dory2_trap4_and_seal() {
        let m_sha = sha256_hex_bytes(b"clip:librispeech:dev-clean-001");
        let t_sha = sha256_hex_bytes(b"trunk:qwen3-asr-1.7b-393");
        let p_sha = sha256_hex_bytes(b"proj:dory2-audio-3072");

        // 1. Valid Dory2 audio lock passes and matches live projector
        let lock = MultimodalProvenanceLock::new(
            TargetLlm::Dory2,
            BiweaveModality::Audio,
            &m_sha,
            &t_sha,
            &p_sha,
            AdapterNormMode::LearnedGammaRmsNorm,
            Some(0.020),
        );
        assert!(lock.validate().is_ok());

        let proj = BiweaveProjector::new_for_modality(
            BiweaveModality::Audio,
            16,
            12,
            AdapterNormMode::LearnedGammaRmsNorm,
            1e-5,
            0.020,
            7,
        );
        assert!(lock.verify_against_projector(&proj).is_ok());

        // 2. Tampering media_sha256 breaks the seal immediately
        let mut tampered = lock.clone();
        tampered.media_sha256 = sha256_hex_bytes(b"clip:swapped-media");
        assert!(tampered.validate().is_err());

        // 3. Weightless RMS=1.0 Muse projector is mechanically refused on Dory2
        let bad_weightless = MultimodalProvenanceLock::new(
            TargetLlm::Dory2,
            BiweaveModality::Vision,
            &m_sha,
            &t_sha,
            &p_sha,
            AdapterNormMode::WeightlessRmsNorm,
            None,
        );
        let errs = bad_weightless.validate().unwrap_err();
        assert!(errs.iter().any(|e| e.contains("WeightlessRmsNorm")));

        // 4. Out-of-bounds gamma_rms=1.0 is refused on Dory2
        let bad_gamma = MultimodalProvenanceLock::new(
            TargetLlm::Dory2,
            BiweaveModality::Vision,
            &m_sha,
            &t_sha,
            &p_sha,
            AdapterNormMode::LearnedGammaRmsNorm,
            Some(1.0),
        );
        assert!(bad_gamma.validate().is_err());

        // 5. Empty media hash is refused
        let bad_empty = MultimodalProvenanceLock::new(
            TargetLlm::Dory2,
            BiweaveModality::Audio,
            EMPTY_SHA256,
            &t_sha,
            &p_sha,
            AdapterNormMode::LearnedGammaRmsNorm,
            Some(0.020),
        );
        assert!(bad_empty.validate().is_err());
    }
}
