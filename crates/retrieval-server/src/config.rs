//! Reads the server settings.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use retrieval_core::config::{PipelineConfig, VectorStoreConfig};
use serde::Deserialize;

/// A lower threshold would let a different model through, so it is refused
/// rather than accepted as a way around a compatibility failure.
const LOWEST_ALLOWED_SIMILARITY: f64 = 0.9;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    pub port: u16,
    /// Holds the users file and the collections.
    pub data: PathBuf,
    /// A collection opens only if every fingerprint sentence, on both paths,
    /// has at least this cosine similarity with the stored one.
    pub fingerprint_min_similarity: f64,
    /// The embedding provider and the TurboVec setting of new collections.
    pub pipeline: PipelineConfig,
}

impl ServerConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("problem in {}", path.display()))
    }

    fn parse(text: &str) -> Result<Self> {
        let config: Self = toml::from_str(text)?;
        // Port 0 would mean "any free port", so nobody would know where to connect.
        ensure!(config.port != 0, "port must not be 0");
        config.pipeline.validate()?;
        ensure!(
            matches!(config.pipeline.vector_store, VectorStoreConfig::Turbovec { .. }),
            "collections use TurboVec: set pipeline.vector_store.kind = \"turbovec\""
        );
        let threshold = config.fingerprint_min_similarity;
        ensure!(
            (LOWEST_ALLOWED_SIMILARITY..=1.0).contains(&threshold),
            "fingerprint_min_similarity must be between {LOWEST_ALLOWED_SIMILARITY} and 1, not {threshold}"
        );
        Ok(config)
    }

    /// TurboVec bits per dimension for new collections.
    pub fn bits(&self) -> usize {
        match self.pipeline.vector_store {
            VectorStoreConfig::Turbovec { bits } => bits,
            // `parse` accepts only TurboVec.
            VectorStoreConfig::Faiss { .. } => unreachable!("checked when the config was read"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real config file, included when the tests are compiled.
    const REAL: &str = include_str!("../../../config/server.toml");

    #[test]
    fn real_config_is_valid() {
        let config = ServerConfig::parse(REAL).unwrap();
        assert_eq!(config.port, 8080);
        assert_eq!(config.bits(), 4);
        assert_eq!(config.fingerprint_min_similarity, 0.99);
    }

    #[test]
    fn misspelled_setting_is_rejected() {
        let text = REAL.replace("port", "prot");
        assert!(ServerConfig::parse(&text).is_err());
    }

    #[test]
    fn pipeline_rules_are_checked() {
        let text = REAL.replace("bits = 4", "bits = 3");
        assert!(ServerConfig::parse(&text).is_err());
    }

    #[test]
    fn only_turbovec_is_accepted() {
        let text = REAL.replace("kind = \"turbovec\"\nbits = 4", "kind = \"faiss\"\nindex = \"flat-ip\"");
        assert_ne!(text, REAL);
        assert!(ServerConfig::parse(&text).is_err());
    }

    #[test]
    fn fingerprint_check_cannot_be_switched_off() {
        for value in ["0.0", "0.5", "1.01", "-1"] {
            let text = REAL.replace("fingerprint_min_similarity = 0.99", &format!("fingerprint_min_similarity = {value}"));
            assert_ne!(text, REAL);
            assert!(ServerConfig::parse(&text).is_err(), "{value}");
        }
    }
}
