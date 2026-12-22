//! Reads the server settings and the API key.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use retrieval_core::config::PipelineConfig;
use serde::Deserialize;

/// The environment variable that holds the key callers must send.
pub const API_KEY_VARIABLE: &str = "RETRIEVAL_API_KEY";

/// Short keys are easy to guess.
const MIN_KEY_LENGTH: usize = 20;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    pub port: u16,
    /// Folder made by `retrieval-bench index`.
    pub index: PathBuf,
    /// The chunk file the index was built from.
    pub chunks: PathBuf,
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
        Ok(config)
    }
}

/// Reads the key from the environment. Fails if it is missing or too short.
pub fn api_key() -> Result<String> {
    let key = std::env::var(API_KEY_VARIABLE)
        .with_context(|| format!("set {API_KEY_VARIABLE} to the key callers must send"))?;
    check_key(key)
}

fn check_key(key: String) -> Result<String> {
    ensure!(
        key.chars().count() >= MIN_KEY_LENGTH,
        "{API_KEY_VARIABLE} must have at least {MIN_KEY_LENGTH} characters"
    );
    Ok(key)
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
    fn short_key_is_rejected() {
        assert!(check_key("too-short".into()).is_err());
        assert!(check_key("a".repeat(MIN_KEY_LENGTH)).is_ok());
    }
}
