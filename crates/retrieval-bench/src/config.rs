//! Reads the benchmark settings. Every pipeline shares the same dataset and top_k.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use retrieval_core::config::PipelineConfig;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkConfig {
    /// How many chunks each search returns.
    pub top_k: usize,
    pub dataset: DatasetConfig,
    pub pipelines: BTreeMap<String, PipelineConfig>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetConfig {
    pub chunks: PathBuf,
    pub expected_chunks: usize,
    /// The question file that includes the expected chunk IDs.
    pub questions: PathBuf,
    pub expected_questions: usize,
}

impl BenchmarkConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("problem in {}", path.display()))
    }

    fn parse(text: &str) -> Result<Self> {
        let config: Self = toml::from_str(text)?;
        ensure!(config.top_k > 0, "top_k must be at least 1");
        ensure!(!config.pipelines.is_empty(), "no pipelines are configured");
        for (name, pipeline) in &config.pipelines {
            pipeline
                .validate()
                .with_context(|| format!("pipeline {name}"))?;
        }
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real config file, included when the tests are compiled.
    const REAL: &str = include_str!("../../../config/benchmark.toml");

    #[test]
    fn real_config_is_valid() {
        let config = BenchmarkConfig::parse(REAL).unwrap();
        assert_eq!(config.pipelines.len(), 2);
    }

    #[test]
    fn error_names_the_broken_pipeline() {
        let text = REAL.replace("bits = 4", "bits = 3");
        let error = BenchmarkConfig::parse(&text).unwrap_err();
        assert!(format!("{error:#}").contains("pipeline gemma-turbovec"));
    }

    #[test]
    fn misspelled_setting_is_rejected() {
        let text = REAL.replace("top_k", "topk");
        assert!(BenchmarkConfig::parse(&text).is_err());
    }
}
