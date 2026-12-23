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
    /// Pipelines that reuse another pipeline's saved embeddings, for example
    /// the same model with a 2-bit index: pipeline name = source pipeline name.
    /// Building an index still checks that the embeddings match the model.
    #[serde(default)]
    pub embeddings_from: BTreeMap<String, String>,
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
        for (name, source) in &config.embeddings_from {
            ensure!(
                config.pipelines.contains_key(name),
                "embeddings_from names pipeline {name}, which does not exist"
            );
            ensure!(
                config.pipelines.contains_key(source),
                "embeddings_from names pipeline {source}, which does not exist"
            );
            ensure!(
                !config.embeddings_from.contains_key(source),
                "{source} takes its embeddings from another pipeline, so {name} cannot use it"
            );
        }
        Ok(config)
    }

    /// The pipeline whose saved embeddings this pipeline uses: usually itself.
    pub fn embeddings_source<'a>(&'a self, pipeline: &'a str) -> &'a str {
        self.embeddings_from
            .get(pipeline)
            .map_or(pipeline, String::as_str)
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
    fn real_v2_config_is_valid() {
        let text = include_str!("../../../config/benchmark-v2.toml");
        let config = BenchmarkConfig::parse(text).unwrap();
        assert_eq!(config.dataset.expected_chunks, 10000);
        assert!(config.pipelines.contains_key("gemma-v2"));
        assert_eq!(config.embeddings_source("gemma-v2-2bit"), "gemma-v2");
        assert_eq!(config.embeddings_source("gemma-v2"), "gemma-v2");
    }

    #[test]
    fn embeddings_from_an_unknown_pipeline_is_rejected() {
        let text = format!("{REAL}\n[embeddings_from]\ngemma-turbovec = \"missing\"\n");
        let error = BenchmarkConfig::parse(&text).unwrap_err();
        assert_eq!(
            error.to_string(),
            "embeddings_from names pipeline missing, which does not exist"
        );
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
