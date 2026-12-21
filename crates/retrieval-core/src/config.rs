//! Settings for one retrieval pipeline: an embedding provider plus a vector store.
//!
//! These types do not depend on a file format, so each application chooses its own.

use serde::Deserialize;

use crate::error::Error;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineConfig {
    pub embedding: EmbeddingConfig,
    pub vector_store: VectorStoreConfig,
}

/// The `provider` setting selects the variant.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "provider", deny_unknown_fields)]
pub enum EmbeddingConfig {
    #[serde(rename = "llama-server")]
    LlamaServer(LlamaServerConfig),
    /// The endpoint and key come from environment variables, never from this file.
    #[serde(rename = "azure-openai")]
    AzureOpenAi {
        deployment: String,
        dimensions: usize,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlamaServerConfig {
    pub url: String,
    pub dimensions: usize,
    /// Text the model expects before every document.
    pub document_prefix: String,
    /// Text the model expects before every query.
    pub query_prefix: String,
}

/// The `kind` setting selects the variant.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum VectorStoreConfig {
    Turbovec {
        /// Bits stored per dimension: 2 or 4.
        bits: usize,
    },
    Faiss {
        index: FaissIndex,
    },
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FaissIndex {
    FlatIp,
    FlatL2,
}

impl EmbeddingConfig {
    pub fn dimensions(&self) -> usize {
        match self {
            EmbeddingConfig::LlamaServer(config) => config.dimensions,
            EmbeddingConfig::AzureOpenAi { dimensions, .. } => *dimensions,
        }
    }
}

impl VectorStoreConfig {
    /// Folder name for this index, so indexes with different settings can coexist.
    pub fn name(&self) -> String {
        match self {
            VectorStoreConfig::Turbovec { bits } => format!("turbovec-{bits}bit"),
            VectorStoreConfig::Faiss { index } => match index {
                FaissIndex::FlatIp => "faiss-flat-ip".into(),
                FaissIndex::FlatL2 => "faiss-flat-l2".into(),
            },
        }
    }
}

impl PipelineConfig {
    /// Checks the rules that the types cannot express.
    pub fn validate(&self) -> Result<(), Error> {
        if self.embedding.dimensions() == 0 {
            return Err(Error::InvalidConfig("dimensions must be at least 1".into()));
        }
        if let VectorStoreConfig::Turbovec { bits } = self.vector_store
            && bits != 2
            && bits != 4
        {
            return Err(Error::InvalidConfig(format!(
                "turbovec bits must be 2 or 4, not {bits}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pipeline(dimensions: usize, bits: usize) -> PipelineConfig {
        PipelineConfig {
            embedding: EmbeddingConfig::AzureOpenAi {
                deployment: "test".into(),
                dimensions,
            },
            vector_store: VectorStoreConfig::Turbovec { bits },
        }
    }

    #[test]
    fn accepts_two_and_four_bits() {
        assert!(pipeline(768, 2).validate().is_ok());
        assert!(pipeline(768, 4).validate().is_ok());
    }

    #[test]
    fn rejects_other_bit_widths() {
        let error = pipeline(768, 3).validate().unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid configuration: turbovec bits must be 2 or 4, not 3"
        );
    }

    #[test]
    fn rejects_zero_dimensions() {
        assert!(pipeline(0, 4).validate().is_err());
    }
}
