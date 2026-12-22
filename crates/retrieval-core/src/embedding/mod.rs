//! Turning text into vectors.

pub mod llama_server;
pub mod mock;

use async_trait::async_trait;

use crate::config::EmbeddingConfig;
use crate::error::Error;

/// How far a vector's length may be from 1 because of rounding.
const LENGTH_TOLERANCE: f32 = 0.01;

/// A service or model that creates embeddings.
///
/// Every returned vector has `dimensions()` numbers and a length of 1.
/// Implementations check this with [`check_vectors`].
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Name of the model, recorded with every index and result.
    fn model(&self) -> &str;

    fn dimensions(&self) -> usize;

    /// Text added before every document. It changes the vectors, so it is recorded with them.
    fn document_prefix(&self) -> &str {
        ""
    }

    /// Text added before every query. Recorded with collections, like the document prefix.
    fn query_prefix(&self) -> &str {
        ""
    }

    /// Embeds a batch of documents. Returns one vector per text, in the same order.
    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, Error>;

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, Error>;
}

/// Creates the provider chosen in the configuration.
pub async fn connect(config: &EmbeddingConfig) -> Result<Box<dyn EmbeddingProvider>, Error> {
    match config {
        EmbeddingConfig::LlamaServer(config) => {
            let provider = llama_server::LlamaServerProvider::connect(config.clone()).await?;
            Ok(Box::new(provider))
        }
        EmbeddingConfig::AzureOpenAi { .. } => Err(Error::InvalidConfig(
            "azure-openai is not implemented yet (Phase 4)".into(),
        )),
    }
}

/// Checks vectors received from a model. It reports problems and never repairs them.
pub fn check_vectors(
    vectors: &[Vec<f32>],
    expected_count: usize,
    dimensions: usize,
) -> Result<(), Error> {
    if vectors.len() != expected_count {
        return Err(Error::Embedding(format!(
            "expected {expected_count} vectors, received {}",
            vectors.len()
        )));
    }
    for (position, vector) in vectors.iter().enumerate() {
        if vector.len() != dimensions {
            return Err(Error::Embedding(format!(
                "vector {position} has {} dimensions, expected {dimensions}",
                vector.len()
            )));
        }
        let length = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        // Broken numbers (NaN) are never within a range, so this rejects them too.
        if !(1.0 - LENGTH_TOLERANCE..=1.0 + LENGTH_TOLERANCE).contains(&length) {
            return Err(Error::Embedding(format!(
                "vector {position} has length {length}, expected 1"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_vectors_of_length_one() {
        assert!(check_vectors(&[vec![1.0, 0.0], vec![0.6, 0.8]], 2, 2).is_ok());
    }

    #[test]
    fn rejects_a_missing_vector() {
        assert!(check_vectors(&[vec![1.0, 0.0]], 2, 2).is_err());
    }

    #[test]
    fn rejects_wrong_dimensions() {
        assert!(check_vectors(&[vec![1.0, 0.0]], 1, 3).is_err());
    }

    #[test]
    fn rejects_wrong_length_and_broken_numbers() {
        assert!(check_vectors(&[vec![3.0, 4.0]], 1, 2).is_err());
        assert!(check_vectors(&[vec![0.0, 0.0]], 1, 2).is_err());
        assert!(check_vectors(&[vec![f32::NAN, 1.0]], 1, 2).is_err());
    }
}
