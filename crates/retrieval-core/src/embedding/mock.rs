//! A fake provider for tests. It needs no model, network or money.

use std::hash::{DefaultHasher, Hash, Hasher};

use async_trait::async_trait;

use super::{EmbeddingProvider, check_vectors};
use crate::error::Error;

/// Counts words, so texts that share words get similar vectors.
/// It does not understand meaning: never use it to judge retrieval quality.
pub struct MockEmbeddingProvider {
    dimensions: usize,
}

impl MockEmbeddingProvider {
    pub fn new(dimensions: usize) -> Self {
        assert!(dimensions > 0, "dimensions must be at least 1");
        Self { dimensions }
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, Error> {
        let mut vector = vec![0.0_f32; self.dimensions];
        for word in text.split_whitespace() {
            // The hash always sends the same word to the same position.
            let mut hasher = DefaultHasher::new();
            word.to_lowercase().hash(&mut hasher);
            let position = hasher.finish() % self.dimensions as u64;
            vector[position as usize] += 1.0;
        }

        let length = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        if length == 0.0 {
            return Err(Error::Embedding("cannot embed an empty text".into()));
        }
        for value in &mut vector {
            *value /= length;
        }
        Ok(vector)
    }
}

#[async_trait]
impl EmbeddingProvider for MockEmbeddingProvider {
    fn model(&self) -> &str {
        "mock"
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
        let mut vectors = Vec::with_capacity(texts.len());
        for text in texts {
            vectors.push(self.embed(text)?);
        }
        check_vectors(&vectors, texts.len(), self.dimensions)?;
        Ok(vectors)
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, Error> {
        self.embed(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn similarity(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[tokio::test]
    async fn same_text_gives_the_same_vector() {
        let provider = MockEmbeddingProvider::new(64);
        let documents = provider.embed_documents(&["disk full"]).await.unwrap();
        let query = provider.embed_query("disk full").await.unwrap();
        assert_eq!(documents, [query]);
    }

    #[tokio::test]
    async fn shared_words_give_a_higher_similarity() {
        // Used through the trait, as the pipeline will use it.
        let provider: Box<dyn EmbeddingProvider> = Box::new(MockEmbeddingProvider::new(4096));
        let documents = provider
            .embed_documents(&["the disk is almost full", "red cotton shirt"])
            .await
            .unwrap();
        let query = provider.embed_query("disk is full").await.unwrap();
        assert!(similarity(&query, &documents[0]) > similarity(&query, &documents[1]));
    }

    #[tokio::test]
    async fn empty_text_is_rejected() {
        let provider = MockEmbeddingProvider::new(64);
        assert!(provider.embed_query("  ").await.is_err());
    }
}
