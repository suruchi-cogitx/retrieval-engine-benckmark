//! Answers queries by combining one embedding provider with one vector store.

use std::path::Path;
use std::time::{Duration, Instant};

use crate::config::{PipelineConfig, VectorStoreConfig};
use crate::embedding::{self, EmbeddingProvider};
use crate::error::Error;
use crate::ingestion;
use crate::vector_store::{self, SearchHit, VectorStore};

/// Works with any provider and any store. The store must already contain vectors
/// made by the same model as the provider.
pub struct RetrievalPipeline {
    embedding: Box<dyn EmbeddingProvider>,
    store: Box<dyn VectorStore>,
}

/// The results of one query, and how long each stage took.
#[derive(Debug)]
pub struct SearchResponse {
    /// Best first.
    pub hits: Vec<SearchHit>,
    pub embedding_time: Duration,
    pub search_time: Duration,
}

impl RetrievalPipeline {
    pub fn new(
        embedding: Box<dyn EmbeddingProvider>,
        store: Box<dyn VectorStore>,
    ) -> Result<Self, Error> {
        if embedding.dimensions() != store.dimensions() {
            return Err(Error::InvalidConfig(format!(
                "{} creates vectors with {} dimensions, but the store holds {}",
                embedding.model(),
                embedding.dimensions(),
                store.dimensions()
            )));
        }
        Ok(Self { embedding, store })
    }

    /// Connects to the configured provider and opens a saved index.
    pub async fn open(config: &PipelineConfig, index_folder: &Path) -> Result<Self, Error> {
        let embedding = embedding::connect(&config.embedding).await?;
        Self::from_index(embedding, &config.vector_store, index_folder)
    }

    /// Opens a saved index, but only if `embedding` is the model that made it.
    pub fn from_index(
        embedding: Box<dyn EmbeddingProvider>,
        config: &VectorStoreConfig,
        index_folder: &Path,
    ) -> Result<Self, Error> {
        let manifest = ingestion::read_manifest(index_folder)?;
        if manifest.model != embedding.model()
            || manifest.dimensions != embedding.dimensions()
            || manifest.document_prefix != embedding.document_prefix()
        {
            return Err(Error::InvalidConfig(format!(
                "the index was made with different embedding settings: {manifest:?}"
            )));
        }
        Self::new(embedding, vector_store::load(config, index_folder)?)
    }

    /// Number of chunks that can be found.
    pub fn indexed_chunks(&self) -> usize {
        self.store.len()
    }

    pub async fn search(&self, query: &str, top_k: usize) -> Result<SearchResponse, Error> {
        let start = Instant::now();
        let vector = self.embedding.embed_query(query).await?;
        let embedding_time = start.elapsed();

        let start = Instant::now();
        let hits = self.store.search(&vector, top_k)?;
        let search_time = start.elapsed();

        Ok(SearchResponse {
            hits,
            embedding_time,
            search_time,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::mock::MockEmbeddingProvider;

    /// The simplest possible store: compares the query with every vector.
    struct TestStore {
        dimensions: usize,
        entries: Vec<(String, Vec<f32>)>,
    }

    impl VectorStore for TestStore {
        fn dimensions(&self) -> usize {
            self.dimensions
        }

        fn len(&self) -> usize {
            self.entries.len()
        }

        fn add(&mut self, chunk_ids: &[String], vectors: &[Vec<f32>]) -> Result<(), Error> {
            let pairs = chunk_ids.iter().cloned().zip(vectors.iter().cloned());
            self.entries.extend(pairs);
            Ok(())
        }

        fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<SearchHit>, Error> {
            let mut hits: Vec<SearchHit> = self
                .entries
                .iter()
                .map(|(chunk_id, vector)| SearchHit {
                    chunk_id: chunk_id.clone(),
                    score: query.iter().zip(vector).map(|(x, y)| x * y).sum(),
                })
                .collect();
            hits.sort_by(|a, b| b.score.total_cmp(&a.score));
            hits.truncate(top_k);
            Ok(hits)
        }

        fn save(&self, _folder: &Path) -> Result<(), Error> {
            Ok(())
        }
    }

    /// A pipeline over three short documents.
    async fn pipeline() -> RetrievalPipeline {
        let provider = MockEmbeddingProvider::new(4096);
        let ids = ["SHIRT", "DISK", "SWAP"].map(String::from);
        let texts = [
            "red cotton shirt",
            "the disk is almost full",
            "swap is memory on a disk",
        ];
        let vectors = provider.embed_documents(&texts).await.unwrap();

        let mut store = TestStore {
            dimensions: 4096,
            entries: Vec::new(),
        };
        store.add(&ids, &vectors).unwrap();
        RetrievalPipeline::new(Box::new(provider), Box::new(store)).unwrap()
    }

    #[tokio::test]
    async fn returns_the_best_chunks_in_order() {
        let response = pipeline().await.search("disk almost full", 2).await.unwrap();
        let ids: Vec<&str> = response.hits.iter().map(|h| h.chunk_id.as_str()).collect();
        assert_eq!(ids, ["DISK", "SWAP"]);
    }

    #[tokio::test]
    async fn embedding_errors_reach_the_caller() {
        let error = pipeline().await.search("", 2).await.unwrap_err();
        assert!(matches!(error, Error::Embedding(_)));
    }

    #[test]
    fn different_dimensions_are_rejected() {
        let store = TestStore {
            dimensions: 1536,
            entries: Vec::new(),
        };
        let provider = MockEmbeddingProvider::new(768);
        assert!(RetrievalPipeline::new(Box::new(provider), Box::new(store)).is_err());
    }
}
