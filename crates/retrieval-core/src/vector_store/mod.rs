//! Storing vectors and finding the closest ones.

pub mod turbovec;

use std::path::Path;

use crate::config::VectorStoreConfig;
use crate::error::Error;

/// Creates an empty store of the kind chosen in the configuration.
pub fn create(
    config: &VectorStoreConfig,
    dimensions: usize,
) -> Result<Box<dyn VectorStore>, Error> {
    match config {
        VectorStoreConfig::Turbovec { bits } => {
            Ok(Box::new(turbovec::TurbovecStore::new(dimensions, *bits)?))
        }
        VectorStoreConfig::Faiss { .. } => Err(faiss_missing()),
    }
}

/// Opens a saved store of the kind chosen in the configuration.
pub fn load(config: &VectorStoreConfig, folder: &Path) -> Result<Box<dyn VectorStore>, Error> {
    match config {
        VectorStoreConfig::Turbovec { .. } => {
            Ok(Box::new(turbovec::TurbovecStore::load(folder)?))
        }
        VectorStoreConfig::Faiss { .. } => Err(faiss_missing()),
    }
}

fn faiss_missing() -> Error {
    Error::InvalidConfig("faiss is not implemented yet (Phase 4)".into())
}

/// One search result.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub chunk_id: String,
    /// Only comparable with other scores from the same store and model.
    pub score: f32,
}

/// An index of vectors, each linked to a chunk ID.
///
/// Loading is not part of the trait, because no store exists yet at that point.
/// Each implementation has its own `load` function instead.
pub trait VectorStore: Send + Sync {
    fn dimensions(&self) -> usize;

    /// Number of stored vectors.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Adds vectors. `chunk_ids[i]` belongs to `vectors[i]`.
    fn add(&mut self, chunk_ids: &[String], vectors: &[Vec<f32>]) -> Result<(), Error>;

    /// Returns at most `top_k` results, best first.
    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<SearchHit>, Error>;

    /// Writes the index and its chunk IDs into `folder`.
    fn save(&self, folder: &Path) -> Result<(), Error>;
}
