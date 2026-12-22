//! Storing vectors and finding the closest ones.

#[cfg(feature = "faiss")]
pub mod faiss;
pub mod turbovec;
pub mod turbovec_ids;

use std::fmt::Display;
use std::fs;
use std::path::Path;

use crate::config::VectorStoreConfig;
use crate::error::Error;

const CHUNK_IDS_FILE: &str = "chunk_ids.json";

/// Creates an empty store of the kind chosen in the configuration.
pub fn create(
    config: &VectorStoreConfig,
    dimensions: usize,
) -> Result<Box<dyn VectorStore>, Error> {
    match config {
        VectorStoreConfig::Turbovec { bits } => {
            Ok(Box::new(turbovec::TurbovecStore::new(dimensions, *bits)?))
        }
        #[cfg(feature = "faiss")]
        VectorStoreConfig::Faiss { index } => {
            Ok(Box::new(faiss::FaissStore::new(dimensions, *index)?))
        }
        #[cfg(not(feature = "faiss"))]
        VectorStoreConfig::Faiss { .. } => Err(faiss_missing()),
    }
}

/// Opens a saved store of the kind chosen in the configuration.
pub fn load(config: &VectorStoreConfig, folder: &Path) -> Result<Box<dyn VectorStore>, Error> {
    match config {
        VectorStoreConfig::Turbovec { .. } => {
            Ok(Box::new(turbovec::TurbovecStore::load(folder)?))
        }
        #[cfg(feature = "faiss")]
        VectorStoreConfig::Faiss { index } => {
            Ok(Box::new(faiss::FaissStore::load(folder, *index)?))
        }
        #[cfg(not(feature = "faiss"))]
        VectorStoreConfig::Faiss { .. } => Err(faiss_missing()),
    }
}

#[cfg(not(feature = "faiss"))]
fn faiss_missing() -> Error {
    Error::InvalidConfig("this build has no FAISS support, add --features faiss".into())
}

/// One search result.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub chunk_id: String,
    /// Higher is better. Only comparable with other scores from the same store and model.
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

/// One search result from an [`IdVectorStore`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdSearchHit {
    pub id: u64,
    /// Higher is better. Only comparable with other scores from the same store and model.
    pub score: f32,
}

/// An index of vectors that each keep a stable number ID.
///
/// Unlike [`VectorStore`], vectors can be removed, and `save` writes only the
/// changes since the last save, to the store's own file.
///
/// Searching needs `&self` and changing needs `&mut self`. Code that shares one
/// store between threads therefore puts it behind a read/write lock: many
/// searches at once, or one change.
pub trait IdVectorStore: Send + Sync {
    fn dimensions(&self) -> usize;

    /// Number of stored vectors.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn contains(&self, id: u64) -> bool;

    /// Every stored ID, in no particular order.
    fn ids(&self) -> Vec<u64>;

    /// Adds vectors. `ids[i]` belongs to `vectors[i]`.
    ///
    /// All or nothing: an ID that is already stored, an ID repeated in the
    /// batch or a bad vector rejects the whole batch and changes nothing.
    fn add(&mut self, ids: &[u64], vectors: &[Vec<f32>]) -> Result<(), Error>;

    /// Removes one vector. Returns `false` if the ID was not stored.
    fn remove(&mut self, id: u64) -> bool;

    /// Returns at most `top_k` results, best first.
    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<IdSearchHit>, Error>;

    /// Makes every change since the last save durable.
    /// Changes that were never saved are lost if the program stops.
    fn save(&mut self) -> Result<(), Error>;
}

fn save_chunk_ids(folder: &Path, chunk_ids: &[String]) -> Result<(), Error> {
    let json = serde_json::to_vec(chunk_ids).map_err(|e| failed("save the chunk IDs", e))?;
    fs::write(folder.join(CHUNK_IDS_FILE), json).map_err(|e| failed("save the chunk IDs", e))
}

/// Reads the chunk IDs and checks that there is one for each of the `vectors`.
fn load_chunk_ids(folder: &Path, vectors: usize) -> Result<Vec<String>, Error> {
    let json =
        fs::read(folder.join(CHUNK_IDS_FILE)).map_err(|e| failed("read the chunk IDs", e))?;
    let chunk_ids: Vec<String> =
        serde_json::from_slice(&json).map_err(|e| failed("read the chunk IDs", e))?;
    if chunk_ids.len() != vectors {
        return Err(Error::VectorStore(format!(
            "the index has {vectors} vectors but {} chunk IDs",
            chunk_ids.len()
        )));
    }
    Ok(chunk_ids)
}

fn check_query(query: &[f32], dimensions: usize) -> Result<(), Error> {
    if query.len() != dimensions {
        return Err(Error::VectorStore(format!(
            "the query has {} dimensions, but the index has {dimensions}",
            query.len()
        )));
    }
    Ok(())
}

fn failed(action: &str, cause: impl Display) -> Error {
    Error::VectorStore(format!("cannot {action}: {cause}"))
}
