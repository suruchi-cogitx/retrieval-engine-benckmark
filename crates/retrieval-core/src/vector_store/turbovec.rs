//! A compressed index using TurboVec, which stores 2 or 4 bits per dimension.
//!
//! Compression makes the scores approximate. TurboVec's optional calibration is not used.

use std::fmt::Display;
use std::fs;
use std::path::Path;

use turbovec::TurboQuantIndex;

use super::{SearchHit, VectorStore};
use crate::embedding::check_vectors;
use crate::error::Error;

const INDEX_FILE: &str = "index.tv";
const CHUNK_IDS_FILE: &str = "chunk_ids.json";

pub struct TurbovecStore {
    index: TurboQuantIndex,
    dimensions: usize,
    /// TurboVec only knows positions. `chunk_ids[i]` belongs to the vector at position `i`.
    chunk_ids: Vec<String>,
}

impl TurbovecStore {
    /// Creates an empty index. TurboVec needs `dimensions` to be a multiple of 8.
    pub fn new(dimensions: usize, bits: usize) -> Result<Self, Error> {
        let index = TurboQuantIndex::new(dimensions, bits)
            .map_err(|e| failed("create the TurboVec index", e))?;
        Ok(Self {
            index,
            dimensions,
            chunk_ids: Vec::new(),
        })
    }

    /// Opens an index written by `save`.
    pub fn load(folder: &Path) -> Result<Self, Error> {
        let index = TurboQuantIndex::load(folder.join(INDEX_FILE))
            .map_err(|e| failed("load the TurboVec index", e))?;
        let json =
            fs::read(folder.join(CHUNK_IDS_FILE)).map_err(|e| failed("read the chunk IDs", e))?;
        let chunk_ids: Vec<String> =
            serde_json::from_slice(&json).map_err(|e| failed("read the chunk IDs", e))?;

        if index.len() != chunk_ids.len() {
            return Err(Error::VectorStore(format!(
                "the index has {} vectors but {} chunk IDs",
                index.len(),
                chunk_ids.len()
            )));
        }
        let dimensions = index
            .dim_opt()
            .ok_or_else(|| Error::VectorStore("the index has no dimensions".into()))?;

        // Do the one-time setup now, so it does not slow down the first search.
        index.prepare();
        Ok(Self {
            index,
            dimensions,
            chunk_ids,
        })
    }
}

impl VectorStore for TurbovecStore {
    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn len(&self) -> usize {
        self.chunk_ids.len()
    }

    fn add(&mut self, chunk_ids: &[String], vectors: &[Vec<f32>]) -> Result<(), Error> {
        check_vectors(vectors, chunk_ids.len(), self.dimensions)?;
        if vectors.is_empty() {
            return Ok(());
        }
        // TurboVec expects all numbers in one long list.
        self.index
            .add_2d(&vectors.concat(), self.dimensions)
            .map_err(|e| failed("add vectors", e))?;
        self.chunk_ids.extend_from_slice(chunk_ids);
        Ok(())
    }

    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<SearchHit>, Error> {
        if query.len() != self.dimensions {
            return Err(Error::VectorStore(format!(
                "the query has {} dimensions, but the index has {}",
                query.len(),
                self.dimensions
            )));
        }
        if self.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }

        let results = self
            .index
            .try_search(query, top_k)
            .map_err(|e| failed("search", e))?;
        let positions = results.indices_for_query(0);
        let scores = results.scores_for_query(0);
        Ok(positions
            .iter()
            .zip(scores)
            .map(|(&position, &score)| SearchHit {
                chunk_id: self.chunk_ids[position as usize].clone(),
                score,
            })
            .collect())
    }

    fn save(&self, folder: &Path) -> Result<(), Error> {
        fs::create_dir_all(folder).map_err(|e| failed("create the index folder", e))?;
        self.index
            .write(folder.join(INDEX_FILE))
            .map_err(|e| failed("save the TurboVec index", e))?;
        let json =
            serde_json::to_vec(&self.chunk_ids).map_err(|e| failed("save the chunk IDs", e))?;
        fs::write(folder.join(CHUNK_IDS_FILE), json).map_err(|e| failed("save the chunk IDs", e))
    }
}

fn failed(action: &str, cause: impl Display) -> Error {
    Error::VectorStore(format!("cannot {action}: {cause}"))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    const DIMENSIONS: usize = 64;

    /// A vector that points along one axis, so it matches only itself.
    fn axis(position: usize) -> Vec<f32> {
        let mut vector = vec![0.0; DIMENSIONS];
        vector[position] = 1.0;
        vector
    }

    /// Twenty chunks, C0 to C19, each on its own axis.
    fn store(bits: usize) -> TurbovecStore {
        let ids: Vec<String> = (0..20).map(|i| format!("C{i}")).collect();
        let vectors: Vec<Vec<f32>> = (0..20).map(axis).collect();
        let mut store = TurbovecStore::new(DIMENSIONS, bits).unwrap();
        store.add(&ids, &vectors).unwrap();
        store
    }

    /// Each test uses its own folder, because tests run at the same time.
    fn test_folder(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("turbovec-{name}-{}", std::process::id()))
    }

    #[test]
    fn finds_the_matching_chunk_with_two_and_four_bits() {
        for bits in [2, 4] {
            let hits = store(bits).search(&axis(7), 3).unwrap();
            assert_eq!(hits.len(), 3);
            assert_eq!(hits[0].chunk_id, "C7");
        }
    }

    #[test]
    fn saved_index_can_be_loaded() {
        let folder = test_folder("saved");
        store(4).save(&folder).unwrap();
        let loaded = TurbovecStore::load(&folder).unwrap();
        fs::remove_dir_all(&folder).unwrap();

        assert_eq!((loaded.len(), loaded.dimensions()), (20, DIMENSIONS));
        assert_eq!(loaded.search(&axis(7), 1).unwrap()[0].chunk_id, "C7");
    }

    #[test]
    fn missing_chunk_ids_are_detected() {
        let folder = test_folder("missing-ids");
        store(4).save(&folder).unwrap();
        fs::write(folder.join(CHUNK_IDS_FILE), "[]").unwrap();
        let result = TurbovecStore::load(&folder);
        fs::remove_dir_all(&folder).unwrap();

        assert!(result.is_err());
    }

    #[test]
    fn mismatched_input_is_rejected() {
        let mut store = store(4);
        assert!(store.search(&[1.0; 8], 1).is_err());
        assert!(store.add(&["X".into(), "Y".into()], &[axis(0)]).is_err());
        assert_eq!(store.len(), 20);
    }
}
