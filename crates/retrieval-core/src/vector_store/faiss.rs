//! Exact search using FAISS flat indexes, which compare the query with every vector.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use faiss_next::{Index, IndexFlat, MetricType, read_index, write_index};

use super::{SearchHit, VectorStore, check_query, failed, load_chunk_ids, save_chunk_ids};
use crate::config::FaissIndex;
use crate::embedding::check_vectors;
use crate::error::Error;

const INDEX_FILE: &str = "index.faiss";

pub struct FaissStore {
    /// `faiss-next` needs exclusive access to search, so searches run one at a time.
    index: Mutex<IndexFlat>,
    kind: FaissIndex,
    dimensions: usize,
    /// FAISS only knows positions. `chunk_ids[i]` belongs to the vector at position `i`.
    chunk_ids: Vec<String>,
}

impl FaissStore {
    /// Creates an empty index.
    pub fn new(dimensions: usize, kind: FaissIndex) -> Result<Self, Error> {
        let size = u32::try_from(dimensions).map_err(|e| failed("create the FAISS index", e))?;
        let index =
            IndexFlat::new(size, metric(kind)).map_err(|e| failed("create the FAISS index", e))?;
        Ok(Self {
            index: Mutex::new(index),
            kind,
            dimensions,
            chunk_ids: Vec::new(),
        })
    }

    /// Opens an index written by `save`. Fails if it was built with a different metric.
    pub fn load(folder: &Path, kind: FaissIndex) -> Result<Self, Error> {
        let index = read_index(&index_path(folder)?)
            .and_then(|index| index.into_flat())
            .map_err(|e| failed("load the FAISS index", e))?;
        if index.metric_type() != metric(kind) {
            return Err(Error::VectorStore(format!(
                "the saved index uses {:?}, but the configuration asks for {:?}",
                index.metric_type(),
                metric(kind)
            )));
        }
        let chunk_ids = load_chunk_ids(folder, index.ntotal() as usize)?;
        Ok(Self {
            dimensions: index.d() as usize,
            index: Mutex::new(index),
            kind,
            chunk_ids,
        })
    }

    fn lock(&self) -> Result<MutexGuard<'_, IndexFlat>, Error> {
        self.index.lock().map_err(|e| failed("use the index", e))
    }
}

impl VectorStore for FaissStore {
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
        // FAISS expects all numbers in one long list.
        self.lock()?
            .add(&vectors.concat())
            .map_err(|e| failed("add vectors", e))?;
        self.chunk_ids.extend_from_slice(chunk_ids);
        Ok(())
    }

    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<SearchHit>, Error> {
        check_query(query, self.dimensions)?;
        let count = top_k.min(self.len());
        if count == 0 {
            return Ok(Vec::new());
        }

        let results = self
            .lock()?
            .search(query, count)
            .map_err(|e| failed("search", e))?;
        Ok(results
            .iter()
            .filter_map(|(label, value)| {
                // FAISS marks an unused result with an empty label.
                let position = label.get()? as usize;
                Some(SearchHit {
                    chunk_id: self.chunk_ids[position].clone(),
                    score: match self.kind {
                        FaissIndex::FlatIp => value,
                        // A smaller distance is better, so the sign is flipped.
                        FaissIndex::FlatL2 => -value,
                    },
                })
            })
            .collect())
    }

    fn save(&self, folder: &Path) -> Result<(), Error> {
        fs::create_dir_all(folder).map_err(|e| failed("create the index folder", e))?;
        write_index(&*self.lock()?, &index_path(folder)?)
            .map_err(|e| failed("save the FAISS index", e))?;
        save_chunk_ids(folder, &self.chunk_ids)
    }
}

fn metric(kind: FaissIndex) -> MetricType {
    match kind {
        FaissIndex::FlatIp => MetricType::InnerProduct,
        FaissIndex::FlatL2 => MetricType::L2,
    }
}

/// FAISS takes the path as text, so a path that is not valid text is an error.
fn index_path(folder: &Path) -> Result<String, Error> {
    let path: PathBuf = folder.join(INDEX_FILE);
    path.to_str().map(String::from).ok_or_else(|| {
        Error::VectorStore(format!("the path {} is not valid UTF-8", path.display()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIMENSIONS: usize = 64;

    /// A vector that points along one axis, so it matches only itself.
    fn axis(position: usize) -> Vec<f32> {
        let mut vector = vec![0.0; DIMENSIONS];
        vector[position] = 1.0;
        vector
    }

    /// Twenty chunks, C0 to C19, each on its own axis.
    fn store(kind: FaissIndex) -> FaissStore {
        let ids: Vec<String> = (0..20).map(|i| format!("C{i}")).collect();
        let vectors: Vec<Vec<f32>> = (0..20).map(axis).collect();
        let mut store = FaissStore::new(DIMENSIONS, kind).unwrap();
        store.add(&ids, &vectors).unwrap();
        store
    }

    /// Each test uses its own folder, because tests run at the same time.
    fn test_folder(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("faiss-{name}-{}", std::process::id()))
    }

    #[test]
    fn best_match_comes_first_with_both_metrics() {
        // Expected scores: the matching chunk, then any unrelated chunk.
        for (kind, best, other) in [
            (FaissIndex::FlatIp, 1.0, 0.0),
            (FaissIndex::FlatL2, 0.0, -2.0),
        ] {
            let hits = store(kind).search(&axis(7), 3).unwrap();
            assert_eq!(hits.len(), 3);
            assert_eq!(hits[0].chunk_id, "C7");
            assert_eq!((hits[0].score, hits[1].score), (best, other));
        }
    }

    #[test]
    fn saved_index_can_be_loaded() {
        let folder = test_folder("saved");
        store(FaissIndex::FlatIp).save(&folder).unwrap();
        let loaded = FaissStore::load(&folder, FaissIndex::FlatIp);
        fs::remove_dir_all(&folder).unwrap();

        let loaded = loaded.unwrap();
        assert_eq!((loaded.len(), loaded.dimensions()), (20, DIMENSIONS));
        assert_eq!(loaded.search(&axis(7), 1).unwrap()[0].chunk_id, "C7");
    }

    #[test]
    fn loading_with_another_metric_is_rejected() {
        let folder = test_folder("metric");
        store(FaissIndex::FlatIp).save(&folder).unwrap();
        let result = FaissStore::load(&folder, FaissIndex::FlatL2);
        fs::remove_dir_all(&folder).unwrap();

        assert!(result.is_err());
    }

    #[test]
    fn mismatched_input_is_rejected() {
        let mut store = store(FaissIndex::FlatIp);
        assert!(store.search(&[1.0; 8], 1).is_err());
        assert!(store.add(&["X".into(), "Y".into()], &[axis(0)]).is_err());
        assert_eq!(store.len(), 20);
    }
}
