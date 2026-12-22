//! A TurboVec index whose vectors keep a stable number ID.
//!
//! Unlike [`super::turbovec::TurbovecStore`], vectors can be removed, and saving
//! appends only what changed since the last save instead of rewriting the file.
//!
//! TurboVec makes each save crash-safe: if the program stops during a save, the
//! file reopens as it was after the previous save. Only one process may save to
//! a file at a time.

use std::fs;
use std::path::{Path, PathBuf};

use turbovec::IdMapIndex;

use super::{IdSearchHit, IdVectorStore, check_query, failed};
use crate::embedding::check_vectors;
use crate::error::Error;

pub struct TurbovecIdStore {
    index: IdMapIndex,
    dimensions: usize,
    /// The file this store saves to.
    path: PathBuf,
}

impl TurbovecIdStore {
    /// Creates an empty index and saves it to `path`, which must not exist yet.
    /// TurboVec needs `dimensions` to be a multiple of 8, and `bits` to be 2, 3 or 4.
    pub fn create(path: &Path, dimensions: usize, bits: usize) -> Result<Self, Error> {
        if path.exists() {
            return Err(Error::VectorStore(format!(
                "{} already exists",
                path.display()
            )));
        }
        if let Some(folder) = path.parent() {
            fs::create_dir_all(folder).map_err(|e| failed("create the index folder", e))?;
        }
        let index = IdMapIndex::new(dimensions, bits)
            .map_err(|e| failed("create the TurboVec index", e))?;
        let mut store = Self {
            index,
            dimensions,
            path: path.to_path_buf(),
        };
        store.save()?;
        Ok(store)
    }

    /// Opens an index saved by this store. Later saves go to the same file.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let index =
            IdMapIndex::load(path).map_err(|e| failed("load the TurboVec index", e))?;
        let dimensions = index
            .dim_opt()
            .ok_or_else(|| Error::VectorStore("the index has no dimensions".into()))?;

        // Do the one-time setup now, so it does not slow down the first search.
        index.prepare();
        Ok(Self {
            index,
            dimensions,
            path: path.to_path_buf(),
        })
    }

    /// Bits stored per dimension: 2, 3 or 4.
    pub fn bits(&self) -> usize {
        self.index.bit_width()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl IdVectorStore for TurbovecIdStore {
    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn len(&self) -> usize {
        self.index.len()
    }

    fn contains(&self, id: u64) -> bool {
        self.index.contains(id)
    }

    fn ids(&self) -> Vec<u64> {
        self.index.iter_ids().collect()
    }

    fn add(&mut self, ids: &[u64], vectors: &[Vec<f32>]) -> Result<(), Error> {
        check_vectors(vectors, ids.len(), self.dimensions)?;
        if vectors.is_empty() {
            return Ok(());
        }
        // TurboVec checks every ID before it changes anything, so a rejected
        // batch leaves the index as it was.
        self.index
            .add_with_ids(&vectors.concat(), ids)
            .map_err(|e| failed("add vectors", e))
    }

    fn remove(&mut self, id: u64) -> bool {
        self.index.remove(id)
    }

    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<IdSearchHit>, Error> {
        check_query(query, self.dimensions)?;
        if self.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }

        let results = self
            .index
            .try_search(query, top_k)
            .map_err(|e| failed("search", e))?;
        Ok(results
            .ids_for_query(0)
            .iter()
            .zip(results.scores_for_query(0))
            .map(|(&id, &score)| IdSearchHit { id, score })
            .collect())
    }

    fn save(&mut self) -> Result<(), Error> {
        self.index
            .sync(&self.path)
            .map_err(|e| failed("save the TurboVec index", e))
    }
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

    /// A folder of its own for each test, because tests run at the same time.
    /// It is deleted when the test ends, even if the test fails.
    struct TestFolder(PathBuf);

    impl TestFolder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("turbovec-ids-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }

        fn file(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TestFolder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Twenty vectors with IDs 100 to 119. ID `100 + i` lies on axis `i`.
    fn store(path: &Path, bits: usize) -> TurbovecIdStore {
        let mut store = TurbovecIdStore::create(path, DIMENSIONS, bits).unwrap();
        let ids: Vec<u64> = (100..120).collect();
        let vectors: Vec<Vec<f32>> = (0..20).map(axis).collect();
        store.add(&ids, &vectors).unwrap();
        store
    }

    fn best_id(store: &TurbovecIdStore, position: usize) -> u64 {
        store.search(&axis(position), 1).unwrap()[0].id
    }

    #[test]
    fn finds_vectors_by_id_with_two_three_and_four_bits() {
        let folder = TestFolder::new("bits");
        for bits in [2, 3, 4] {
            let store = store(&folder.file(&format!("{bits}.tvim")), bits);
            assert_eq!(store.bits(), bits);
            let hits = store.search(&axis(7), 3).unwrap();
            assert_eq!(hits.len(), 3);
            assert_eq!(hits[0].id, 107);
        }
    }

    #[test]
    fn removed_vectors_are_never_returned_and_others_keep_their_ids() {
        let folder = TestFolder::new("remove");
        let mut store = store(&folder.file("index.tvim"), 4);

        // TurboVec moves the last vector (ID 119) into the freed place.
        assert!(store.remove(100));
        assert!(!store.remove(100));
        assert_eq!(store.len(), 19);
        assert!(!store.contains(100));

        let all = store.search(&axis(0), 20).unwrap();
        assert!(all.iter().all(|hit| hit.id != 100));
        assert_eq!(best_id(&store, 19), 119);
        assert_eq!(best_id(&store, 5), 105);
    }

    #[test]
    fn saved_changes_survive_reopening() {
        let folder = TestFolder::new("reopen");
        let path = folder.file("index.tvim");
        let mut store = store(&path, 4);
        store.save().unwrap();

        // Changes after the first save are appended by the second save.
        assert!(store.remove(105));
        store.add(&[200], &[axis(30)]).unwrap();
        store.save().unwrap();
        drop(store);

        let reopened = TurbovecIdStore::open(&path).unwrap();
        assert_eq!((reopened.len(), reopened.dimensions()), (20, DIMENSIONS));
        assert!(!reopened.contains(105));
        assert_eq!(best_id(&reopened, 30), 200);
        assert_eq!(best_id(&reopened, 7), 107);
    }

    #[test]
    fn a_reopened_store_can_change_and_save_again() {
        let folder = TestFolder::new("reopen-twice");
        let path = folder.file("index.tvim");
        store(&path, 4).save().unwrap();

        let mut reopened = TurbovecIdStore::open(&path).unwrap();
        reopened.add(&[400], &[axis(40)]).unwrap();
        assert!(reopened.remove(102));
        reopened.save().unwrap();
        drop(reopened);

        let again = TurbovecIdStore::open(&path).unwrap();
        assert_eq!(again.len(), 20);
        assert!(again.contains(400) && !again.contains(102));
        let mut ids = again.ids();
        ids.sort();
        assert_eq!(ids.first(), Some(&100));
        assert_eq!(ids.last(), Some(&400));
    }

    /// Stands in for a crash: the store is dropped without saving.
    #[test]
    fn changes_that_were_not_saved_are_lost_cleanly() {
        let folder = TestFolder::new("unsaved");
        let path = folder.file("index.tvim");
        let mut store = store(&path, 4);
        store.save().unwrap();

        store.add(&[300], &[axis(40)]).unwrap();
        assert!(store.remove(101));
        drop(store);

        let reopened = TurbovecIdStore::open(&path).unwrap();
        assert_eq!(reopened.len(), 20);
        assert!(reopened.contains(101));
        assert!(!reopened.contains(300));
    }

    #[test]
    fn bad_batches_change_nothing() {
        let folder = TestFolder::new("bad-batches");
        let mut store = store(&folder.file("index.tvim"), 4);

        // ID 100 is already stored, so 500 must not be added either.
        assert!(store.add(&[500, 100], &[axis(50), axis(51)]).is_err());
        // The same ID twice in one batch.
        assert!(store.add(&[600, 600], &[axis(52), axis(53)]).is_err());
        // Two IDs, one vector.
        assert!(store.add(&[700, 701], &[axis(54)]).is_err());
        // A vector whose length is not 1.
        let long: Vec<f32> = axis(55).iter().map(|x| x * 2.0).collect();
        assert!(store.add(&[800], &[long]).is_err());
        // A query with the wrong number of dimensions.
        assert!(store.search(&[1.0; 8], 1).is_err());

        assert_eq!(store.len(), 20);
        for id in [500, 600, 700, 800] {
            assert!(!store.contains(id));
        }
    }

    #[test]
    fn an_empty_store_is_saved_and_reopened() {
        let folder = TestFolder::new("empty");
        let path = folder.file("index.tvim");
        drop(TurbovecIdStore::create(&path, DIMENSIONS, 4).unwrap());

        let reopened = TurbovecIdStore::open(&path).unwrap();
        assert!(reopened.is_empty());
        assert!(reopened.search(&axis(0), 5).unwrap().is_empty());
    }

    #[test]
    fn create_never_overwrites_an_existing_index() {
        let folder = TestFolder::new("exists");
        let path = folder.file("index.tvim");
        store(&path, 4).save().unwrap();

        assert!(TurbovecIdStore::create(&path, DIMENSIONS, 4).is_err());
        assert_eq!(TurbovecIdStore::open(&path).unwrap().len(), 20);
    }

    #[test]
    fn a_file_that_is_not_an_index_is_rejected() {
        let folder = TestFolder::new("not-an-index");
        let path = folder.file("index.tvim");
        fs::create_dir_all(&folder.0).unwrap();
        fs::write(&path, "not an index").unwrap();

        assert!(TurbovecIdStore::open(&path).is_err());
    }

    #[test]
    fn many_threads_can_search_at_once() {
        let folder = TestFolder::new("threads");
        let store = store(&folder.file("index.tvim"), 4);

        // Each thread borrows the store read-only. This compiles only because
        // the store is `Sync`, meaning it is safe to share between threads.
        std::thread::scope(|scope| {
            for position in 0..8 {
                let store = &store;
                scope.spawn(move || {
                    assert_eq!(best_id(store, position), 100 + position as u64);
                });
            }
        });
    }
}
