//! A collection: chunks that callers upload, with their text, metadata and vectors.
//!
//! Each collection is a folder with three files:
//! - `collection.json`: the embedding settings and the model fingerprint. It is
//!   written last when a collection is created, so a folder without it is an
//!   unfinished creation.
//! - `chunks.jsonl`: the chunk log, with text and metadata (see [`log`]).
//! - `index.tvim`: the vectors, in a [`TurbovecIdStore`].
//!
//! A batch is committed in this order: its log line is written and flushed to
//! disk, then the index is changed and saved. Opening a collection compares the
//! two. If only the last batch is missing from the index, the program stopped
//! between the two steps, and that batch is removed from the log. Any other
//! difference keeps the collection closed, and then no file is changed.
//!
//! Every change gets a version number from one counter per collection. Versions
//! therefore only grow, and a version that was ever returned to a caller is never
//! used again, even after a delete or a compaction. (A batch that is rolled back
//! was never confirmed to anyone, so its numbers can be given out again.)
//! Version 0 means "does not exist". Uploads may name the version they expect,
//! and are rejected as a whole if any chunk has another one.

pub mod fingerprint;
mod log;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::embedding::{EmbeddingProvider, check_vectors};
use crate::error::Error;
use crate::vector_store::IdVectorStore;
use crate::vector_store::turbovec_ids::TurbovecIdStore;
pub use fingerprint::{Fingerprint, Similarity};
use log::{ChunkLog, Line, LineKind, LogLine, Op};

const COLLECTION_FILE: &str = "collection.json";
const LOG_FILE: &str = "chunks.jsonl";
const INDEX_FILE: &str = "index.tvim";
/// Version of the folder layout, so later changes can be detected.
const FORMAT: u32 = 1;
/// Texts per embedding request, as in the benchmark.
const EMBEDDING_BATCH: usize = 16;
/// How often an upload embeds again if other uploads keep changing its chunks.
const MAX_ATTEMPTS: usize = 3;
const MAX_CHUNK_ID_CHARS: usize = 200;
/// Opening compacts the log once it holds this many times more changes than live chunks.
const COMPACT_FACTOR: usize = 2;
/// ... and at least this many changes, so small logs are left alone.
const COMPACT_MIN_OPS: usize = 1000;

/// What the vectors were made with. Must be identical to use a collection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingSettings {
    pub model: String,
    pub dimensions: usize,
    pub document_prefix: String,
    pub query_prefix: String,
}

impl EmbeddingSettings {
    pub fn of(provider: &dyn EmbeddingProvider) -> Self {
        Self {
            model: provider.model().into(),
            dimensions: provider.dimensions(),
            document_prefix: provider.document_prefix().into(),
            query_prefix: provider.query_prefix().into(),
        }
    }
}

/// The contents of `collection.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollectionInfo {
    pub format: u32,
    pub created_unix_seconds: u64,
    pub embedding: EmbeddingSettings,
    /// TurboVec bits per dimension.
    pub bits: usize,
    pub fingerprint: Fingerprint,
}

/// A chunk as the collection keeps it.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredChunk {
    pub chunk_id: String,
    pub version: u64,
    pub text: String,
    pub text_sha256: String,
    pub metadata: Map<String, Value>,
    /// The vector's ID in the index. Internal: callers use `chunk_id`.
    id: u64,
}

/// One chunk of an upload.
#[derive(Debug, Clone)]
pub struct ChunkInput {
    pub chunk_id: String,
    pub text: String,
    pub metadata: Map<String, Value>,
    /// If given, the upload is rejected unless the chunk has this version now.
    /// 0 means the chunk must not exist yet.
    pub expected_version: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Change {
    Added,
    /// New text: the old text and vector were replaced.
    Replaced,
    /// Same text, new metadata. The vector was kept.
    MetadataUpdated,
    Unchanged,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChunkResult {
    pub chunk_id: String,
    pub change: Change,
    /// The chunk's version after the upload.
    pub version: u64,
}

#[derive(Debug)]
pub struct UploadReport {
    /// In the order of the upload.
    pub chunks: Vec<ChunkResult>,
    /// Number of texts that were embedded.
    pub embedded: usize,
    pub embedding_time: Duration,
    /// Time to write the log and save the index.
    pub commit_time: Duration,
}

#[derive(Debug, Clone)]
pub struct ChunkHit {
    pub chunk_id: String,
    pub version: u64,
    pub score: f32,
    pub text: String,
    pub metadata: Map<String, Value>,
}

#[derive(Debug)]
pub struct CollectionSearch {
    /// Best first.
    pub hits: Vec<ChunkHit>,
    pub embedding_time: Duration,
    pub search_time: Duration,
}

/// A collection that is open and passed every check.
///
/// An incompatible or inconsistent collection cannot be opened at all, so it can
/// never be searched or changed.
pub struct Collection {
    folder: PathBuf,
    info: CollectionInfo,
    /// Shared with other collections that use the same model.
    embedding: Arc<dyn EmbeddingProvider>,
    /// Searches share the lock. A commit holds it alone, but only for the
    /// short file and index work: embedding always happens without the lock.
    state: RwLock<State>,
}

impl Collection {
    /// Creates an empty collection in `folder`, which must not exist yet.
    ///
    /// `fingerprint` must be measured from `embedding` (see [`Fingerprint::measure`]).
    /// It is measured by the caller, so one measurement can serve many collections.
    pub fn create(
        folder: &Path,
        embedding: Arc<dyn EmbeddingProvider>,
        fingerprint: &Fingerprint,
        bits: usize,
    ) -> Result<Self, Error> {
        let settings = EmbeddingSettings::of(embedding.as_ref());
        if fingerprint.dimensions() != Some(settings.dimensions) {
            return Err(Error::InvalidInput(
                "the fingerprint was not made with this embedding provider".into(),
            ));
        }
        if let Some(parent) = folder.parent() {
            fs::create_dir_all(parent).map_err(|e| Error::file(parent, e))?;
        }
        // Fails if the folder exists, so two creations cannot both succeed.
        fs::create_dir(folder).map_err(|e| match e.kind() {
            std::io::ErrorKind::AlreadyExists => {
                Error::InvalidInput(format!("{} already exists", folder.display()))
            }
            _ => Error::file(folder, e),
        })?;

        let store = TurbovecIdStore::create(&folder.join(INDEX_FILE), settings.dimensions, bits)?;
        let log = ChunkLog::create(&folder.join(LOG_FILE))?;
        let info = CollectionInfo {
            format: FORMAT,
            created_unix_seconds: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            embedding: settings,
            bits,
            fingerprint: fingerprint.clone(),
        };
        let path = folder.join(COLLECTION_FILE);
        let json = serde_json::to_vec_pretty(&info).map_err(|e| Error::file(&path, e.into()))?;
        log::write_atomically(&path, &json)?;

        Ok(Self {
            folder: folder.to_path_buf(),
            info,
            embedding,
            state: RwLock::new(State {
                store,
                log,
                chunks: Chunks::new(),
                broken: None,
            }),
        })
    }

    /// Opens a collection, but only if `embedding` is the model that made it.
    ///
    /// `current` is the fingerprint of `embedding` now. Every sentence, on both
    /// paths, must have at least `min_similarity` with the stored fingerprint.
    pub fn open(
        folder: &Path,
        embedding: Arc<dyn EmbeddingProvider>,
        current: &Fingerprint,
        min_similarity: f64,
    ) -> Result<Self, Error> {
        if !(0.0..=1.0).contains(&min_similarity) {
            return Err(Error::InvalidConfig(format!(
                "min_similarity must be between 0 and 1, not {min_similarity}"
            )));
        }
        let path = folder.join(COLLECTION_FILE);
        let json = fs::read(&path).map_err(|e| Error::file(&path, e))?;
        let info: CollectionInfo =
            serde_json::from_slice(&json).map_err(|e| Error::file(&path, e.into()))?;

        // Checked before the log is read, so an incompatible collection is never changed.
        check_compatible(&info, embedding.as_ref(), current, min_similarity)?;
        let state = load_state(folder, &info)?;

        let collection = Self {
            folder: folder.to_path_buf(),
            info,
            embedding,
            state: RwLock::new(state),
        };
        collection.compact_if_worthwhile()?;
        Ok(collection)
    }

    pub fn info(&self) -> &CollectionInfo {
        &self.info
    }

    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// Number of chunks.
    pub fn len(&self) -> Result<usize, Error> {
        Ok(self.read()?.chunks.by_chunk_id.len())
    }

    pub fn is_empty(&self) -> Result<bool, Error> {
        Ok(self.len()? == 0)
    }

    pub fn get(&self, chunk_id: &str) -> Result<Option<StoredChunk>, Error> {
        Ok(self.read()?.chunks.by_chunk_id.get(chunk_id).cloned())
    }

    /// Adds, replaces or updates chunks, as one batch: either every chunk is
    /// committed, or none is.
    ///
    /// Texts that are new or changed are embedded first, without any lock. Then
    /// the batch is checked again and committed under the write lock, because
    /// another upload may have committed in the meantime. When two uploads change
    /// the same chunk, the later commit wins, unless `expected_version` is given.
    pub async fn upload(&self, inputs: Vec<ChunkInput>) -> Result<UploadReport, Error> {
        check_inputs(&inputs)?;
        let hashes: Vec<String> = inputs.iter().map(|c| sha256_hex(&c.text)).collect();
        // Vectors by text hash, kept between attempts.
        let mut vectors: HashMap<String, Vec<f32>> = HashMap::new();
        let mut embedding_time = Duration::ZERO;

        for _ in 0..MAX_ATTEMPTS {
            // A first check with the read lock finds version conflicts before
            // any embedding is paid for.
            if let Plan::NeedsVectors(missing) = self.plan(&inputs, &hashes, &vectors)? {
                let start = Instant::now();
                self.embed(&inputs, &hashes, &missing, &mut vectors).await?;
                embedding_time += start.elapsed();
            }
            let start = Instant::now();
            if let Some(chunks) = self.commit(&inputs, &hashes, &vectors)? {
                return Ok(UploadReport {
                    chunks,
                    embedded: vectors.len(),
                    embedding_time,
                    commit_time: start.elapsed(),
                });
            }
            // Another upload changed a text in the meantime. Embed what is missing now.
        }
        Err(Error::Unavailable(
            "other uploads kept changing these chunks; try again".into(),
        ))
    }

    /// Deletes one chunk. Returns `false` if it did not exist.
    pub fn delete(&self, chunk_id: &str, expected_version: Option<u64>) -> Result<bool, Error> {
        let mut state = self.write()?;
        let current = state
            .chunks
            .by_chunk_id
            .get(chunk_id)
            .map(|chunk| (chunk.id, chunk.version));
        check_version(chunk_id, expected_version, current.map_or(0, |(_, v)| v))?;
        let Some((id, _)) = current else {
            return Ok(false);
        };
        state.apply(&self.folder, &self.info, vec![Op::Delete { id }], Vec::new())?;
        Ok(true)
    }

    pub async fn search(&self, question: &str, top_k: usize) -> Result<CollectionSearch, Error> {
        let start = Instant::now();
        let vector = self.embedding.embed_query(question).await?;
        let embedding_time = start.elapsed();

        let start = Instant::now();
        let hits = self.search_vector(&vector, top_k)?;
        Ok(CollectionSearch {
            hits,
            embedding_time,
            search_time: start.elapsed(),
        })
    }

    /// Rewrites the log with only the live chunks.
    pub fn compact(&self) -> Result<(), Error> {
        self.write()?.compact(&self.folder.join(LOG_FILE))
    }

    fn compact_if_worthwhile(&self) -> Result<(), Error> {
        let mut state = self.write()?;
        let live = state.chunks.by_chunk_id.len();
        if state.chunks.ops >= COMPACT_FACTOR * live.max(COMPACT_MIN_OPS) {
            state.compact(&self.folder.join(LOG_FILE))?;
        }
        Ok(())
    }

    // The functions below take the lock. They are not async, so a lock can never
    // be held while waiting for the embedding service.

    fn read(&self) -> Result<RwLockReadGuard<'_, State>, Error> {
        let state = self.state.read().map_err(|_| poisoned())?;
        if let Some(reason) = &state.broken {
            return Err(Error::Unavailable(reason.clone()));
        }
        Ok(state)
    }

    fn write(&self) -> Result<RwLockWriteGuard<'_, State>, Error> {
        let state = self.state.write().map_err(|_| poisoned())?;
        if let Some(reason) = &state.broken {
            return Err(Error::Unavailable(reason.clone()));
        }
        Ok(state)
    }

    fn plan(
        &self,
        inputs: &[ChunkInput],
        hashes: &[String],
        vectors: &HashMap<String, Vec<f32>>,
    ) -> Result<Plan, Error> {
        plan_batch(&self.read()?.chunks, inputs, hashes, vectors)
    }

    /// Commits the batch, or returns `None` if a vector is missing.
    fn commit(
        &self,
        inputs: &[ChunkInput],
        hashes: &[String],
        vectors: &HashMap<String, Vec<f32>>,
    ) -> Result<Option<Vec<ChunkResult>>, Error> {
        let mut state = self.write()?;
        let actions = match plan_batch(&state.chunks, inputs, hashes, vectors)? {
            Plan::NeedsVectors(_) => return Ok(None),
            Plan::Ready(actions) => actions,
        };
        let (ops, results, new_vectors) =
            state.chunks.changes(inputs, hashes, &actions, vectors);
        state.apply(&self.folder, &self.info, ops, new_vectors)?;
        Ok(Some(results))
    }

    /// Embeds the texts of `missing`, each distinct text once.
    async fn embed(
        &self,
        inputs: &[ChunkInput],
        hashes: &[String],
        missing: &[usize],
        vectors: &mut HashMap<String, Vec<f32>>,
    ) -> Result<(), Error> {
        let mut seen = HashSet::new();
        let wanted: Vec<usize> = missing
            .iter()
            .copied()
            .filter(|&i| seen.insert(&hashes[i]))
            .collect();

        for batch in wanted.chunks(EMBEDDING_BATCH) {
            let texts: Vec<&str> = batch.iter().map(|&i| inputs[i].text.as_str()).collect();
            let embedded = self.embedding.embed_documents(&texts).await.map_err(|e| {
                let first = &inputs[batch[0]].chunk_id;
                let last = &inputs[batch[batch.len() - 1]].chunk_id;
                Error::Embedding(format!("cannot embed chunks {first} to {last}: {e}"))
            })?;
            check_vectors(&embedded, texts.len(), self.info.embedding.dimensions)?;
            for (&i, vector) in batch.iter().zip(embedded) {
                vectors.insert(hashes[i].clone(), vector);
            }
        }
        Ok(())
    }

    fn search_vector(&self, vector: &[f32], top_k: usize) -> Result<Vec<ChunkHit>, Error> {
        let state = self.read()?;
        state
            .store
            .search(vector, top_k)?
            .into_iter()
            .map(|hit| {
                let chunk = state.chunks.by_vector_id(hit.id).ok_or_else(|| {
                    Error::VectorStore(format!("vector {} has no chunk", hit.id))
                })?;
                Ok(ChunkHit {
                    chunk_id: chunk.chunk_id.clone(),
                    version: chunk.version,
                    score: hit.score,
                    text: chunk.text.clone(),
                    metadata: chunk.metadata.clone(),
                })
            })
            .collect()
    }
}

/// Everything behind the lock.
struct State {
    store: TurbovecIdStore,
    log: ChunkLog,
    chunks: Chunks,
    /// Set if a failure left files that only a reopen can sort out.
    broken: Option<String>,
}

impl State {
    /// Commits one batch: the log first, then the index, then memory.
    fn apply(
        &mut self,
        folder: &Path,
        info: &CollectionInfo,
        ops: Vec<Op>,
        new_vectors: Vec<(u64, Vec<f32>)>,
    ) -> Result<(), Error> {
        if ops.is_empty() {
            return Ok(());
        }
        let line = Line {
            kind: LineKind::Batch,
            ops,
        };
        if let Err(error) = self.log.append(&line) {
            if self.log.is_damaged() {
                self.broken = Some(format!("a failed write to the chunk log could not be undone: {error}"));
            }
            return Err(error);
        }

        let removed: Vec<u64> = line
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::Delete { id } => Some(*id),
                _ => None,
            })
            .collect();
        if !new_vectors.is_empty() || !removed.is_empty() {
            if let Err(error) = self.save_vectors(new_vectors, &removed) {
                // The log has the batch and the index may not. Reopening from
                // disk compares the two and keeps whichever state is complete.
                self.reload(folder, info);
                return Err(error);
            }
        }

        for op in &line.ops {
            self.chunks
                .apply(op)
                .expect("the batch was planned against this state");
        }
        Ok(())
    }

    fn save_vectors(&mut self, new_vectors: Vec<(u64, Vec<f32>)>, removed: &[u64]) -> Result<(), Error> {
        let (ids, vectors): (Vec<u64>, Vec<Vec<f32>>) = new_vectors.into_iter().unzip();
        self.store.add(&ids, &vectors)?;
        for &id in removed {
            self.store.remove(id);
        }
        self.store.save()
    }

    fn reload(&mut self, folder: &Path, info: &CollectionInfo) {
        match load_state(folder, info) {
            Ok(state) => *self = state,
            Err(error) => {
                self.broken = Some(format!("a failed save could not be undone: {error}"));
            }
        }
    }

    fn compact(&mut self, path: &Path) -> Result<(), Error> {
        let mut ops = vec![Op::Counters {
            next_id: self.chunks.next_id,
            next_version: self.chunks.next_version,
        }];
        let mut live: Vec<&StoredChunk> = self.chunks.by_chunk_id.values().collect();
        live.sort_by_key(|chunk| chunk.id);
        ops.extend(live.into_iter().map(|chunk| chunk.to_op()));
        let line = Line {
            kind: LineKind::Snapshot,
            ops,
        };

        let mut bytes = serde_json::to_vec(&line).map_err(|e| Error::file(path, e.into()))?;
        bytes.push(b'\n');
        log::write_atomically(path, &bytes)?;
        // From here on the old file is gone, so appending must go to the new one.
        match ChunkLog::open(path, bytes.len() as u64) {
            Ok(log) => self.log = log,
            Err(error) => {
                self.broken = Some(format!("cannot reopen the chunk log after compaction: {error}"));
                return Err(error);
            }
        }
        self.chunks.ops = line.ops.len();
        Ok(())
    }
}

/// Opens the index and the log, and checks that they agree.
/// No file is changed unless they do, possibly after removing the last batch.
fn load_state(folder: &Path, info: &CollectionInfo) -> Result<State, Error> {
    let store = TurbovecIdStore::open(&folder.join(INDEX_FILE))?;
    if store.bits() != info.bits || store.dimensions() != info.embedding.dimensions {
        return Err(Error::Unavailable(format!(
            "the index has {} bits and {} dimensions, but collection.json says {} and {}",
            store.bits(),
            store.dimensions(),
            info.bits,
            info.embedding.dimensions
        )));
    }

    let log_path = folder.join(LOG_FILE);
    let contents = log::read(&log_path)?;
    let index_ids: HashSet<u64> = store.ids().into_iter().collect();
    let mut chunks = Chunks::replay(&contents.lines)?;
    let mut keep = contents.valid_len;

    if chunks.vector_ids() != index_ids {
        // Did the program stop after writing the last batch, but before the
        // index saved it? Then the index matches the state before that batch.
        let rollback = match contents.lines.split_last() {
            Some((last, earlier)) if last.line.kind == LineKind::Batch => {
                (chunks.vector_ids_before(&last.line) == index_ids).then_some((earlier, last.offset))
            }
            _ => None,
        };
        let Some((earlier, offset)) = rollback else {
            return Err(Error::Unavailable(format!(
                "the index has {} vectors and the chunk log {} chunks, and they differ by more than the last upload",
                index_ids.len(),
                chunks.by_chunk_id.len()
            )));
        };
        chunks = Chunks::replay(earlier)?;
        keep = offset;
    }

    // Cuts off an incomplete last line or a batch the index never saved.
    let log = ChunkLog::open(&log_path, keep)?;
    Ok(State {
        store,
        log,
        chunks,
        broken: None,
    })
}

fn check_compatible(
    info: &CollectionInfo,
    provider: &dyn EmbeddingProvider,
    current: &Fingerprint,
    min_similarity: f64,
) -> Result<(), Error> {
    if info.format != FORMAT {
        return Err(Error::Unavailable(format!(
            "folder format {} is not supported",
            info.format
        )));
    }
    let now = EmbeddingSettings::of(provider);
    if info.embedding != now {
        return Err(Error::Unavailable(format!(
            "made with {:?}, but the embedding provider is {:?}",
            info.embedding, now
        )));
    }
    let similarity = info
        .fingerprint
        .compare(current)
        .map_err(|e| Error::Unavailable(e.to_string()))?;
    let lowest = similarity.lowest();
    if lowest.is_nan() || lowest < min_similarity {
        return Err(Error::Unavailable(format!(
            "the model now gives different vectors: lowest fingerprint similarity {lowest:.8}, at least {min_similarity} needed"
        )));
    }
    Ok(())
}

/// The chunks as the log describes them, plus lookups by vector ID.
#[derive(Debug)]
struct Chunks {
    by_chunk_id: HashMap<String, StoredChunk>,
    chunk_id_of: HashMap<u64, String>,
    next_id: u64,
    next_version: u64,
    /// Changes read or written since the log was last compacted.
    ops: usize,
}

impl Chunks {
    fn new() -> Self {
        Self {
            by_chunk_id: HashMap::new(),
            chunk_id_of: HashMap::new(),
            // 0 is never used, so version 0 can mean "does not exist".
            next_id: 1,
            next_version: 1,
            ops: 0,
        }
    }

    fn replay(lines: &[LogLine]) -> Result<Self, Error> {
        let mut chunks = Self::new();
        for line in lines {
            for op in &line.line.ops {
                chunks.apply(op).map_err(|reason| {
                    Error::Unavailable(format!(
                        "the chunk log is inconsistent at byte {}: {reason}",
                        line.offset
                    ))
                })?;
            }
        }
        Ok(chunks)
    }

    fn apply(&mut self, op: &Op) -> Result<(), String> {
        match op {
            Op::Put {
                id,
                version,
                chunk_id,
                text_sha256,
                text,
                metadata,
            } => {
                if self.chunk_id_of.contains_key(id) {
                    return Err(format!("vector ID {id} is used twice"));
                }
                if self.by_chunk_id.contains_key(chunk_id) {
                    return Err(format!("chunk {chunk_id} is added twice"));
                }
                self.chunk_id_of.insert(*id, chunk_id.clone());
                self.by_chunk_id.insert(
                    chunk_id.clone(),
                    StoredChunk {
                        chunk_id: chunk_id.clone(),
                        version: *version,
                        text: text.clone(),
                        text_sha256: text_sha256.clone(),
                        metadata: metadata.clone(),
                        id: *id,
                    },
                );
                self.next_id = self.next_id.max(id + 1);
                self.next_version = self.next_version.max(version + 1);
            }
            Op::Metadata {
                id,
                version,
                metadata,
            } => {
                let chunk_id = self
                    .chunk_id_of
                    .get(id)
                    .ok_or_else(|| format!("metadata for unknown vector ID {id}"))?;
                let chunk = self
                    .by_chunk_id
                    .get_mut(chunk_id)
                    .expect("both maps hold the same chunks");
                chunk.metadata = metadata.clone();
                chunk.version = *version;
                self.next_version = self.next_version.max(version + 1);
            }
            Op::Delete { id } => {
                let chunk_id = self
                    .chunk_id_of
                    .remove(id)
                    .ok_or_else(|| format!("delete of unknown vector ID {id}"))?;
                self.by_chunk_id.remove(&chunk_id);
            }
            Op::Counters {
                next_id,
                next_version,
            } => {
                self.next_id = self.next_id.max(*next_id);
                self.next_version = self.next_version.max(*next_version);
            }
        }
        self.ops += 1;
        Ok(())
    }

    fn by_vector_id(&self, id: u64) -> Option<&StoredChunk> {
        self.by_chunk_id.get(self.chunk_id_of.get(&id)?)
    }

    fn vector_ids(&self) -> HashSet<u64> {
        self.chunk_id_of.keys().copied().collect()
    }

    /// The vector IDs before `line` was applied. Exact, because IDs are never reused.
    fn vector_ids_before(&self, line: &Line) -> HashSet<u64> {
        let mut ids = self.vector_ids();
        for op in &line.ops {
            match op {
                Op::Put { id, .. } => {
                    ids.remove(id);
                }
                Op::Delete { id } => {
                    ids.insert(*id);
                }
                Op::Metadata { .. } | Op::Counters { .. } => {}
            }
        }
        ids
    }

    /// Turns planned actions into log operations, results and new vectors.
    /// Changes nothing: the counters only move when the batch is applied.
    fn changes(
        &self,
        inputs: &[ChunkInput],
        hashes: &[String],
        actions: &[Action],
        vectors: &HashMap<String, Vec<f32>>,
    ) -> (Vec<Op>, Vec<ChunkResult>, Vec<(u64, Vec<f32>)>) {
        let (mut next_id, mut next_version) = (self.next_id, self.next_version);
        let mut ops = Vec::new();
        let mut results = Vec::with_capacity(inputs.len());
        let mut new_vectors = Vec::new();

        for ((input, hash), action) in inputs.iter().zip(hashes).zip(actions) {
            let (change, version) = match *action {
                Action::Keep { version } => (Change::Unchanged, version),
                Action::UpdateMetadata { id } => {
                    let version = take(&mut next_version);
                    ops.push(Op::Metadata {
                        id,
                        version,
                        metadata: input.metadata.clone(),
                    });
                    (Change::MetadataUpdated, version)
                }
                Action::Add | Action::Replace { .. } => {
                    let change = match *action {
                        Action::Replace { old_id } => {
                            ops.push(Op::Delete { id: old_id });
                            Change::Replaced
                        }
                        _ => Change::Added,
                    };
                    let id = take(&mut next_id);
                    let version = take(&mut next_version);
                    ops.push(Op::Put {
                        id,
                        version,
                        chunk_id: input.chunk_id.clone(),
                        text_sha256: hash.clone(),
                        text: input.text.clone(),
                        metadata: input.metadata.clone(),
                    });
                    new_vectors.push((id, vectors[hash].clone()));
                    (change, version)
                }
            };
            results.push(ChunkResult {
                chunk_id: input.chunk_id.clone(),
                change,
                version,
            });
        }
        (ops, results, new_vectors)
    }
}

impl StoredChunk {
    fn to_op(&self) -> Op {
        Op::Put {
            id: self.id,
            version: self.version,
            chunk_id: self.chunk_id.clone(),
            text_sha256: self.text_sha256.clone(),
            text: self.text.clone(),
            metadata: self.metadata.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Action {
    Add,
    Replace { old_id: u64 },
    UpdateMetadata { id: u64 },
    Keep { version: u64 },
}

#[derive(Debug, PartialEq)]
enum Plan {
    /// Positions in the upload whose text has no vector yet.
    NeedsVectors(Vec<usize>),
    Ready(Vec<Action>),
}

/// Decides what each chunk of an upload needs, against the current chunks.
/// Any version conflict rejects the whole batch.
fn plan_batch(
    chunks: &Chunks,
    inputs: &[ChunkInput],
    hashes: &[String],
    vectors: &HashMap<String, Vec<f32>>,
) -> Result<Plan, Error> {
    let mut missing = Vec::new();
    let mut actions = Vec::with_capacity(inputs.len());
    for (position, (input, hash)) in inputs.iter().zip(hashes).enumerate() {
        let current = chunks.by_chunk_id.get(&input.chunk_id);
        check_version(
            &input.chunk_id,
            input.expected_version,
            current.map_or(0, |c| c.version),
        )?;
        let action = match current {
            None => Action::Add,
            Some(c) if &c.text_sha256 != hash => Action::Replace { old_id: c.id },
            Some(c) if c.metadata != input.metadata => Action::UpdateMetadata { id: c.id },
            Some(c) => Action::Keep { version: c.version },
        };
        if matches!(action, Action::Add | Action::Replace { .. }) && !vectors.contains_key(hash) {
            missing.push(position);
        }
        actions.push(action);
    }
    Ok(if missing.is_empty() {
        Plan::Ready(actions)
    } else {
        Plan::NeedsVectors(missing)
    })
}

fn check_version(chunk_id: &str, expected: Option<u64>, current: u64) -> Result<(), Error> {
    match expected {
        Some(expected) if expected != current => Err(Error::VersionConflict {
            chunk_id: chunk_id.into(),
            expected,
            current,
        }),
        _ => Ok(()),
    }
}

fn check_inputs(inputs: &[ChunkInput]) -> Result<(), Error> {
    if inputs.is_empty() {
        return Err(Error::InvalidInput("the upload has no chunks".into()));
    }
    let mut seen = HashSet::new();
    for input in inputs {
        let id = &input.chunk_id;
        if id.is_empty() || id.chars().count() > MAX_CHUNK_ID_CHARS || id.chars().any(char::is_control) {
            return Err(Error::InvalidInput(format!(
                "chunk ID {id:?} must have 1 to {MAX_CHUNK_ID_CHARS} characters and no control characters"
            )));
        }
        if input.text.trim().is_empty() {
            return Err(Error::InvalidInput(format!("chunk {id} has no text")));
        }
        if !seen.insert(id.as_str()) {
            return Err(Error::InvalidInput(format!("chunk {id} appears twice in the upload")));
        }
    }
    Ok(())
}

fn take(counter: &mut u64) -> u64 {
    let value = *counter;
    *counter += 1;
    value
}

fn sha256_hex(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

fn poisoned() -> Error {
    Error::Unavailable("an earlier operation on this collection crashed".into())
}
