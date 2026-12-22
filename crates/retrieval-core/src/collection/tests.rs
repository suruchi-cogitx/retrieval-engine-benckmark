use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use async_trait::async_trait;
use serde_json::json;
use tokio::sync::Barrier;

use super::*;
use crate::embedding::mock::MockEmbeddingProvider;

const DIMENSIONS: usize = 256;
const MIN_SIMILARITY: f64 = 0.9999;

// Texts without shared words, so the mock provider tells them apart.
const DISK: &str = "kernel swap memory pressure";
const FOOD: &str = "frozen peas freezer temperature";
const SHIRT: &str = "cotton shirt shrink wash";

/// The mock provider, plus what the tests need to watch and disturb it.
struct TestProvider {
    mock: MockEmbeddingProvider,
    model: String,
    query_prefix: String,
    /// Moves every vector a little, to stand in for another quantisation.
    shift: f32,
    /// Number of document texts embedded.
    embedded: AtomicUsize,
    /// If set, each document request waits here, so that concurrent uploads
    /// have all embedded before any of them commits.
    barrier: Mutex<Option<Arc<Barrier>>>,
}

impl TestProvider {
    fn new() -> Self {
        Self {
            mock: MockEmbeddingProvider::new(DIMENSIONS),
            model: "test-model".into(),
            query_prefix: String::new(),
            shift: 0.0,
            embedded: AtomicUsize::new(0),
            barrier: Mutex::new(None),
        }
    }

    fn embedded(&self) -> usize {
        self.embedded.load(Ordering::SeqCst)
    }

    fn hold_until(&self, uploads: usize) {
        *self.barrier.lock().unwrap() = Some(Arc::new(Barrier::new(uploads)));
    }

    fn shifted(&self, mut vector: Vec<f32>) -> Vec<f32> {
        if self.shift != 0.0 {
            vector[0] += self.shift;
            let length = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
            vector.iter_mut().for_each(|x| *x /= length);
        }
        vector
    }
}

#[async_trait]
impl EmbeddingProvider for TestProvider {
    fn model(&self) -> &str {
        &self.model
    }

    fn dimensions(&self) -> usize {
        DIMENSIONS
    }

    fn query_prefix(&self) -> &str {
        &self.query_prefix
    }

    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
        if texts.iter().any(|text| text.contains("FAIL")) {
            return Err(Error::Embedding("the model refused a text".into()));
        }
        let vectors = self.mock.embed_documents(texts).await?;
        self.embedded.fetch_add(texts.len(), Ordering::SeqCst);
        let barrier = self.barrier.lock().unwrap().clone();
        if let Some(barrier) = barrier {
            barrier.wait().await;
        }
        Ok(vectors.into_iter().map(|v| self.shifted(v)).collect())
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, Error> {
        Ok(self.shifted(self.mock.embed_query(text).await?))
    }
}

/// A folder of its own for each test, deleted when the test ends.
struct TestFolder(PathBuf);

impl TestFolder {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("collection-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        Self(path)
    }

    fn collection(&self) -> PathBuf {
        self.0.join("docs")
    }

    fn file(&self, name: &str) -> PathBuf {
        self.collection().join(name)
    }
}

impl Drop for TestFolder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A new collection. Its fingerprint comes from a separate provider, so
/// `provider` has embedded nothing yet.
async fn create(folder: &TestFolder, provider: &Arc<TestProvider>) -> Collection {
    let fingerprint = Fingerprint::measure(&TestProvider::new()).await.unwrap();
    Collection::create(&folder.collection(), provider.clone(), &fingerprint, 4).unwrap()
}

async fn open(folder: &TestFolder, provider: &Arc<TestProvider>) -> Result<Collection, Error> {
    let current = Fingerprint::measure(provider.as_ref()).await.unwrap();
    Collection::open(&folder.collection(), provider.clone(), &current, MIN_SIMILARITY)
}

fn chunk(id: &str, text: &str) -> ChunkInput {
    ChunkInput {
        chunk_id: id.into(),
        text: text.into(),
        metadata: Map::new(),
        expected_version: None,
    }
}

fn with_metadata(mut input: ChunkInput, metadata: Value) -> ChunkInput {
    input.metadata = metadata.as_object().unwrap().clone();
    input
}

fn expecting(mut input: ChunkInput, version: u64) -> ChunkInput {
    input.expected_version = Some(version);
    input
}

fn changes(report: &UploadReport) -> Vec<Change> {
    report.chunks.iter().map(|c| c.change).collect()
}

fn vectors_in_index(collection: &Collection) -> usize {
    collection.state.read().unwrap().store.len()
}

// --- Uploads ---

#[tokio::test]
async fn uploaded_chunks_are_found_with_text_metadata_and_version() {
    let folder = TestFolder::new("search");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;

    let report = collection
        .upload(vec![
            chunk("A", DISK),
            with_metadata(chunk("B", FOOD), json!({ "topic": "food" })),
            chunk("C", SHIRT),
        ])
        .await
        .unwrap();
    assert_eq!(changes(&report), [Change::Added; 3]);
    assert_eq!(report.embedded, 3);

    let hit = &collection.search("freezer temperature", 1).await.unwrap().hits[0];
    assert_eq!((hit.chunk_id.as_str(), hit.text.as_str()), ("B", FOOD));
    assert_eq!(hit.metadata["topic"], "food");
    assert_eq!(hit.version, report.chunks[1].version);
}

#[tokio::test]
async fn the_same_chunk_again_changes_nothing_and_embeds_nothing() {
    let folder = TestFolder::new("same-again");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    let first = collection.upload(vec![chunk("A", DISK)]).await.unwrap();
    let embedded = provider.embedded();

    let again = collection.upload(vec![chunk("A", DISK)]).await.unwrap();
    assert_eq!(changes(&again), [Change::Unchanged]);
    assert_eq!(again.chunks[0].version, first.chunks[0].version);
    assert_eq!(provider.embedded(), embedded);
}

#[tokio::test]
async fn new_metadata_alone_keeps_the_vector_and_embeds_nothing() {
    let folder = TestFolder::new("metadata");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    let first = collection.upload(vec![chunk("A", DISK)]).await.unwrap();
    let before = collection.get("A").unwrap().unwrap();
    let embedded = provider.embedded();

    let update = with_metadata(chunk("A", DISK), json!({ "topic": "linux" }));
    let report = collection.upload(vec![update]).await.unwrap();
    assert_eq!(changes(&report), [Change::MetadataUpdated]);
    assert!(report.chunks[0].version > first.chunks[0].version);
    assert_eq!(provider.embedded(), embedded);

    let after = collection.get("A").unwrap().unwrap();
    assert_eq!(after.id, before.id, "the vector must be kept");
    let hit = &collection.search("kernel swap", 1).await.unwrap().hits[0];
    assert_eq!(hit.metadata["topic"], "linux");

    drop(collection);
    let reopened = open(&folder, &provider).await.unwrap();
    assert_eq!(reopened.get("A").unwrap().unwrap(), after);
}

#[tokio::test]
async fn new_text_replaces_the_old_text_and_vector() {
    let folder = TestFolder::new("replace");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    collection.upload(vec![chunk("A", DISK)]).await.unwrap();

    let report = collection.upload(vec![chunk("A", FOOD)]).await.unwrap();
    assert_eq!(changes(&report), [Change::Replaced]);
    assert_eq!(vectors_in_index(&collection), 1);
    let hits = collection.search("kernel swap", 5).await.unwrap().hits;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].text, FOOD);
}

#[tokio::test]
async fn invalid_uploads_are_rejected_before_anything_is_embedded() {
    let folder = TestFolder::new("invalid");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;

    let invalid = [
        vec![],
        vec![chunk("A", DISK), chunk("A", FOOD)],
        vec![chunk("A", "   ")],
        vec![chunk("", DISK)],
        vec![chunk("A\nB", DISK)],
        vec![chunk(&"x".repeat(201), DISK)],
    ];
    for inputs in invalid {
        let result = collection.upload(inputs).await;
        assert!(matches!(result, Err(Error::InvalidInput(_))), "{result:?}");
    }
    assert_eq!(provider.embedded(), 0);
    assert!(collection.is_empty().unwrap());
}

#[tokio::test]
async fn a_failed_embedding_stores_nothing() {
    let folder = TestFolder::new("embedding-fails");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;

    // 20 chunks are two embedding requests. The second one fails.
    let mut inputs: Vec<ChunkInput> = (0..20)
        .map(|i| chunk(&format!("C{i}"), &format!("chunk number {i}")))
        .collect();
    inputs[18].text = "FAIL here".into();
    let result = collection.upload(inputs).await;

    assert!(matches!(result, Err(Error::Embedding(_))));
    assert_eq!(provider.embedded(), 16);
    assert!(collection.is_empty().unwrap());
    assert_eq!(vectors_in_index(&collection), 0);
}

#[tokio::test]
async fn deleted_chunks_are_gone_and_their_versions_are_never_reused() {
    let folder = TestFolder::new("delete");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    let report = collection
        .upload(vec![chunk("A", DISK), chunk("B", FOOD)])
        .await
        .unwrap();
    let (a, b) = (report.chunks[0].version, report.chunks[1].version);

    let wrong = collection.delete("A", Some(a + 10));
    assert!(matches!(wrong, Err(Error::VersionConflict { .. })));
    assert!(collection.delete("A", None).unwrap());
    assert!(!collection.delete("A", None).unwrap());
    assert!(collection.delete("B", Some(b)).unwrap());
    assert!(collection.is_empty().unwrap());
    assert_eq!(vectors_in_index(&collection), 0);

    let again = collection.upload(vec![chunk("A", DISK)]).await.unwrap();
    assert!(again.chunks[0].version > b);
}

// --- Versions and concurrent updates ---

#[tokio::test]
async fn a_version_conflict_rejects_the_whole_batch() {
    let folder = TestFolder::new("conflict");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    let v = collection.upload(vec![chunk("A", DISK)]).await.unwrap().chunks[0].version;
    let embedded = provider.embedded();

    let result = collection
        .upload(vec![chunk("B", FOOD), expecting(chunk("A", SHIRT), v + 1)])
        .await;
    match result {
        Err(Error::VersionConflict {
            chunk_id,
            expected,
            current,
        }) => assert_eq!((chunk_id.as_str(), expected, current), ("A", v + 1, v)),
        other => panic!("expected a version conflict, got {other:?}"),
    }
    // Nothing changed, and the conflict was found before anything was embedded.
    assert!(collection.get("B").unwrap().is_none());
    assert_eq!(collection.get("A").unwrap().unwrap().text, DISK);
    assert_eq!(provider.embedded(), embedded);

    let report = collection
        .upload(vec![chunk("B", FOOD), expecting(chunk("A", SHIRT), v)])
        .await
        .unwrap();
    assert_eq!(changes(&report), [Change::Added, Change::Replaced]);
}

#[tokio::test]
async fn expected_version_zero_means_the_chunk_must_be_new() {
    let folder = TestFolder::new("create-only");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;

    let report = collection.upload(vec![expecting(chunk("A", DISK), 0)]).await.unwrap();
    assert_eq!(changes(&report), [Change::Added]);
    let again = collection.upload(vec![expecting(chunk("A", DISK), 0)]).await;
    assert!(matches!(again, Err(Error::VersionConflict { current, .. }) if current == report.chunks[0].version));
}

#[tokio::test]
async fn concurrent_replacements_end_with_the_later_commit() {
    let folder = TestFolder::new("later-wins");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    collection.upload(vec![chunk("A", DISK)]).await.unwrap();

    // Both uploads embed before either commits.
    provider.hold_until(2);
    let (first, second) = tokio::join!(
        collection.upload(vec![chunk("A", FOOD)]),
        collection.upload(vec![chunk("A", SHIRT)]),
    );
    let (first, second) = (first.unwrap(), second.unwrap());
    assert_eq!(changes(&first), [Change::Replaced]);
    assert_eq!(changes(&second), [Change::Replaced]);

    let (v1, v2) = (first.chunks[0].version, second.chunks[0].version);
    assert_ne!(v1, v2);
    let stored = collection.get("A").unwrap().unwrap();
    assert_eq!(stored.version, v1.max(v2));
    assert_eq!(stored.text, if v1 > v2 { FOOD } else { SHIRT });
    // The later commit removed the vector of the earlier one.
    assert_eq!(vectors_in_index(&collection), 1);
}

#[tokio::test]
async fn concurrent_replacements_of_the_same_version_let_exactly_one_win() {
    let folder = TestFolder::new("one-wins");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    let v = collection.upload(vec![chunk("A", DISK)]).await.unwrap().chunks[0].version;

    // Both pass the first check, embed, and only then meet under the write lock.
    provider.hold_until(2);
    let (first, second) = tokio::join!(
        collection.upload(vec![expecting(chunk("A", FOOD), v)]),
        collection.upload(vec![expecting(chunk("A", SHIRT), v)]),
    );
    let (winner, winner_text, loser) = match (first, second) {
        (Ok(report), Err(error)) => (report, FOOD, error),
        (Err(error), Ok(report)) => (report, SHIRT, error),
        other => panic!("exactly one upload must succeed: {other:?}"),
    };
    let new_version = winner.chunks[0].version;
    assert!(matches!(
        loser,
        Error::VersionConflict { expected, current, .. } if expected == v && current == new_version
    ));
    let stored = collection.get("A").unwrap().unwrap();
    assert_eq!((stored.text.as_str(), stored.version), (winner_text, new_version));
    assert_eq!(vectors_in_index(&collection), 1);
}

#[test]
fn a_text_changed_by_another_upload_needs_a_new_vector() {
    let mut chunks = Chunks::new();
    chunks
        .apply(&Op::Put {
            id: 1,
            version: 1,
            chunk_id: "A".into(),
            text_sha256: sha256_hex(DISK),
            text: DISK.into(),
            metadata: Map::new(),
        })
        .unwrap();
    let none = HashMap::new();

    // The upload planned with one text, but the stored text is different now.
    let inputs = [chunk("A", FOOD)];
    let hashes = [sha256_hex(FOOD)];
    let plan = plan_batch(&chunks, &inputs, &hashes, &none).unwrap();
    assert_eq!(plan, Plan::NeedsVectors(vec![0]));

    let vectors = HashMap::from([(hashes[0].clone(), vec![0.0; 4])]);
    let plan = plan_batch(&chunks, &inputs, &hashes, &vectors).unwrap();
    assert_eq!(plan, Plan::Ready(vec![Action::Replace { old_id: 1 }]));

    let inputs = [with_metadata(chunk("A", DISK), json!({ "topic": "linux" }))];
    let hashes = [sha256_hex(DISK)];
    let plan = plan_batch(&chunks, &inputs, &hashes, &none).unwrap();
    assert_eq!(plan, Plan::Ready(vec![Action::UpdateMetadata { id: 1 }]));
}

// --- Restarts and recovery ---

#[tokio::test]
async fn everything_survives_reopening() {
    let folder = TestFolder::new("reopen");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    collection
        .upload(vec![chunk("A", DISK), chunk("B", FOOD), chunk("C", SHIRT)])
        .await
        .unwrap();
    collection
        .upload(vec![with_metadata(chunk("B", FOOD), json!({ "n": 1 })), chunk("C", DISK)])
        .await
        .unwrap();
    assert!(collection.delete("A", None).unwrap());
    let (b, c) = (collection.get("B").unwrap(), collection.get("C").unwrap());
    drop(collection);

    let reopened = open(&folder, &provider).await.unwrap();
    assert!(reopened.get("A").unwrap().is_none());
    assert_eq!(reopened.get("B").unwrap(), b);
    assert_eq!(reopened.get("C").unwrap(), c);
    let d = reopened.upload(vec![chunk("D", FOOD)]).await.unwrap();
    assert!(d.chunks[0].version > c.unwrap().version);
}

#[tokio::test]
async fn an_incomplete_last_line_is_removed() {
    let folder = TestFolder::new("torn");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    collection.upload(vec![chunk("A", DISK)]).await.unwrap();
    drop(collection);

    let log = folder.file(LOG_FILE);
    let complete = fs::read(&log).unwrap();
    let mut torn = complete.clone();
    torn.extend_from_slice(br#"{"kind":"batch","ops":[{"op":"put","id":2"#);
    fs::write(&log, &torn).unwrap();

    let reopened = open(&folder, &provider).await.unwrap();
    assert_eq!(fs::read(&log).unwrap(), complete);
    assert_eq!(reopened.get("A").unwrap().unwrap().text, DISK);
    reopened.upload(vec![chunk("B", FOOD)]).await.unwrap();
    drop(reopened);
    assert_eq!(open(&folder, &provider).await.unwrap().len().unwrap(), 2);
}

#[tokio::test]
async fn a_batch_the_index_never_saved_is_rolled_back() {
    let folder = TestFolder::new("rollback");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    let first = collection.upload(vec![chunk("A", DISK)]).await.unwrap();
    drop(collection);
    let (index, log) = (folder.file(INDEX_FILE), folder.file(LOG_FILE));
    let saved_index = fs::read(&index).unwrap();
    let log_after_first = fs::read(&log).unwrap();

    let collection = open(&folder, &provider).await.unwrap();
    collection
        .upload(vec![chunk("A", FOOD), chunk("B", SHIRT)])
        .await
        .unwrap();
    drop(collection);

    // As if the program stopped after writing the log line, before the index saved.
    fs::write(&index, &saved_index).unwrap();
    let collection = open(&folder, &provider).await.unwrap();

    let a = collection.get("A").unwrap().unwrap();
    assert_eq!((a.text.as_str(), a.version), (DISK, first.chunks[0].version));
    assert!(collection.get("B").unwrap().is_none());
    assert_eq!(fs::read(&log).unwrap(), log_after_first);

    // The collection works normally afterwards.
    collection.upload(vec![chunk("B", SHIRT)]).await.unwrap();
    let hit = &collection.search("cotton shirt", 1).await.unwrap().hits[0];
    assert_eq!(hit.chunk_id, "B");
}

#[tokio::test]
async fn a_larger_disagreement_keeps_the_collection_closed_and_unchanged() {
    let folder = TestFolder::new("disagree");
    let provider = Arc::new(TestProvider::new());
    drop(create(&folder, &provider).await);
    let index = folder.file(INDEX_FILE);
    let empty_index = fs::read(&index).unwrap();

    let collection = open(&folder, &provider).await.unwrap();
    collection.upload(vec![chunk("A", DISK)]).await.unwrap();
    collection.upload(vec![chunk("B", FOOD)]).await.unwrap();
    drop(collection);

    // Two batches are missing from the index. That is not a crash between two steps.
    fs::write(&index, &empty_index).unwrap();
    let log = fs::read(folder.file(LOG_FILE)).unwrap();
    let result = open(&folder, &provider).await;

    assert!(matches!(result, Err(Error::Unavailable(_))));
    assert_eq!(fs::read(folder.file(LOG_FILE)).unwrap(), log);
}

#[tokio::test]
async fn a_damaged_line_keeps_the_collection_closed_and_unchanged() {
    let folder = TestFolder::new("damaged");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    collection.upload(vec![chunk("A", DISK)]).await.unwrap();
    collection.upload(vec![chunk("B", FOOD)]).await.unwrap();
    drop(collection);

    let path = folder.file(LOG_FILE);
    let mut log = fs::read(&path).unwrap();
    log[0] = b'X';
    fs::write(&path, &log).unwrap();

    assert!(matches!(open(&folder, &provider).await, Err(Error::Unavailable(_))));
    assert_eq!(fs::read(&path).unwrap(), log);
}

#[cfg(unix)]
#[tokio::test]
async fn a_failed_index_save_stores_nothing() {
    use std::os::unix::fs::PermissionsExt;

    let folder = TestFolder::new("save-fails");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    collection.upload(vec![chunk("A", DISK)]).await.unwrap();

    // The index file and its folder become read-only. The log stays writable.
    let permissions = |path: &Path, mode| {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap()
    };
    permissions(&folder.file(INDEX_FILE), 0o444);
    permissions(&folder.collection(), 0o555);
    let result = collection.upload(vec![chunk("B", FOOD)]).await;
    permissions(&folder.collection(), 0o755);
    permissions(&folder.file(INDEX_FILE), 0o644);

    assert!(result.is_err());
    assert!(collection.get("B").unwrap().is_none());
    assert_eq!(collection.len().unwrap(), 1);
    // The collection was reloaded from disk and works again.
    collection.upload(vec![chunk("B", FOOD)]).await.unwrap();
    drop(collection);
    assert_eq!(open(&folder, &provider).await.unwrap().len().unwrap(), 2);
}

#[tokio::test]
async fn compaction_keeps_chunks_and_never_reuses_versions() {
    let folder = TestFolder::new("compact");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    collection.upload(vec![chunk("A", DISK), chunk("B", FOOD)]).await.unwrap();
    for text in [SHIRT, FOOD, DISK] {
        collection.upload(vec![chunk("A", text)]).await.unwrap();
    }
    // C holds the highest version, and is then deleted.
    let c = collection.upload(vec![chunk("C", SHIRT)]).await.unwrap().chunks[0].version;
    assert!(collection.delete("C", None).unwrap());
    let (a, b) = (collection.get("A").unwrap(), collection.get("B").unwrap());

    collection.compact().unwrap();
    let log = fs::read_to_string(folder.file(LOG_FILE)).unwrap();
    assert_eq!(log.lines().count(), 1);
    drop(collection);

    let reopened = open(&folder, &provider).await.unwrap();
    assert_eq!(reopened.get("A").unwrap(), a);
    assert_eq!(reopened.get("B").unwrap(), b);
    assert!(reopened.get("C").unwrap().is_none());
    let again = reopened.upload(vec![chunk("C", SHIRT)]).await.unwrap();
    assert!(again.chunks[0].version > c);
}

// --- Model compatibility ---

#[tokio::test]
async fn other_embedding_settings_keep_the_collection_closed() {
    let folder = TestFolder::new("settings");
    let provider = Arc::new(TestProvider::new());
    drop(create(&folder, &provider).await);

    let other_model = Arc::new(TestProvider {
        model: "other-model".into(),
        ..TestProvider::new()
    });
    let other_prefix = Arc::new(TestProvider {
        query_prefix: "query: ".into(),
        ..TestProvider::new()
    });
    for provider in [other_model, other_prefix] {
        assert!(matches!(open(&folder, &provider).await, Err(Error::Unavailable(_))));
    }
    assert!(open(&folder, &provider).await.is_ok());
}

#[tokio::test]
async fn a_model_with_other_vectors_keeps_the_collection_closed_and_unchanged() {
    let folder = TestFolder::new("fingerprint");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    collection.upload(vec![chunk("A", DISK)]).await.unwrap();
    drop(collection);
    let files = |folder: &TestFolder| {
        [LOG_FILE, INDEX_FILE, COLLECTION_FILE].map(|name| fs::read(folder.file(name)).unwrap())
    };
    let before = files(&folder);

    // Same name and settings, slightly different vectors.
    let quantised = Arc::new(TestProvider {
        shift: 0.3,
        ..TestProvider::new()
    });
    match open(&folder, &quantised).await {
        Err(Error::Unavailable(reason)) => assert!(reason.contains("similarity"), "{reason}"),
        Err(other) => panic!("expected unavailable, got {other:?}"),
        Ok(_) => panic!("a different model must not open the collection"),
    }
    assert_eq!(files(&folder), before);
}

#[tokio::test]
async fn an_existing_folder_is_never_overwritten() {
    let folder = TestFolder::new("exists");
    let provider = Arc::new(TestProvider::new());
    let collection = create(&folder, &provider).await;
    collection.upload(vec![chunk("A", DISK)]).await.unwrap();

    let fingerprint = Fingerprint::measure(provider.as_ref()).await.unwrap();
    let again = Collection::create(&folder.collection(), provider.clone(), &fingerprint, 4);
    assert!(matches!(again, Err(Error::InvalidInput(_))));
    assert_eq!(collection.len().unwrap(), 1);
}
