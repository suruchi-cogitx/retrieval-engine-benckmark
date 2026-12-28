//! Endpoint tests, with the mock embedding provider and a real data folder.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use retrieval_core::collection::Fingerprint;
use retrieval_core::config::LlamaServerConfig;
use retrieval_core::embedding::EmbeddingProvider;
use retrieval_core::embedding::llama_server::LlamaServerProvider;
use retrieval_core::embedding::mock::MockEmbeddingProvider;
use tower::ServiceExt;

use super::*;
use crate::collections::lock_data_folder;
use crate::users::add_user;

const DIMENSIONS: usize = 256;

// Texts without shared words, so the mock provider tells them apart.
const DISK: &str = "the disk is almost full";
const SWAP: &str = "swap is memory on a disk";
const SHIRT: &str = "red cotton shirt";

/// The mock provider, except that it refuses any text containing "FAIL",
/// as a real model might refuse a text that is too long.
struct TestProvider(MockEmbeddingProvider);

#[async_trait]
impl EmbeddingProvider for TestProvider {
    fn model(&self) -> &str {
        "test-model"
    }

    fn dimensions(&self) -> usize {
        DIMENSIONS
    }

    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
        if texts.iter().any(|text| text.contains("FAIL")) {
            return Err(Error::Embedding("the model refused a text".into()));
        }
        self.0.embed_documents(texts).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, Error> {
        self.0.embed_query(text).await
    }
}

/// A data folder of its own for each test, deleted when the test ends.
struct TestFolder(PathBuf);

impl TestFolder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("retrieval-server-api-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        Self(path)
    }

    fn collection(&self, user: &str, name: &str) -> PathBuf {
        self.0.join("collections").join(user).join(name)
    }
}

impl Drop for TestFolder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// What `serve` does at startup, with the test provider.
async fn start(data: &Path) -> Arc<AppState> {
    start_with(data, Arc::new(TestProvider(MockEmbeddingProvider::new(DIMENSIONS)))).await
}

async fn start_with(data: &Path, provider: Arc<dyn EmbeddingProvider>) -> Arc<AppState> {
    let users = Users::load(data).unwrap();
    let fingerprint = Fingerprint::measure(provider.as_ref()).await.unwrap();
    let names: Vec<&str> = users.list().iter().map(|u| u.name.as_str()).collect();
    let registry = Registry::open(&data.join("collections"), &names, provider.clone(), fingerprint, 0.99, 4);
    Arc::new(AppState::new(users, registry, provider))
}

/// Two users, alice and bob, and a started server.
struct Setup {
    folder: TestFolder,
    alice: String,
    bob: String,
    state: Arc<AppState>,
}

async fn setup(name: &str) -> Setup {
    let folder = TestFolder::new(name);
    let (alice, _) = add_user(&folder.0, "alice").unwrap();
    let (bob, _) = add_user(&folder.0, "bob").unwrap();
    let state = start(&folder.0).await;
    Setup { folder, alice, bob, state }
}

impl Setup {
    /// Stops the server and starts a new one on the same folder.
    async fn restart(&mut self) {
        self.state = start(&self.folder.0).await;
    }
}

/// Sends one request and returns the status and the JSON reply (`Null` if the
/// reply is not JSON).
async fn call(state: &Arc<AppState>, method: &str, path: &str, key: Option<&str>, body: Option<Value>) -> (StatusCode, Value) {
    let mut request = Request::builder().method(method).uri(path);
    if let Some(key) = key {
        request = request.header(header::AUTHORIZATION, format!("Bearer {key}"));
    }
    let body = match body {
        Some(body) => {
            request = request.header(header::CONTENT_TYPE, "application/json");
            Body::from(body.to_string())
        }
        None => Body::empty(),
    };
    let response = router(state.clone()).oneshot(request.body(body).unwrap()).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

async fn create(state: &Arc<AppState>, key: &str, name: &str) -> (StatusCode, Value) {
    call(state, "POST", "/collections", Some(key), Some(json!({ "name": name }))).await
}

async fn upload_json(state: &Arc<AppState>, key: &str, name: &str, chunks: Value) -> (StatusCode, Value) {
    let path = format!("/collections/{name}/chunks");
    call(state, "POST", &path, Some(key), Some(json!({ "chunks": chunks }))).await
}

async fn search_json(state: &Arc<AppState>, key: &str, name: &str, question: &str, top_k: usize) -> (StatusCode, Value) {
    let path = format!("/collections/{name}/search");
    call(state, "POST", &path, Some(key), Some(json!({ "question": question, "top_k": top_k }))).await
}

/// The three test chunks, with metadata.
fn three_chunks() -> Value {
    json!([
        { "chunk_id": "DISK", "text": DISK, "metadata": { "source": "disk.md", "page": 1 } },
        { "chunk_id": "SWAP", "text": SWAP, "metadata": { "source": "swap.md" } },
        { "chunk_id": "SHIRT", "text": SHIRT },
    ])
}

fn ids(reply: &Value) -> Vec<String> {
    reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["chunk_id"].as_str().unwrap().to_owned())
        .collect()
}

/// Every file of a folder with its bytes, to show nothing was changed.
fn snapshot(folder: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fs::read_dir(folder)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect()
}

#[tokio::test]
async fn create_upload_and_search() {
    let s = setup("workflow").await;
    let (status, reply) = create(&s.state, &s.alice, "docs").await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    assert_eq!(reply["chunks"], 0);

    let (status, reply) = upload_json(&s.state, &s.alice, "docs", three_chunks()).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["embedded"], 3);
    assert_eq!(ids(&reply), ["DISK", "SWAP", "SHIRT"]);
    for result in reply["results"].as_array().unwrap() {
        assert_eq!(result["change"], "added");
    }
    for timing in ["embedding_ms", "commit_ms", "total_ms"] {
        assert!(reply[timing].is_number(), "{timing}");
    }
    assert_eq!(reply["collection_chunks"], 3);

    let (status, reply) = search_json(&s.state, &s.alice, "docs", "disk almost full", 2).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(ids(&reply), ["DISK", "SWAP"]);
    let best = &reply["results"][0];
    assert_eq!(best["text"], DISK);
    assert_eq!(best["metadata"], json!({ "source": "disk.md", "page": 1 }));
    assert!(best["score"].as_f64().unwrap() > reply["results"][1]["score"].as_f64().unwrap());
    for timing in ["embedding_ms", "search_ms", "total_ms"] {
        assert!(reply[timing].is_number(), "{timing}");
    }
    assert_eq!(reply["collection_chunks"], 3);
    // A chunk without metadata gets an empty object.
    let (_, reply) = search_json(&s.state, &s.alice, "docs", "red cotton shirt", 1).await;
    assert_eq!(reply["results"][0]["metadata"], json!({}));

    let (status, reply) = call(&s.state, "GET", "/collections", Some(&s.alice), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply, json!({ "collections": [{ "name": "docs", "status": "ready", "chunks": 3 }] }));
}

#[tokio::test]
async fn every_endpoint_needs_a_valid_key() {
    let s = setup("keys").await;
    create(&s.state, &s.alice, "docs").await;
    let upload = json!({ "chunks": three_chunks() });
    let question = json!({ "question": "disk" });
    let requests = [
        ("GET", "/collections", None),
        ("POST", "/collections", Some(json!({ "name": "other" }))),
        ("POST", "/collections/docs/chunks", Some(upload)),
        ("POST", "/collections/docs/search", Some(question)),
        ("POST", "/embeddings", Some(json!({ "input_type": "query", "inputs": ["disk"] }))),
        ("POST", "/embeddings/chunks", Some(three_chunks())),
    ];
    let hash = crate::users::sha256_hex(&s.alice);
    for (method, path, body) in requests {
        for key in [None, Some("rk_wrong"), Some(hash.as_str())] {
            let (status, reply) = call(&s.state, method, path, key, body.clone()).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path} with {key:?}");
            assert_eq!(reply["error"], "missing or wrong API key");
        }
    }
    // Nothing was created or uploaded.
    let (_, reply) = call(&s.state, "GET", "/collections", Some(&s.alice), None).await;
    assert_eq!(reply["collections"], json!([{ "name": "docs", "status": "ready", "chunks": 0 }]));
}

#[tokio::test]
async fn users_never_see_each_others_collections() {
    let s = setup("isolation").await;
    create(&s.state, &s.alice, "docs").await;
    upload_json(&s.state, &s.alice, "docs", three_chunks()).await;

    // Bob gets the same answer as for a collection that does not exist.
    let (status, reply) = search_json(&s.state, &s.bob, "docs", "disk", 3).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(reply["error"], "no collection with this name");
    let chunk = json!([{ "chunk_id": "DISK", "text": "bob overwrites this" }]);
    let (status, _) = upload_json(&s.state, &s.bob, "docs", chunk).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (_, reply) = call(&s.state, "GET", "/collections", Some(&s.bob), None).await;
    assert_eq!(reply, json!({ "collections": [] }));

    // Bob can use the same name for a collection of his own.
    let (status, _) = create(&s.state, &s.bob, "docs").await;
    assert_eq!(status, StatusCode::CREATED);
    let chunk = json!([{ "chunk_id": "BOB", "text": "disk notes from bob" }]);
    upload_json(&s.state, &s.bob, "docs", chunk).await;

    let (_, reply) = search_json(&s.state, &s.bob, "docs", "disk", 10).await;
    assert_eq!(ids(&reply), ["BOB"]);
    let (_, reply) = search_json(&s.state, &s.alice, "docs", "disk", 10).await;
    assert_eq!(ids(&reply).len(), 3);
    assert!(!ids(&reply).contains(&"BOB".to_owned()));

    assert!(s.folder.collection("alice", "docs").is_dir());
    assert!(s.folder.collection("bob", "docs").is_dir());
}

#[tokio::test]
async fn failed_upload_stores_nothing() {
    let mut s = setup("atomic").await;
    create(&s.state, &s.alice, "docs").await;
    // More than one embedding batch (16), so the first batch is embedded
    // before the second one fails.
    let chunks: Vec<Value> = (0..20)
        .map(|i| {
            let text = if i == 18 { "FAIL here".to_owned() } else { format!("word{i} text{i}") };
            json!({ "chunk_id": format!("C{i}"), "text": text })
        })
        .collect();
    let (status, reply) = upload_json(&s.state, &s.alice, "docs", json!(chunks)).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{reply}");
    assert!(reply["error"].as_str().unwrap().contains("nothing was stored"));

    let (_, reply) = search_json(&s.state, &s.alice, "docs", "word1 text1", 5).await;
    assert_eq!(ids(&reply), Vec::<String>::new());
    s.restart().await;
    let (_, reply) = call(&s.state, "GET", "/collections", Some(&s.alice), None).await;
    assert_eq!(reply["collections"][0]["chunks"], 0);

    // The collection still works.
    let (status, _) = upload_json(&s.state, &s.alice, "docs", three_chunks()).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn changed_metadata_alone_is_not_embedded_again() {
    let s = setup("metadata").await;
    create(&s.state, &s.alice, "docs").await;
    upload_json(&s.state, &s.alice, "docs", three_chunks()).await;

    let same = json!([{ "chunk_id": "DISK", "text": DISK, "metadata": { "source": "disk.md", "page": 1 } }]);
    let (_, reply) = upload_json(&s.state, &s.alice, "docs", same).await;
    assert_eq!(reply["results"][0]["change"], "unchanged");
    assert_eq!(reply["embedded"], 0);

    let new_metadata = json!([{ "chunk_id": "DISK", "text": DISK, "metadata": { "source": "disk-v2.md" } }]);
    let (_, reply) = upload_json(&s.state, &s.alice, "docs", new_metadata).await;
    assert_eq!(reply["results"][0]["change"], "metadata_updated");
    assert_eq!(reply["embedded"], 0);
    let (_, reply) = search_json(&s.state, &s.alice, "docs", "disk almost full", 1).await;
    assert_eq!(reply["results"][0]["metadata"], json!({ "source": "disk-v2.md" }));

    let new_text = json!([{ "chunk_id": "DISK", "text": "a brand new kernel text" }]);
    let (_, reply) = upload_json(&s.state, &s.alice, "docs", new_text).await;
    assert_eq!(reply["results"][0]["change"], "replaced");
    assert_eq!(reply["embedded"], 1);
    let (_, reply) = search_json(&s.state, &s.alice, "docs", "brand new kernel", 1).await;
    assert_eq!(reply["results"][0]["text"], "a brand new kernel text");
    // The old vector is gone, not just hidden.
    let (_, reply) = search_json(&s.state, &s.alice, "docs", "disk almost full", 10).await;
    assert_eq!(ids(&reply).len(), 3);
}

#[tokio::test]
async fn data_survives_a_restart() {
    let mut s = setup("restart").await;
    create(&s.state, &s.alice, "docs").await;
    upload_json(&s.state, &s.alice, "docs", three_chunks()).await;
    let (_, before) = search_json(&s.state, &s.alice, "docs", "disk almost full", 3).await;

    s.restart().await;
    let (status, after) = search_json(&s.state, &s.alice, "docs", "disk almost full", 3).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(after["results"], before["results"]);
    let (_, reply) = call(&s.state, "GET", "/health", None, None).await;
    assert_eq!(reply["collections"], 1);
    // Creating it again is refused: it really exists.
    let (status, _) = create(&s.state, &s.alice, "docs").await;
    assert_eq!(status, StatusCode::CONFLICT);
}

#[tokio::test]
async fn broken_collections_do_not_stop_the_others() {
    let mut s = setup("broken").await;
    for name in ["good", "corrupt", "othermodel"] {
        create(&s.state, &s.alice, name).await;
        upload_json(&s.state, &s.alice, name, three_chunks()).await;
    }
    // One has a damaged collection.json, the other claims another model.
    let corrupt = s.folder.collection("alice", "corrupt");
    fs::write(corrupt.join("collection.json"), "not json").unwrap();
    let other = s.folder.collection("alice", "othermodel");
    let mut info: Value = serde_json::from_slice(&fs::read(other.join("collection.json")).unwrap()).unwrap();
    info["embedding"]["model"] = json!("another-model");
    fs::write(other.join("collection.json"), serde_json::to_vec(&info).unwrap()).unwrap();
    let before = (snapshot(&corrupt), snapshot(&other));

    s.restart().await;
    let (_, health) = call(&s.state, "GET", "/health", None, None).await;
    assert_eq!(health["collections"], 1);
    assert_eq!(health["unavailable_collections"], 2);

    let (_, reply) = call(&s.state, "GET", "/collections", Some(&s.alice), None).await;
    assert_eq!(
        reply["collections"],
        json!([
            { "name": "corrupt", "status": "unavailable" },
            { "name": "good", "status": "ready", "chunks": 3 },
            { "name": "othermodel", "status": "unavailable" },
        ])
    );
    for name in ["corrupt", "othermodel"] {
        let (status, _) = search_json(&s.state, &s.alice, name, "disk", 3).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let (status, _) = upload_json(&s.state, &s.alice, name, three_chunks()).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        // Not replaced by a new, empty collection.
        let (status, _) = create(&s.state, &s.alice, name).await;
        assert_eq!(status, StatusCode::CONFLICT);
    }
    let (status, reply) = search_json(&s.state, &s.alice, "good", "disk almost full", 1).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ids(&reply), ["DISK"]);

    // Their files were left exactly as they were.
    assert_eq!((snapshot(&corrupt), snapshot(&other)), before);
}

#[tokio::test]
async fn only_one_upload_runs_at_a_time() {
    let s = setup("busy").await;
    create(&s.state, &s.alice, "docs").await;
    // As if another user's upload were running.
    let running = s.state.uploads.try_acquire().unwrap();
    let (status, reply) = upload_json(&s.state, &s.alice, "docs", three_chunks()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(reply["error"], "another upload is running; try again shortly");
    // Searches are not blocked by uploads.
    let (status, _) = search_json(&s.state, &s.alice, "docs", "disk", 3).await;
    assert_eq!(status, StatusCode::OK);

    drop(running);
    let (status, _) = upload_json(&s.state, &s.alice, "docs", three_chunks()).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn too_many_searches_at_once_are_refused() {
    let s = setup("searches").await;
    create(&s.state, &s.alice, "docs").await;
    upload_json(&s.state, &s.alice, "docs", three_chunks()).await;
    let _running = s.state.searches.try_acquire_many(MAX_SEARCHES_AT_ONCE as u32).unwrap();
    let (status, _) = search_json(&s.state, &s.alice, "docs", "disk", 3).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn bad_requests_are_refused() {
    let s = setup("bad").await;
    let key = s.alice.as_str();
    for name in ["", "Docs", "a/b", "..", "with space"] {
        let (status, _) = create(&s.state, key, name).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{name:?}");
    }
    create(&s.state, key, "docs").await;
    let (status, _) = create(&s.state, key, "docs").await;
    assert_eq!(status, StatusCode::CONFLICT);

    let too_many: Vec<Value> = (0..=MAX_CHUNKS_PER_UPLOAD)
        .map(|i| json!({ "chunk_id": format!("C{i}"), "text": "some text" }))
        .collect();
    let long_text = "a ".repeat(MAX_TEXT_CHARS);
    for chunks in [
        json!([]),
        json!(too_many),
        json!([{ "chunk_id": "A", "text": "one" }, { "chunk_id": "A", "text": "two" }]),
        json!([{ "chunk_id": "A", "text": "   " }]),
        json!([{ "chunk_id": "", "text": "text" }]),
        json!([{ "chunk_id": "A", "text": long_text }]),
    ] {
        let (status, reply) = upload_json(&s.state, key, "docs", chunks).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    }
    // Unknown fields and wrong types: the JSON is valid but does not fit.
    for chunks in [
        json!([{ "chunk_id": "A", "text": "x", "expected_version": 1 }]),
        json!([{ "chunk_id": "A", "text": "x", "metadata": "not an object" }]),
    ] {
        let (status, _) = upload_json(&s.state, key, "docs", chunks).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
    // Nothing above was stored.
    let (_, reply) = call(&s.state, "GET", "/collections", Some(key), None).await;
    assert_eq!(reply["collections"][0]["chunks"], 0);

    let too_long = "a".repeat(MAX_QUESTION_CHARS + 1);
    for (question, top_k) in [("   ", 3), (too_long.as_str(), 3), ("disk", 0), ("disk", MAX_TOP_K + 1)] {
        let (status, _) = search_json(&s.state, key, "docs", question, top_k).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{question:?} {top_k}");
    }
    for name in ["missing", "Docs", "..%2Fbob"] {
        let (status, _) = search_json(&s.state, key, name, "disk", 3).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{name}");
    }
}

#[tokio::test]
async fn empty_collection_finds_nothing() {
    let s = setup("empty").await;
    create(&s.state, &s.alice, "docs").await;
    let (status, reply) = search_json(&s.state, &s.alice, "docs", "disk", 3).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["results"], json!([]));
}

#[tokio::test]
async fn collections_per_user_are_limited() {
    let s = setup("limit").await;
    for i in 0..MAX_COLLECTIONS_PER_USER {
        let (status, _) = create(&s.state, &s.alice, &format!("c{i}")).await;
        assert_eq!(status, StatusCode::CREATED);
    }
    let (status, _) = create(&s.state, &s.alice, "one-more").await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    // Other users have their own limit.
    let (status, _) = create(&s.state, &s.bob, "c0").await;
    assert_eq!(status, StatusCode::CREATED);
}

#[tokio::test]
async fn health_and_page_need_no_key() {
    let s = setup("public").await;
    let (status, reply) = call(&s.state, "GET", "/health", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply, json!({ "status": "ok", "collections": 0, "unavailable_collections": 0 }));

    let request = Request::get("/").body(Body::empty()).unwrap();
    let response = router(s.state.clone()).oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers()[header::CONTENT_TYPE].to_str().unwrap().starts_with("text/html"));
}

#[tokio::test]
async fn sample_file_downloads_and_uploads() {
    let s = setup("sample").await;
    let request = Request::get("/sample-chunks.json").body(Body::empty()).unwrap();
    let response = router(s.state.clone()).oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers()[header::CONTENT_DISPOSITION].to_str().unwrap().contains("attachment"));
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let sample: Vec<Map<String, Value>> = serde_json::from_slice(&bytes).unwrap();

    // Converted as the page does: chunk_id and text, everything else is metadata.
    let chunks: Vec<Value> = sample
        .into_iter()
        .map(|mut chunk| {
            let chunk_id = chunk.remove("chunk_id").unwrap();
            let text = chunk.remove("text").unwrap();
            json!({ "chunk_id": chunk_id, "text": text, "metadata": chunk })
        })
        .collect();
    create(&s.state, &s.alice, "sample").await;
    let (status, reply) = upload_json(&s.state, &s.alice, "sample", json!(chunks)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["embedded"], 6);
    assert_eq!(reply["collection_chunks"], 6);
}

async fn embeddings_json(state: &Arc<AppState>, key: &str, input_type: &str, inputs: Value) -> (StatusCode, Value) {
    let body = json!({ "input_type": input_type, "inputs": inputs });
    call(state, "POST", "/embeddings", Some(key), Some(body)).await
}

// The same prefixes as in config/server.toml.
const DOCUMENT_PREFIX: &str = "title: none | text: ";
const QUERY_PREFIX: &str = "task: search result | query: ";
const LLAMA_DIMENSIONS: usize = 8;

/// The texts of each embedding request that the fake llama-server received.
type Received = Arc<Mutex<Vec<Vec<String>>>>;

/// The fake llama-server's vector for a text: texts of different lengths
/// (up to 8 apart) get different vectors.
fn fake_vector(text: &str) -> Vec<f32> {
    let mut vector = vec![0.0; LLAMA_DIMENSIONS];
    vector[text.len() % LLAMA_DIMENSIONS] = 1.0;
    vector
}

/// Starts a fake llama-server on a free port and returns its address. It lists
/// its vectors in reverse, and misbehaves for texts with certain words.
async fn fake_llama_server(received: Received) -> String {
    let models = || async { Json(json!({ "data": [{ "id": "/models/test-gemma.gguf" }] })) };
    let embed_texts = move |Json(body): Json<Value>| async move {
        let texts: Vec<String> = serde_json::from_value(body["input"].clone()).unwrap();
        received.lock().unwrap().push(texts.clone());
        if texts.iter().any(|text| text.contains("TOO LONG")) {
            return (StatusCode::BAD_REQUEST, "input is too large").into_response();
        }
        let data: Vec<Value> = texts
            .iter()
            .enumerate()
            .rev()
            .map(|(index, text)| {
                let mut vector = fake_vector(text);
                if text.contains("WRONG LENGTH") {
                    vector = vec![1.0; LLAMA_DIMENSIONS];
                }
                if text.contains("WRONG DIMENSIONS") {
                    vector = vec![1.0];
                }
                json!({ "index": index, "embedding": vector })
            })
            .collect();
        Json(json!({ "data": data })).into_response()
    };
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/embeddings", post(embed_texts));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

/// A server that uses the real llama-server provider, connected to the fake one.
async fn setup_with_llama_server(name: &str) -> (Setup, Received) {
    let received = Received::default();
    let config = LlamaServerConfig {
        url: fake_llama_server(received.clone()).await,
        dimensions: LLAMA_DIMENSIONS,
        document_prefix: DOCUMENT_PREFIX.into(),
        query_prefix: QUERY_PREFIX.into(),
    };
    let provider = LlamaServerProvider::connect(config).await.unwrap();
    let mut s = setup(name).await;
    s.state = start_with(&s.folder.0, Arc::new(provider)).await;
    // Forget the fingerprint sentences that were embedded at startup.
    received.lock().unwrap().clear();
    (s, received)
}

#[tokio::test]
async fn documents_get_the_document_prefix_and_keep_their_order() {
    let (s, received) = setup_with_llama_server("embed-documents").await;
    // A single document.
    let (status, reply) = embeddings_json(&s.state, &s.alice, "document", json!(["a"])).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let expected = |text: &str| fake_vector(&format!("{DOCUMENT_PREFIX}{text}"));
    assert_eq!(
        reply,
        json!({
            "input_type": "document",
            "model": "test-gemma.gguf",
            "dimensions": LLAMA_DIMENSIONS,
            "embeddings": [expected("a")],
        })
    );

    // Several documents go to the model as one batch.
    let (status, reply) = embeddings_json(&s.state, &s.alice, "document", json!(["a", "bb", "ccc"])).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["embeddings"], json!([expected("a"), expected("bb"), expected("ccc")]));
    let with_prefix = |text: &str| format!("{DOCUMENT_PREFIX}{text}");
    assert_eq!(
        *received.lock().unwrap(),
        [vec![with_prefix("a")], vec![with_prefix("a"), with_prefix("bb"), with_prefix("ccc")]]
    );
}

#[tokio::test]
async fn queries_get_the_query_prefix_and_keep_their_order() {
    let (s, received) = setup_with_llama_server("embed-queries").await;
    let expected = |text: &str| fake_vector(&format!("{QUERY_PREFIX}{text}"));
    let (status, reply) = embeddings_json(&s.state, &s.alice, "query", json!(["a"])).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["input_type"], "query");
    assert_eq!(reply["dimensions"], LLAMA_DIMENSIONS);
    assert_eq!(reply["embeddings"], json!([expected("a")]));

    let (status, reply) = embeddings_json(&s.state, &s.alice, "query", json!(["bb", "ccc"])).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["embeddings"], json!([expected("bb"), expected("ccc")]));
    let with_prefix = |text: &str| vec![format!("{QUERY_PREFIX}{text}")];
    assert_eq!(
        *received.lock().unwrap(),
        [with_prefix("a"), with_prefix("bb"), with_prefix("ccc")]
    );
}

#[tokio::test]
async fn unusable_vectors_and_refused_texts_are_errors() {
    let (s, _) = setup_with_llama_server("embed-broken").await;
    for input_type in ["document", "query"] {
        for text in ["WRONG LENGTH", "WRONG DIMENSIONS", "TOO LONG"] {
            let (status, reply) = embeddings_json(&s.state, &s.alice, input_type, json!(["fine", text])).await;
            assert_eq!(status, StatusCode::BAD_GATEWAY, "{input_type} {text}: {reply}");
            assert!(reply["error"].as_str().unwrap().contains("embedding failed"), "{reply}");
            assert!(reply.get("embeddings").is_none());
        }
    }
}

#[tokio::test]
async fn bad_embedding_requests_are_refused() {
    let (s, received) = setup_with_llama_server("embed-bad").await;
    let too_many = vec!["text"; MAX_EMBEDDING_INPUTS + 1];
    for input_type in ["document", "query"] {
        for inputs in [json!([]), json!([""]), json!(["fine", "  \n"]), json!(too_many)] {
            let (status, reply) = embeddings_json(&s.state, &s.alice, input_type, inputs).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{input_type}: {reply}");
        }
    }
    for (input_type, max_chars) in [("document", MAX_TEXT_CHARS), ("query", MAX_QUESTION_CHARS)] {
        let too_long = "a".repeat(max_chars + 1);
        let (status, _) = embeddings_json(&s.state, &s.alice, input_type, json!([too_long])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{input_type}");
    }
    for body in [
        json!({ "input_type": "image", "inputs": ["text"] }),
        json!({ "inputs": ["text"] }),
        json!({ "input_type": "query", "inputs": "text" }),
        json!({ "input_type": "query", "inputs": ["text"], "model": "other" }),
    ] {
        let (status, reply) = call(&s.state, "POST", "/embeddings", Some(&s.alice), Some(body)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    }
    // None of these reached the model.
    assert!(received.lock().unwrap().is_empty());

    // The largest allowed requests are accepted.
    let largest = json!(vec!["text"; MAX_EMBEDDING_INPUTS]);
    let (status, reply) = embeddings_json(&s.state, &s.alice, "document", largest).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["embeddings"].as_array().unwrap().len(), MAX_EMBEDDING_INPUTS);
    for (input_type, max_chars) in [("document", MAX_TEXT_CHARS), ("query", MAX_QUESTION_CHARS)] {
        let longest = "a".repeat(max_chars);
        let (status, _) = embeddings_json(&s.state, &s.alice, input_type, json!([longest])).await;
        assert_eq!(status, StatusCode::OK, "{input_type}");
    }
}

#[tokio::test]
async fn embeddings_share_the_limits_of_uploads_and_searches() {
    let s = setup("embed-busy").await;
    let uploading = s.state.uploads.try_acquire().unwrap();
    let (status, _) = embeddings_json(&s.state, &s.alice, "document", json!([DISK])).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let (status, _) = embeddings_json(&s.state, &s.alice, "query", json!([DISK])).await;
    assert_eq!(status, StatusCode::OK);
    drop(uploading);

    let _searching = s.state.searches.try_acquire_many(MAX_SEARCHES_AT_ONCE as u32).unwrap();
    let (status, _) = embeddings_json(&s.state, &s.alice, "query", json!([DISK])).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    // Works again, so the refused and finished requests gave their places back.
    let (status, _) = embeddings_json(&s.state, &s.alice, "document", json!([DISK])).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn embeddings_change_no_collection() {
    let s = setup("embed-stateless").await;
    // Works without any collection, and creates none.
    let (status, _) = embeddings_json(&s.state, &s.bob, "document", json!([DISK])).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!s.folder.0.join("collections").join("bob").exists());

    create(&s.state, &s.alice, "docs").await;
    upload_json(&s.state, &s.alice, "docs", three_chunks()).await;
    let folder = s.folder.collection("alice", "docs");
    let before = snapshot(&folder);
    let (_, listed_before) = call(&s.state, "GET", "/collections", Some(&s.alice), None).await;

    for input_type in ["document", "query"] {
        let (status, _) = embeddings_json(&s.state, &s.alice, input_type, json!([DISK, "a new text"])).await;
        assert_eq!(status, StatusCode::OK);
    }
    assert_eq!(snapshot(&folder), before);
    let (_, listed) = call(&s.state, "GET", "/collections", Some(&s.alice), None).await;
    assert_eq!(listed, listed_before);
}

async fn embed_chunks_json(state: &Arc<AppState>, key: &str, chunks: Value) -> (StatusCode, Value) {
    call(state, "POST", "/embeddings/chunks", Some(key), Some(chunks)).await
}

#[tokio::test]
async fn chunks_get_their_own_vectors_across_batches() {
    let (s, received) = setup_with_llama_server("embed-chunks").await;
    // More than one batch of 16. Neighbouring texts differ in length, so a
    // vector given to the wrong chunk would be noticed.
    let text = |i: usize| "a".repeat(i + 1);
    let chunks: Vec<Value> = (0..20)
        .map(|i| json!({ "chunk_id": format!("C{i}"), "text": text(i), "source": "ignored.md" }))
        .collect();
    let (status, reply) = embed_chunks_json(&s.state, &s.alice, json!(chunks)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let expected: Vec<Value> = (0..20)
        .map(|i| {
            let vector = fake_vector(&format!("{DOCUMENT_PREFIX}{}", text(i)));
            json!({ "chunk_id": format!("C{i}"), "embedding": vector })
        })
        .collect();
    assert_eq!(
        reply,
        json!({ "model": "test-gemma.gguf", "dimensions": LLAMA_DIMENSIONS, "results": expected })
    );
    // Only the prefix and the text were sent, in batches of 16 and 4.
    let sent = received.lock().unwrap().clone();
    assert_eq!(sent.iter().map(Vec::len).collect::<Vec<_>>(), [16, 4]);
    let texts: Vec<String> = (0..20).map(|i| format!("{DOCUMENT_PREFIX}{}", text(i))).collect();
    assert_eq!(sent.concat(), texts);
}

#[tokio::test]
async fn a_chunk_file_can_be_embedded_as_it_is() {
    let s = setup("embed-file").await;
    let sample: Value = serde_json::from_str(SAMPLE).unwrap();
    let (status, reply) = embed_chunks_json(&s.state, &s.alice, sample.clone()).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let expected: Vec<&str> = sample
        .as_array()
        .unwrap()
        .iter()
        .map(|chunk| chunk["chunk_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids(&reply), expected);
}

#[tokio::test]
async fn bad_chunk_embedding_requests_are_refused() {
    let (s, received) = setup_with_llama_server("embed-chunks-bad").await;
    let many = |count: usize| -> Value {
        (0..count).map(|i| json!({ "chunk_id": format!("C{i}"), "text": "text" })).collect()
    };
    for chunks in [
        json!([]),
        many(MAX_CHUNKS_PER_UPLOAD + 1),
        json!([{ "chunk_id": "A", "text": "one" }, { "chunk_id": "A", "text": "two" }]),
        json!([{ "chunk_id": " ", "text": "text" }]),
        json!([{ "chunk_id": "A", "text": "  \n" }]),
        json!([{ "chunk_id": "A", "text": "a".repeat(MAX_TEXT_CHARS + 1) }]),
    ] {
        let (status, reply) = embed_chunks_json(&s.state, &s.alice, chunks).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    }
    for chunks in [
        json!([{ "text": "no ID" }]),
        json!([{ "chunk_id": "A" }]),
        json!({ "chunks": [{ "chunk_id": "A", "text": "text" }] }),
    ] {
        let (status, reply) = embed_chunks_json(&s.state, &s.alice, chunks).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    }
    // None of these reached the model.
    assert!(received.lock().unwrap().is_empty());

    let (status, reply) = embed_chunks_json(&s.state, &s.alice, many(MAX_CHUNKS_PER_UPLOAD)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(ids(&reply).len(), MAX_CHUNKS_PER_UPLOAD);

    // A failure in the second batch fails the whole request.
    let mut chunks = many(20);
    chunks[18]["text"] = json!("TOO LONG");
    let (status, reply) = embed_chunks_json(&s.state, &s.alice, chunks).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{reply}");
    assert!(reply.get("results").is_none());
}

#[tokio::test]
async fn chunk_embeddings_store_nothing_and_share_the_upload_limit() {
    let s = setup("embed-chunks-stateless").await;
    let (status, _) = embed_chunks_json(&s.state, &s.bob, three_chunks()).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!s.folder.0.join("collections").join("bob").exists());

    create(&s.state, &s.alice, "docs").await;
    upload_json(&s.state, &s.alice, "docs", three_chunks()).await;
    let folder = s.folder.collection("alice", "docs");
    let before = snapshot(&folder);
    // The same chunk ID with another text would change the collection in an upload.
    let changed = json!([{ "chunk_id": "DISK", "text": "a new text" }]);
    let (status, _) = embed_chunks_json(&s.state, &s.alice, changed).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(snapshot(&folder), before);

    let uploading = s.state.uploads.try_acquire().unwrap();
    let (status, _) = embed_chunks_json(&s.state, &s.alice, three_chunks()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    drop(uploading);
    let (status, _) = embed_chunks_json(&s.state, &s.alice, three_chunks()).await;
    assert_eq!(status, StatusCode::OK);
}

#[test]
fn a_second_server_cannot_use_the_same_folder() {
    let folder = TestFolder::new("lock");
    crate::users::create_data_folder(&folder.0).unwrap();
    let first = lock_data_folder(&folder.0).unwrap();
    let error = lock_data_folder(&folder.0).unwrap_err().to_string();
    assert!(error.contains("already using"), "{error}");
    // Released when the first server stops.
    drop(first);
    assert!(lock_data_folder(&folder.0).is_ok());
}
