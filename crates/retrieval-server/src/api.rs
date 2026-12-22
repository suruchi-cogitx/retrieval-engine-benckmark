//! The HTTP endpoints: what each one accepts, checks and returns.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use retrieval_core::models::Chunk;
use retrieval_core::pipeline::RetrievalPipeline;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Semaphore;

const MAX_QUESTION_CHARS: usize = 500;
const MAX_TOP_K: usize = 20;
const DEFAULT_TOP_K: usize = 10;
const MAX_SEARCHES_AT_ONCE: usize = 4;
const SEARCH_TIMEOUT: Duration = Duration::from_secs(10);

/// The search page, built into the program so no extra file needs to be deployed.
const PAGE: &str = include_str!("page.html");

/// Everything the endpoints share. Created once at startup.
pub struct AppState {
    pipeline: RetrievalPipeline,
    /// Chunks by ID, so each result can show its text.
    chunks: HashMap<String, Chunk>,
    api_key: String,
    /// Each running search holds one permit. When none are left, the server is busy.
    searches: Semaphore,
}

impl AppState {
    pub fn new(pipeline: RetrievalPipeline, chunks: Vec<Chunk>, api_key: String) -> Self {
        Self {
            pipeline,
            chunks: chunks
                .into_iter()
                .map(|chunk| (chunk.chunk_id.clone(), chunk))
                .collect(),
            api_key,
            searches: Semaphore::new(MAX_SEARCHES_AT_ONCE),
        }
    }
}

/// Connects each address to the function that answers it.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(page))
        .route("/health", get(health))
        .route("/search", post(search))
        .with_state(state)
}

/// The page needs no key: it asks for one, and sends it with each search.
async fn page() -> Html<&'static str> {
    Html(PAGE)
}

/// Answers as long as the server is running. It needs no key.
async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({ "status": "ok", "indexed_chunks": state.pipeline.indexed_chunks() }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchRequest {
    question: String,
    top_k: Option<usize>,
}

#[derive(Serialize)]
struct SearchReply {
    /// Best first.
    results: Vec<SearchResult>,
    embedding_ms: f64,
    search_ms: f64,
}

#[derive(Serialize)]
struct SearchResult {
    chunk_id: String,
    score: f32,
    filename: String,
    text: String,
}

/// The body is taken as a `Result`, so a broken request gets our own error reply.
async fn search(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<SearchRequest>, JsonRejection>,
) -> Result<Json<SearchReply>, ApiError> {
    // The key comes first, so callers without it learn nothing else.
    check_key(&headers, &state.api_key)?;
    let Json(request) = body.map_err(|rejection| ApiError::BadRequest(rejection.body_text()))?;

    let question = request.question.trim();
    if question.is_empty() {
        return Err(ApiError::BadRequest("the question is empty".into()));
    }
    if question.chars().count() > MAX_QUESTION_CHARS {
        return Err(ApiError::BadRequest(format!(
            "the question has more than {MAX_QUESTION_CHARS} characters"
        )));
    }
    let top_k = request.top_k.unwrap_or(DEFAULT_TOP_K);
    if !(1..=MAX_TOP_K).contains(&top_k) {
        return Err(ApiError::BadRequest(format!(
            "top_k must be between 1 and {MAX_TOP_K}"
        )));
    }

    // Held until this function ends, which frees the place for the next search.
    let _permit = state.searches.try_acquire().map_err(|_| ApiError::Busy)?;
    let response = tokio::time::timeout(SEARCH_TIMEOUT, state.pipeline.search(question, top_k))
        .await
        .map_err(|_| ApiError::Timeout)?
        .map_err(|error| ApiError::internal(error.into()))?;

    let mut results = Vec::with_capacity(response.hits.len());
    for hit in response.hits {
        let chunk = state.chunks.get(&hit.chunk_id).ok_or_else(|| {
            ApiError::internal(anyhow::anyhow!(
                "chunk {} is in the index but not in the chunk file",
                hit.chunk_id
            ))
        })?;
        results.push(SearchResult {
            chunk_id: hit.chunk_id,
            score: hit.score,
            filename: chunk.filename.clone(),
            text: chunk.text.clone(),
        });
    }
    Ok(Json(SearchReply {
        results,
        embedding_ms: response.embedding_time.as_secs_f64() * 1000.0,
        search_ms: response.search_time.as_secs_f64() * 1000.0,
    }))
}

/// Accepts only `Authorization: Bearer <key>` with the right key.
fn check_key(headers: &HeaderMap, expected: &str) -> Result<(), ApiError> {
    let given = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    match given {
        Some(given) if same_bytes(given.as_bytes(), expected.as_bytes()) => Ok(()),
        _ => Err(ApiError::Unauthorized),
    }
}

/// Compares every byte, so the time taken does not reveal how much of a guess was right.
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |diff, (x, y)| diff | (x ^ y)) == 0
}

/// Every way a request can fail. Each becomes a status code and a short message.
#[derive(Debug)]
enum ApiError {
    Unauthorized,
    BadRequest(String),
    Busy,
    Timeout,
    /// The details are printed in the server's terminal, never sent to the caller.
    Internal,
}

impl ApiError {
    fn internal(cause: anyhow::Error) -> Self {
        eprintln!("search failed: {cause:#}");
        ApiError::Internal
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            ApiError::Unauthorized => (StatusCode::UNAUTHORIZED, "missing or wrong API key".into()),
            ApiError::BadRequest(message) => (StatusCode::BAD_REQUEST, message),
            ApiError::Busy => (
                StatusCode::SERVICE_UNAVAILABLE,
                "too many searches at once, try again shortly".into(),
            ),
            ApiError::Timeout => (StatusCode::GATEWAY_TIMEOUT, "the search took too long".into()),
            ApiError::Internal => (StatusCode::INTERNAL_SERVER_ERROR, "the search failed".into()),
        };
        (status, Json(json!({ "error": message }))).into_response()
    }
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use retrieval_core::embedding::EmbeddingProvider;
    use retrieval_core::embedding::mock::MockEmbeddingProvider;
    use retrieval_core::vector_store::VectorStore;
    use retrieval_core::vector_store::turbovec::TurbovecStore;
    use tower::ServiceExt;

    use super::*;

    const KEY: &str = "a-test-key-that-is-long-enough";
    const DIMENSIONS: usize = 64;

    fn chunk(id: &str, text: &str) -> Chunk {
        Chunk {
            chunk_id: id.into(),
            document_id: "D".into(),
            filename: format!("{id}.md"),
            format: "md".into(),
            chunk_index: 0,
            start_word: 0,
            end_word: 0,
            word_count: 0,
            text: text.into(),
        }
    }

    /// A server over three short chunks, using the mock provider.
    async fn state() -> Arc<AppState> {
        let chunks = vec![
            chunk("SHIRT", "red cotton shirt"),
            chunk("DISK", "the disk is almost full"),
            chunk("SWAP", "swap is memory on a disk"),
        ];
        let provider = MockEmbeddingProvider::new(DIMENSIONS);
        let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
        let vectors = provider.embed_documents(&texts).await.unwrap();
        let ids: Vec<String> = chunks.iter().map(|c| c.chunk_id.clone()).collect();

        let mut store = TurbovecStore::new(DIMENSIONS, 4).unwrap();
        store.add(&ids, &vectors).unwrap();
        let pipeline = RetrievalPipeline::new(Box::new(provider), Box::new(store)).unwrap();
        Arc::new(AppState::new(pipeline, chunks, KEY.into()))
    }

    /// Sends one search and returns the status and the JSON reply.
    async fn post_search(state: Arc<AppState>, key: Option<&str>, body: &str) -> (StatusCode, Value) {
        let mut request = Request::post("/search").header(header::CONTENT_TYPE, "application/json");
        if let Some(key) = key {
            request = request.header(header::AUTHORIZATION, format!("Bearer {key}"));
        }
        let request = request.body(Body::from(body.to_owned())).unwrap();
        let response = router(state).oneshot(request).await.unwrap();

        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn returns_the_best_chunks_with_their_text() {
        let body = r#"{"question": "disk almost full", "top_k": 2}"#;
        let (status, reply) = post_search(state().await, Some(KEY), body).await;

        assert_eq!(status, StatusCode::OK);
        let results = reply["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["chunk_id"], "DISK");
        assert_eq!(results[0]["text"], "the disk is almost full");
        assert_eq!(results[0]["filename"], "DISK.md");
    }

    #[tokio::test]
    async fn missing_or_wrong_key_is_refused() {
        let body = r#"{"question": "disk"}"#;
        for key in [None, Some("a-wrong-key-that-is-long-enough")] {
            let (status, reply) = post_search(state().await, key, body).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED);
            assert_eq!(reply["error"], "missing or wrong API key");
        }
    }

    #[tokio::test]
    async fn bad_requests_are_refused() {
        let too_long = format!(r#"{{"question": "{}"}}"#, "a".repeat(MAX_QUESTION_CHARS + 1));
        for body in [
            r#"{"question": "   "}"#,
            too_long.as_str(),
            r#"{"question": "disk", "top_k": 0}"#,
            r#"{"question": "disk", "top_k": 21}"#,
            r#"{"question": "disk", "topk": 2}"#,
            "not json",
        ] {
            let (status, reply) = post_search(state().await, Some(KEY), body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
            assert!(reply["error"].is_string());
        }
    }

    #[tokio::test]
    async fn busy_server_says_so() {
        let state = state().await;
        // Take every place, as if four searches were running.
        let _running = state.searches.try_acquire_many(MAX_SEARCHES_AT_ONCE as u32).unwrap();
        let (status, _) = post_search(state.clone(), Some(KEY), r#"{"question": "disk"}"#).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    /// Sends a GET request and returns the status, content type and body.
    async fn get_page(state: Arc<AppState>, path: &str) -> (StatusCode, String, String) {
        let request = Request::get(path).body(Body::empty()).unwrap();
        let response = router(state).oneshot(request).await.unwrap();
        let status = response.status();
        let content_type = response.headers()[header::CONTENT_TYPE].to_str().unwrap().to_owned();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, content_type, String::from_utf8(bytes.to_vec()).unwrap())
    }

    #[tokio::test]
    async fn search_page_is_served_without_a_key() {
        let (status, content_type, body) = get_page(state().await, "/").await;
        assert_eq!(status, StatusCode::OK);
        assert!(content_type.starts_with("text/html"));
        assert!(body.contains("<title>Retrieval demo</title>"));
    }

    #[tokio::test]
    async fn health_reports_the_indexed_chunks() {
        let (status, _, body) = get_page(state().await, "/health").await;
        assert_eq!(status, StatusCode::OK);
        let health: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(health["indexed_chunks"], 3);
    }

    #[test]
    fn keys_are_compared_exactly() {
        assert!(same_bytes(b"abc", b"abc"));
        assert!(!same_bytes(b"abc", b"abd"));
        assert!(!same_bytes(b"abc", b"abcd"));
    }
}
