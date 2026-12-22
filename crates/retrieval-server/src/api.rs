//! The HTTP endpoints: what each one accepts, checks and returns.
//!
//! Every endpoint except `/` and `/health` needs `Authorization: Bearer <key>`.
//! The key decides the user, and a user only ever sees their own collections.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use retrieval_core::collection::{ChunkInput, ChunkResult, Collection};
use retrieval_core::error::Error;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;

use crate::collections::{CreateError, Lookup, MAX_COLLECTIONS_PER_USER, Registry};
use crate::users::{Users, check_name};

const MAX_QUESTION_CHARS: usize = 500;
const MAX_TOP_K: usize = 20;
const DEFAULT_TOP_K: usize = 10;
const MAX_SEARCHES_AT_ONCE: usize = 4;
const SEARCH_TIMEOUT: Duration = Duration::from_secs(10);

pub const MAX_CHUNKS_PER_UPLOAD: usize = 256;
const MAX_TEXT_CHARS: usize = 20_000;
/// Metadata of one chunk, as JSON.
const MAX_METADATA_BYTES: usize = 10_000;
/// Room for a full upload of long chunks.
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const UPLOAD_TIMEOUT: Duration = Duration::from_secs(300);

/// The page, built into the program so no extra file needs to be deployed.
const PAGE: &str = include_str!("page.html");

/// Everything the endpoints share. Created once at startup.
pub struct AppState {
    users: Users,
    collections: Registry,
    /// Each running search holds one permit. When none are left, the server is busy.
    searches: Semaphore,
    /// One permit: a single upload runs at a time, across all users.
    uploads: Semaphore,
}

impl AppState {
    pub fn new(users: Users, collections: Registry) -> Self {
        Self {
            users,
            collections,
            searches: Semaphore::new(MAX_SEARCHES_AT_ONCE),
            uploads: Semaphore::new(1),
        }
    }
}

/// Connects each address to the function that answers it.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(page))
        .route("/health", get(health))
        .route("/collections", get(list_collections).post(create_collection))
        .route("/collections/{name}/chunks", post(upload))
        .route("/collections/{name}/search", post(search))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state)
}

/// The page needs no key: it asks for one, and sends it with each request.
async fn page() -> Html<&'static str> {
    Html(PAGE)
}

/// Answers as long as the server is running. It needs no key, so it reveals
/// only counts, never names.
async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (ready, unavailable) = state.collections.counts();
    Json(json!({
        "status": "ok",
        "collections": ready,
        "unavailable_collections": unavailable,
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateRequest {
    name: String,
}

async fn create_collection(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<CreateRequest>, JsonRejection>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    // The key comes first, so callers without it learn nothing else.
    let user = authenticate(&headers, &state.users)?;
    let Json(request) = body?;
    check_name(&request.name).map_err(|e| ApiError::BadRequest(e.to_string()))?;

    match state.collections.create(user, &request.name) {
        Ok(_) => Ok((
            StatusCode::CREATED,
            Json(json!({ "name": request.name, "chunks": 0 })),
        )),
        Err(CreateError::Exists) => Err(ApiError::Conflict(format!(
            "collection {} already exists",
            request.name
        ))),
        Err(CreateError::TooMany) => Err(ApiError::LimitReached(format!(
            "you already have the maximum of {MAX_COLLECTIONS_PER_USER} collections"
        ))),
        Err(CreateError::Failed(error)) => Err(ApiError::internal("create", error)),
    }
}

async fn list_collections(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let user = authenticate(&headers, &state.users)?;
    let collections: Vec<Value> = state
        .collections
        .list(user)
        .into_iter()
        .map(|listed| match listed.chunks {
            Some(chunks) => json!({ "name": listed.name, "status": "ready", "chunks": chunks }),
            None => json!({ "name": listed.name, "status": "unavailable" }),
        })
        .collect();
    Ok(Json(json!({ "collections": collections })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UploadRequest {
    chunks: Vec<UploadChunk>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UploadChunk {
    chunk_id: String,
    text: String,
    #[serde(default)]
    metadata: Map<String, Value>,
}

#[derive(Serialize)]
struct UploadReply {
    /// One per chunk, in the order of the upload.
    results: Vec<ChunkResult>,
    /// Number of texts that were embedded. Unchanged texts are not.
    embedded: usize,
    embedding_ms: f64,
    commit_ms: f64,
    total_ms: f64,
}

/// Adds, replaces or updates chunks as one batch: all of them are stored, or
/// none is. A chunk ID that exists already is replaced if its text changed,
/// and only its metadata is updated if just that changed.
async fn upload(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<UploadRequest>, JsonRejection>,
) -> Result<Json<UploadReply>, ApiError> {
    let start = Instant::now();
    let user = authenticate(&headers, &state.users)?;
    let Json(request) = body?;
    let collection = find(&state, user, &name)?;
    let inputs = upload_inputs(request)?;

    // Checked last, so a rejected request never makes another upload wait.
    let _permit = state.uploads.try_acquire().map_err(|_| {
        ApiError::Busy("another upload is running; try again shortly")
    })?;
    // A timeout can only stop the upload while it is embedding: the commit has
    // no waiting in it, so it is never cut off halfway. Nothing is stored then.
    let report = tokio::time::timeout(UPLOAD_TIMEOUT, collection.upload(inputs))
        .await
        .map_err(|_| ApiError::Timeout("the upload took too long; nothing was stored"))?
        .map_err(|error| core_error("upload", error))?;

    Ok(Json(UploadReply {
        results: report.chunks,
        embedded: report.embedded,
        embedding_ms: ms(report.embedding_time),
        commit_ms: ms(report.commit_time),
        total_ms: ms(start.elapsed()),
    }))
}

fn upload_inputs(request: UploadRequest) -> Result<Vec<ChunkInput>, ApiError> {
    let count = request.chunks.len();
    if !(1..=MAX_CHUNKS_PER_UPLOAD).contains(&count) {
        return Err(ApiError::BadRequest(format!(
            "an upload needs 1 to {MAX_CHUNKS_PER_UPLOAD} chunks, not {count}"
        )));
    }
    let mut inputs = Vec::with_capacity(count);
    for chunk in request.chunks {
        if chunk.text.chars().count() > MAX_TEXT_CHARS {
            return Err(ApiError::BadRequest(format!(
                "chunk {} has more than {MAX_TEXT_CHARS} characters",
                chunk.chunk_id
            )));
        }
        let metadata_bytes = serde_json::to_vec(&chunk.metadata).map_or(usize::MAX, |b| b.len());
        if metadata_bytes > MAX_METADATA_BYTES {
            return Err(ApiError::BadRequest(format!(
                "the metadata of chunk {} has more than {MAX_METADATA_BYTES} bytes",
                chunk.chunk_id
            )));
        }
        // The core checks the rest: IDs, empty texts and duplicates.
        inputs.push(ChunkInput {
            chunk_id: chunk.chunk_id,
            text: chunk.text,
            metadata: chunk.metadata,
            // Deferred in V1 (decision 48): the later commit wins.
            expected_version: None,
        });
    }
    Ok(inputs)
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
    total_ms: f64,
}

#[derive(Serialize)]
struct SearchResult {
    chunk_id: String,
    score: f32,
    text: String,
    metadata: Map<String, Value>,
}

async fn search(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<SearchRequest>, JsonRejection>,
) -> Result<Json<SearchReply>, ApiError> {
    let start = Instant::now();
    let user = authenticate(&headers, &state.users)?;
    let Json(request) = body?;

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
    let collection = find(&state, user, &name)?;

    // An empty collection has nothing to find, so the embedding is not paid for.
    if collection.is_empty().map_err(|error| core_error("search", error))? {
        return Ok(Json(SearchReply {
            results: Vec::new(),
            embedding_ms: 0.0,
            search_ms: 0.0,
            total_ms: ms(start.elapsed()),
        }));
    }

    // Held until this function ends, which frees the place for the next search.
    let _permit = state
        .searches
        .try_acquire()
        .map_err(|_| ApiError::Busy("too many searches at once, try again shortly"))?;
    let response = tokio::time::timeout(SEARCH_TIMEOUT, collection.search(question, top_k))
        .await
        .map_err(|_| ApiError::Timeout("the search took too long"))?
        .map_err(|error| core_error("search", error))?;

    Ok(Json(SearchReply {
        results: response
            .hits
            .into_iter()
            .map(|hit| SearchResult {
                chunk_id: hit.chunk_id,
                score: hit.score,
                text: hit.text,
                metadata: hit.metadata,
            })
            .collect(),
        embedding_ms: ms(response.embedding_time),
        search_ms: ms(response.search_time),
        total_ms: ms(start.elapsed()),
    }))
}

/// Accepts only `Authorization: Bearer <key>` with a known key, and returns its user.
fn authenticate<'a>(headers: &HeaderMap, users: &'a Users) -> Result<&'a str, ApiError> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .and_then(|key| users.find(key))
        .ok_or(ApiError::Unauthorized)
}

/// The caller's collection with this name, if it can be used.
fn find(state: &AppState, user: &str, name: &str) -> Result<Arc<Collection>, ApiError> {
    // An invalid name cannot exist; it is not even looked up.
    if check_name(name).is_err() {
        return Err(ApiError::NotFound);
    }
    match state.collections.get(user, name) {
        Lookup::Ready(collection) => Ok(collection),
        Lookup::Unavailable => Err(ApiError::Unavailable),
        Lookup::Missing => Err(ApiError::NotFound),
    }
}

/// Turns a library error into a reply. Details that only the operator needs are
/// printed in the server's terminal.
fn core_error(action: &str, error: Error) -> ApiError {
    match error {
        Error::InvalidInput(message) => ApiError::BadRequest(message),
        Error::Embedding(message) => {
            eprintln!("{action} failed: embedding: {message}");
            ApiError::EmbeddingFailed(format!("embedding failed, nothing was stored: {message}"))
        }
        Error::Request(error) => {
            eprintln!("{action} failed: embedding service: {error}");
            ApiError::EmbeddingFailed("the embedding service did not answer; nothing was stored".into())
        }
        Error::Unavailable(message) => {
            eprintln!("{action} failed: collection unavailable: {message}");
            ApiError::Unavailable
        }
        Error::VersionConflict { .. } => ApiError::Conflict(error.to_string()),
        other => ApiError::internal(action, other),
    }
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

/// Every way a request can fail. Each becomes a status code and a short message.
#[derive(Debug)]
enum ApiError {
    Unauthorized,
    BadRequest(String),
    /// The body could not be read: not JSON, unknown fields, or too large.
    Rejected(StatusCode, String),
    /// Also used for another user's collection.
    NotFound,
    Conflict(String),
    LimitReached(String),
    Busy(&'static str),
    Timeout(&'static str),
    /// The collection exists but did not pass its checks at startup, or a
    /// failed save left it unusable until the next start.
    Unavailable,
    EmbeddingFailed(String),
    /// The details are printed in the server's terminal, never sent to the caller.
    Internal,
}

impl ApiError {
    fn internal(action: &str, cause: Error) -> Self {
        eprintln!("{action} failed: {:#}", anyhow::Error::from(cause));
        ApiError::Internal
    }
}

impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        ApiError::Rejected(rejection.status(), rejection.body_text())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            ApiError::Unauthorized => (StatusCode::UNAUTHORIZED, "missing or wrong API key".into()),
            ApiError::BadRequest(message) => (StatusCode::BAD_REQUEST, message),
            ApiError::Rejected(status, message) => (status, message),
            ApiError::NotFound => (StatusCode::NOT_FOUND, "no collection with this name".into()),
            ApiError::Conflict(message) => (StatusCode::CONFLICT, message),
            ApiError::LimitReached(message) => (StatusCode::FORBIDDEN, message),
            ApiError::Busy(message) => (StatusCode::SERVICE_UNAVAILABLE, message.into()),
            ApiError::Timeout(message) => (StatusCode::GATEWAY_TIMEOUT, message.into()),
            ApiError::Unavailable => (
                StatusCode::SERVICE_UNAVAILABLE,
                "this collection is unavailable; ask the server operator".into(),
            ),
            ApiError::EmbeddingFailed(message) => (StatusCode::BAD_GATEWAY, message),
            ApiError::Internal => (StatusCode::INTERNAL_SERVER_ERROR, "the request failed".into()),
        };
        (status, Json(json!({ "error": message }))).into_response()
    }
}

#[cfg(test)]
mod tests;
