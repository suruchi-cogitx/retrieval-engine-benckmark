//! The HTTP endpoints: what each one accepts, checks and returns.
//!
//! Every endpoint except `/` and `/health` needs `Authorization: Bearer <key>`.
//! The key decides the user, and a user only ever sees their own collections.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use retrieval_core::collection::{Change, ChunkInput, ChunkResult, Collection};
use retrieval_core::embedding::{EmbeddingProvider, check_vectors};
use retrieval_core::error::Error;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;

use crate::collections::{CreateError, Lookup, MAX_COLLECTIONS_PER_USER, Registry};
use crate::logging::{log_error, log_info, log_warn};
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

/// Texts per `/embeddings` request. The same as one embedding batch of an
/// upload, so a request never sends llama-server more at once than an upload.
const MAX_EMBEDDING_INPUTS: usize = 16;
/// For the whole request. Shorter than the provider's own limit of 60 s.
const EMBEDDINGS_TIMEOUT: Duration = Duration::from_secs(30);

/// The page, built into the program so no extra file needs to be deployed.
const PAGE: &str = include_str!("page.html");
/// A tiny chunk file that testers can download and upload.
const SAMPLE: &str = include_str!("sample-chunks.json");

/// Everything the endpoints share. Created once at startup.
pub struct AppState {
    users: Users,
    collections: Registry,
    /// For `/embeddings`. The same provider that the collections use.
    embedding: Arc<dyn EmbeddingProvider>,
    /// Each running search holds one permit, and so does each `/embeddings`
    /// request for queries. When none are left, the server is busy.
    searches: Semaphore,
    /// One permit: a single upload, or `/embeddings` request for documents,
    /// runs at a time, across all users.
    uploads: Semaphore,
}

impl AppState {
    pub fn new(users: Users, collections: Registry, embedding: Arc<dyn EmbeddingProvider>) -> Self {
        Self {
            users,
            collections,
            embedding,
            searches: Semaphore::new(MAX_SEARCHES_AT_ONCE),
            uploads: Semaphore::new(1),
        }
    }
}

/// Connects each address to the function that answers it.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(page))
        .route("/sample-chunks.json", get(sample))
        .route("/health", get(health))
        .route("/collections", get(list_collections).post(create_collection))
        .route("/collections/{name}/chunks", post(upload))
        .route("/collections/{name}/search", post(search))
        .route("/embeddings", post(embeddings))
        .route("/embeddings/chunks", post(chunk_embeddings))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        // Outermost, so even requests refused by the layers above are logged.
        .layer(middleware::from_fn(log_request))
        .with_state(state)
}

/// One line per request: method, path, status and duration. The path is
/// logged as sent, still percent-encoded, so it cannot break the log line.
/// Headers, including the key, are never logged.
async fn log_request(request: Request, next: Next) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let start = Instant::now();
    let response = next.run(request).await;
    let status = response.status();
    let elapsed = ms(start.elapsed());
    if status.is_server_error() {
        log_error!("request {method} {path} {} {elapsed:.1} ms", status.as_u16());
    } else if status.is_client_error() {
        log_warn!("request {method} {path} {} {elapsed:.1} ms", status.as_u16());
    } else {
        log_info!("request {method} {path} {} {elapsed:.1} ms", status.as_u16());
    }
    response
}

/// The page needs no key: it asks for one, and sends it with each request.
async fn page() -> Html<&'static str> {
    Html(PAGE)
}

/// Served as a download, so the browser saves it instead of showing it.
async fn sample() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CONTENT_DISPOSITION, "attachment; filename=\"sample-chunks.json\""),
        ],
        SAMPLE,
    )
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
        Err(CreateError::Failed(error)) => {
            Err(ApiError::internal(&format!("create {user}/{}", request.name), error))
        }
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
    /// Adding the vectors to the index and saving the index and chunk log.
    commit_ms: f64,
    total_ms: f64,
    /// Chunks in the collection after the upload.
    collection_chunks: usize,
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
    let context = format!("upload {user}/{name}");

    // Checked last, so a rejected request never makes another upload wait.
    let _permit = state.uploads.try_acquire().map_err(|_| {
        log_warn!("{context}: refused, another upload is running");
        ApiError::Busy("another upload is running; try again shortly")
    })?;
    // A timeout can only stop the upload while it is embedding: the commit has
    // no waiting in it, so it is never cut off halfway. Nothing is stored then.
    let report = tokio::time::timeout(UPLOAD_TIMEOUT, collection.upload(inputs))
        .await
        .map_err(|_| {
            log_error!("{context}: timed out after {} s, nothing stored", UPLOAD_TIMEOUT.as_secs());
            ApiError::Timeout("the upload took too long; nothing was stored")
        })?
        .map_err(|error| core_error(&context, error))?;

    let count = |change: Change| report.chunks.iter().filter(|c| c.change == change).count();
    let reply = UploadReply {
        embedded: report.embedded,
        embedding_ms: ms(report.embedding_time),
        commit_ms: ms(report.commit_time),
        total_ms: ms(start.elapsed()),
        collection_chunks: collection.len().unwrap_or(0),
        results: Vec::new(),
    };
    log_info!(
        "{context}: chunks={} added={} replaced={} metadata_updated={} unchanged={} embedded={} \
         embedding_ms={:.1} index_and_save_ms={:.1} total_ms={:.1} collection_chunks={}",
        report.chunks.len(),
        count(Change::Added),
        count(Change::Replaced),
        count(Change::MetadataUpdated),
        count(Change::Unchanged),
        reply.embedded,
        reply.embedding_ms,
        reply.commit_ms,
        reply.total_ms,
        reply.collection_chunks,
    );
    Ok(Json(UploadReply { results: report.chunks, ..reply }))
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
    /// Chunks that were searched.
    collection_chunks: usize,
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
    let context = format!("search {user}/{name}");

    // An empty collection has nothing to find, so the embedding is not paid for.
    if collection.is_empty().map_err(|error| core_error(&context, error))? {
        log_info!("{context}: collection is empty, nothing to search");
        return Ok(Json(SearchReply {
            results: Vec::new(),
            embedding_ms: 0.0,
            search_ms: 0.0,
            total_ms: ms(start.elapsed()),
            collection_chunks: 0,
        }));
    }

    // Held until this function ends, which frees the place for the next search.
    let _permit = state.searches.try_acquire().map_err(|_| {
        log_warn!("{context}: refused, {MAX_SEARCHES_AT_ONCE} searches already running");
        ApiError::Busy("too many searches at once, try again shortly")
    })?;
    let response = tokio::time::timeout(SEARCH_TIMEOUT, collection.search(question, top_k))
        .await
        .map_err(|_| {
            log_error!("{context}: timed out after {} s", SEARCH_TIMEOUT.as_secs());
            ApiError::Timeout("the search took too long")
        })?
        .map_err(|error| core_error(&context, error))?;

    let reply = SearchReply {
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
        collection_chunks: collection.len().unwrap_or(0),
    };
    // The question itself is not logged: it may be private.
    log_info!(
        "{context}: top_k={top_k} results={} best_score={} embedding_ms={:.1} search_ms={:.2} total_ms={:.1} collection_chunks={}",
        reply.results.len(),
        reply.results.first().map_or("-".to_owned(), |hit| format!("{:.3}", hit.score)),
        reply.embedding_ms,
        reply.search_ms,
        reply.total_ms,
        reply.collection_chunks,
    );
    Ok(Json(reply))
}

/// Decides which prefix the provider adds: documents and queries need different ones.
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum InputType {
    Document,
    Query,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddingsRequest {
    input_type: InputType,
    inputs: Vec<String>,
}

#[derive(Serialize)]
struct EmbeddingsReply {
    input_type: InputType,
    /// The model name that llama-server reported.
    model: String,
    dimensions: usize,
    /// One vector per input, in the same order.
    embeddings: Vec<Vec<f32>>,
}

/// Returns the vectors of the given texts. Nothing is stored, and no
/// collection is read or changed.
async fn embeddings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<EmbeddingsRequest>, JsonRejection>,
) -> Result<Json<EmbeddingsReply>, ApiError> {
    let start = Instant::now();
    let user = authenticate(&headers, &state.users)?;
    let Json(request) = body?;
    check_embedding_inputs(&request)?;
    let input_type = request.input_type;
    let context = format!("embeddings {user}");

    // Shared with uploads and searches, so llama-server never gets more
    // requests at once than those two already allow.
    let (permits, busy) = match input_type {
        InputType::Document => (
            &state.uploads,
            "an upload or another document embedding is running; try again shortly",
        ),
        InputType::Query => (&state.searches, "too many searches at once, try again shortly"),
    };
    let _permit = permits.try_acquire().map_err(|_| {
        log_warn!("{context}: refused, {busy}");
        ApiError::Busy(busy)
    })?;
    let vectors = tokio::time::timeout(
        EMBEDDINGS_TIMEOUT,
        embed(state.embedding.as_ref(), input_type, &request.inputs),
    )
    .await
    .map_err(|_| {
        log_error!("{context}: timed out after {} s", EMBEDDINGS_TIMEOUT.as_secs());
        ApiError::Timeout("the embedding took too long")
    })?
    .map_err(|error| core_error(&context, error))?;

    // The texts and vectors are not logged: they may be private.
    log_info!(
        "{context}: input_type={input_type:?} inputs={} total_ms={:.1}",
        vectors.len(),
        ms(start.elapsed()),
    );
    Ok(Json(EmbeddingsReply {
        input_type,
        model: state.embedding.model().to_owned(),
        dimensions: state.embedding.dimensions(),
        embeddings: vectors,
    }))
}

/// The same length limits as for uploaded texts and for questions. A text that
/// is too long is refused, never cut off.
fn check_embedding_inputs(request: &EmbeddingsRequest) -> Result<(), ApiError> {
    let count = request.inputs.len();
    if !(1..=MAX_EMBEDDING_INPUTS).contains(&count) {
        return Err(ApiError::BadRequest(format!(
            "inputs must have 1 to {MAX_EMBEDDING_INPUTS} texts, not {count}"
        )));
    }
    let max_chars = match request.input_type {
        InputType::Document => MAX_TEXT_CHARS,
        InputType::Query => MAX_QUESTION_CHARS,
    };
    for (position, text) in request.inputs.iter().enumerate() {
        if text.trim().is_empty() {
            return Err(ApiError::BadRequest(format!("inputs[{position}] is empty")));
        }
        if text.chars().count() > max_chars {
            return Err(ApiError::BadRequest(format!(
                "inputs[{position}] has more than {max_chars} characters"
            )));
        }
    }
    Ok(())
}

async fn embed(
    provider: &dyn EmbeddingProvider,
    input_type: InputType,
    inputs: &[String],
) -> Result<Vec<Vec<f32>>, Error> {
    let vectors = match input_type {
        InputType::Document => {
            let texts: Vec<&str> = inputs.iter().map(String::as_str).collect();
            provider.embed_documents(&texts).await?
        }
        // The provider embeds one query at a time, so they follow each other.
        InputType::Query => {
            let mut vectors = Vec::with_capacity(inputs.len());
            for text in inputs {
                vectors.push(provider.embed_query(text).await?);
            }
            vectors
        }
    };
    check_vectors(&vectors, inputs.len(), provider.dimensions())?;
    Ok(vectors)
}

/// One entry of a chunk file. Its other fields are ignored, so a chunk file
/// can be sent as it is.
#[derive(Deserialize)]
struct EmbeddingChunk {
    chunk_id: String,
    text: String,
}

#[derive(Serialize)]
struct ChunkEmbeddingsReply {
    /// The model name that llama-server reported.
    model: String,
    dimensions: usize,
    /// One per chunk, in the same order.
    results: Vec<ChunkEmbedding>,
}

#[derive(Serialize)]
struct ChunkEmbedding {
    chunk_id: String,
    embedding: Vec<f32>,
}

/// Returns the vectors of a list of chunks, embedded as documents like those of
/// an upload. Nothing is stored, and no collection is read or changed.
async fn chunk_embeddings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<Vec<EmbeddingChunk>>, JsonRejection>,
) -> Result<Json<ChunkEmbeddingsReply>, ApiError> {
    let start = Instant::now();
    let user = authenticate(&headers, &state.users)?;
    let Json(chunks) = body?;
    check_embedding_chunks(&chunks)?;
    let (ids, texts): (Vec<String>, Vec<String>) =
        chunks.into_iter().map(|chunk| (chunk.chunk_id, chunk.text)).unzip();
    let context = format!("chunk embeddings {user}");

    // Shared with uploads: both send llama-server one batch after another.
    let _permit = state.uploads.try_acquire().map_err(|_| {
        log_warn!("{context}: refused, an upload or another document embedding is running");
        ApiError::Busy("an upload or another document embedding is running; try again shortly")
    })?;
    let embed_all = async {
        let mut vectors = Vec::with_capacity(texts.len());
        for batch in texts.chunks(MAX_EMBEDDING_INPUTS) {
            vectors.extend(embed(state.embedding.as_ref(), InputType::Document, batch).await?);
        }
        Ok::<_, Error>(vectors)
    };
    let vectors = tokio::time::timeout(UPLOAD_TIMEOUT, embed_all)
        .await
        .map_err(|_| {
            log_error!("{context}: timed out after {} s", UPLOAD_TIMEOUT.as_secs());
            ApiError::Timeout("the embedding took too long")
        })?
        .map_err(|error| core_error(&context, error))?;

    log_info!("{context}: chunks={} total_ms={:.1}", vectors.len(), ms(start.elapsed()));
    Ok(Json(ChunkEmbeddingsReply {
        model: state.embedding.model().to_owned(),
        dimensions: state.embedding.dimensions(),
        // `embed` has checked that every text has a vector.
        results: ids
            .into_iter()
            .zip(vectors)
            .map(|(chunk_id, embedding)| ChunkEmbedding { chunk_id, embedding })
            .collect(),
    }))
}

fn check_embedding_chunks(chunks: &[EmbeddingChunk]) -> Result<(), ApiError> {
    let count = chunks.len();
    if !(1..=MAX_CHUNKS_PER_UPLOAD).contains(&count) {
        return Err(ApiError::BadRequest(format!(
            "a request needs 1 to {MAX_CHUNKS_PER_UPLOAD} chunks, not {count}"
        )));
    }
    let mut seen = HashSet::new();
    for (position, EmbeddingChunk { chunk_id, text }) in chunks.iter().enumerate() {
        let problem = if chunk_id.trim().is_empty() {
            format!("the chunk at position {position} has an empty chunk_id")
        } else if !seen.insert(chunk_id.as_str()) {
            format!("chunk {chunk_id} appears twice")
        } else if text.trim().is_empty() {
            format!("chunk {chunk_id} has no text")
        } else if text.chars().count() > MAX_TEXT_CHARS {
            format!("chunk {chunk_id} has more than {MAX_TEXT_CHARS} characters")
        } else {
            continue;
        };
        return Err(ApiError::BadRequest(problem));
    }
    Ok(())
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
    // A failed upload never stores part of its batch, so callers are told so.
    let nothing_stored = if action.starts_with("upload") { ", nothing was stored" } else { "" };
    match error {
        Error::InvalidInput(message) => {
            log_warn!("{action}: rejected: {message}");
            ApiError::BadRequest(message)
        }
        Error::Embedding(message) => {
            log_error!("{action}: embedding failed: {message}");
            ApiError::EmbeddingFailed(format!("embedding failed{nothing_stored}: {message}"))
        }
        Error::Request(error) => {
            log_error!("{action}: the embedding service did not answer: {error}");
            ApiError::EmbeddingFailed(format!("the embedding service did not answer{nothing_stored}"))
        }
        Error::Unavailable(message) => {
            log_error!("{action}: collection unavailable: {message}");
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
        log_error!("{action}: failed: {:#}", anyhow::Error::from(cause));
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
