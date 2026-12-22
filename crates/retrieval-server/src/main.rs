//! A small web server for trying out searches. Meant for short demos, not production.

mod api;
mod config;

use std::net::{Ipv4Addr, SocketAddr};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use retrieval_core::ingestion;
use retrieval_core::models::Chunk;
use retrieval_core::pipeline::RetrievalPipeline;
use sha2::{Digest, Sha256};

use api::AppState;
use config::ServerConfig;

#[tokio::main]
async fn main() -> Result<()> {
    let config = ServerConfig::load(Path::new("config/server.toml"))?;
    // Checked first so a missing key stops the server at once.
    let api_key = config::api_key()?;

    let chunks = load_chunks(&config)?;
    // Opened once, then shared by every search.
    let pipeline = RetrievalPipeline::open(&config.pipeline, &config.index)
        .await
        .with_context(|| format!("cannot open the index in {}", config.index.display()))?;
    println!("Searching {} indexed chunks", pipeline.indexed_chunks());

    // Shown so you can give it to reviewers. Anyone who sees it can search.
    println!("API key: {api_key}");
    let state = Arc::new(AppState::new(pipeline, chunks, api_key));

    // Only this computer can connect. ngrok runs here too and forwards outside requests.
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, config.port));
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .with_context(|| format!("cannot listen on {address}"))?;
    println!("Listening on http://{address}");

    axum::serve(listener, api::router(state)).await?;
    Ok(())
}

/// Reads the chunk file, and checks that the index was built from this exact file.
fn load_chunks(config: &ServerConfig) -> Result<Vec<Chunk>> {
    let bytes = std::fs::read(&config.chunks)
        .with_context(|| format!("cannot read {}", config.chunks.display()))?;
    // Same fingerprint as `retrieval-bench`, which recorded it in the index.
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    let manifest = ingestion::read_manifest(&config.index)
        .with_context(|| format!("cannot read the index in {}", config.index.display()))?;
    ensure!(
        manifest.dataset_sha256 == sha256,
        "the index in {} was built from a different chunk file than {}",
        config.index.display(),
        config.chunks.display()
    );
    serde_json::from_slice(&bytes).with_context(|| format!("problem in {}", config.chunks.display()))
}
