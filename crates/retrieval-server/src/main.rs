//! A small web server for trying out searches. Meant for short demos, not production.

mod config;

use std::net::{Ipv4Addr, SocketAddr};
use std::path::Path;

use anyhow::{Context, Result};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{Value, json};

use config::ServerConfig;

#[tokio::main]
async fn main() -> Result<()> {
    let config = ServerConfig::load(Path::new("config/server.toml"))?;
    // Checked now so a missing key stops the server at once. `/search` uses it (step 2).
    let api_key = config::api_key()?;
    // Shown so you can give it to reviewers. Anyone who sees it can search.
    println!("API key: {api_key}");

    // Only this computer can connect. ngrok runs here too and forwards outside requests.
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, config.port));
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .with_context(|| format!("cannot listen on {address}"))?;
    println!("Listening on http://{address}");

    axum::serve(listener, router()).await?;
    Ok(())
}

/// Connects each address to the function that answers it.
fn router() -> Router {
    Router::new().route("/health", get(health))
}

/// Answers as long as the server is running. It needs no key.
async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}
