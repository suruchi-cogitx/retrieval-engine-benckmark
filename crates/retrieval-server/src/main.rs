//! A retrieval server: users upload chunks into their own collections, which
//! are embedded, indexed with TurboVec and searched. V1: one computer, shared
//! through ngrok.

// First, so its macros can be used in the modules below.
mod logging;

mod api;
mod collections;
mod config;
mod users;

use std::net::{Ipv4Addr, SocketAddr};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use retrieval_core::collection::Fingerprint;
use retrieval_core::embedding::{self, EmbeddingProvider};

use api::AppState;
use collections::Registry;
use config::ServerConfig;
use logging::{log_info, log_warn};

/// Inside the data folder.
const COLLECTIONS_FOLDER: &str = "collections";

const USAGE: &str = "usage:
  retrieval-server                     start the server
  retrieval-server add-user <name>     add a user, or give an existing user a new key
  retrieval-server remove-user <name>  remove a user and their key (their collections stay on disk)
  retrieval-server list-users          show the users
Changes to users take effect when the server is restarted.";

#[tokio::main]
async fn main() -> Result<()> {
    let config = ServerConfig::load(Path::new("config/server.toml"))?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        [] => serve(config).await,
        ["add-user", name] => add_user(&config, name),
        ["remove-user", name] => remove_user(&config, name),
        ["list-users"] => list_users(&config),
        _ => bail!("{USAGE}"),
    }
}

fn add_user(config: &ServerConfig, name: &str) -> Result<()> {
    let (key, replaced) = users::add_user(&config.data, name)?;
    if replaced {
        println!("User {name} has a new key. The old key no longer works once the server restarts.");
    } else {
        println!("Added user {name}.");
    }
    println!("API key: {key}");
    println!("Give this key to {name} privately. It is not stored and cannot be shown again.");
    Ok(())
}

fn remove_user(config: &ServerConfig, name: &str) -> Result<()> {
    if users::remove_user(&config.data, name)? {
        println!("Removed user {name}. Their key stops working when the server restarts.");
        println!("Their collections are still in {}.", config.data.display());
    } else {
        println!("There is no user {name} in {}.", users::users_path(&config.data).display());
    }
    Ok(())
}

fn list_users(config: &ServerConfig) -> Result<()> {
    let users = users::Users::load(&config.data)?;
    if users.is_empty() {
        println!("No users yet. Add one with: retrieval-server add-user <name>");
    }
    for user in users.list() {
        println!("{}  (key created at Unix time {})", user.name, user.created_unix_seconds);
    }
    Ok(())
}

/// Opens every collection and starts answering requests.
async fn serve(config: ServerConfig) -> Result<()> {
    users::create_data_folder(&config.data)?;
    // Kept until the server stops, so a second server cannot use the same folder.
    let _lock = collections::lock_data_folder(&config.data)?;

    let users = users::Users::load(&config.data)?;
    if users.is_empty() {
        log_warn!("there are no users, so every request will be refused; add one with: cargo run -p retrieval-server -- add-user <name>");
    }

    // One provider for every collection. The model name comes from llama-server.
    let embedding: Arc<dyn EmbeddingProvider> = Arc::from(
        embedding::connect(&config.pipeline.embedding)
            .await
            .context("cannot connect to the embedding service")?,
    );
    log_info!(
        "embedding model {} ({} dimensions), TurboVec {} bits",
        embedding.model(),
        embedding.dimensions(),
        config.bits()
    );
    // Measured once: new collections store it, existing ones are compared with it.
    let start = std::time::Instant::now();
    let fingerprint = Fingerprint::measure(embedding.as_ref())
        .await
        .context("cannot measure the model fingerprint")?;
    log_info!(
        "fingerprint measured in {:.0} ms, threshold {}",
        start.elapsed().as_secs_f64() * 1000.0,
        config.fingerprint_min_similarity
    );

    let names: Vec<&str> = users.list().iter().map(|u| u.name.as_str()).collect();
    let registry = Registry::open(
        &config.data.join(COLLECTIONS_FOLDER),
        &names,
        embedding.clone(),
        fingerprint,
        config.fingerprint_min_similarity,
        config.bits(),
    );
    let (ready, unavailable) = registry.counts();
    log_info!("{} users, {ready} collections ready, {unavailable} unavailable", names.len());
    let state = Arc::new(AppState::new(users, registry, embedding));

    // Only this computer can connect. ngrok runs here too and forwards outside requests.
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, config.port));
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .with_context(|| format!("cannot listen on {address}"))?;
    log_info!("listening on http://{address}");

    axum::serve(listener, api::router(state)).await?;
    Ok(())
}
