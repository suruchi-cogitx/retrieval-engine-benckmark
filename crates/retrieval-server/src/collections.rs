//! Every user's collections, opened once at startup.
//!
//! A collection lives in `<data>/collections/<user>/<name>`. Both names pass
//! [`check_name`], and the user name only ever comes from the API key, so one
//! user can never reach another user's folder.
//!
//! Each collection is opened on its own. One that is corrupt or was made by
//! another model is logged and marked unavailable; the others are served. Its
//! files are left untouched (the core guarantees this when opening fails).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use retrieval_core::collection::{Collection, Fingerprint};
use retrieval_core::embedding::EmbeddingProvider;
use retrieval_core::error::Error;

use crate::logging::{log_error, log_info, log_warn};
use crate::users::check_name;

/// Limits the disk space and memory one user can take. Not a full quota system.
pub const MAX_COLLECTIONS_PER_USER: usize = 20;
const LOCK_FILE: &str = "server.lock";

/// One collection, as found at startup or created since.
enum Slot {
    Ready(Arc<Collection>),
    /// The reason is printed in the server's terminal, not sent to callers.
    Unavailable,
}

pub enum Lookup {
    Ready(Arc<Collection>),
    Unavailable,
    /// Also the answer for another user's collection, so its existence is not revealed.
    Missing,
}

pub enum CreateError {
    Exists,
    TooMany,
    Failed(Error),
}

/// One line of a user's collection list.
pub struct Listed {
    pub name: String,
    /// `None` if the collection is unavailable.
    pub chunks: Option<usize>,
}

pub struct Registry {
    root: PathBuf,
    embedding: Arc<dyn EmbeddingProvider>,
    /// Measured once at startup and stored in every new collection.
    fingerprint: Fingerprint,
    bits: usize,
    /// Keyed by (user, collection). Never held across an `.await`.
    slots: RwLock<HashMap<(String, String), Slot>>,
}

impl Registry {
    /// Opens the collections of `users` under `root`. Never fails as a whole:
    /// each problem is printed and affects only its own collection.
    pub fn open(
        root: &Path,
        users: &[&str],
        embedding: Arc<dyn EmbeddingProvider>,
        fingerprint: Fingerprint,
        min_similarity: f64,
        bits: usize,
    ) -> Self {
        let mut slots = HashMap::new();
        for &user in users {
            for (name, folder) in collection_folders(&root.join(user)) {
                let start = Instant::now();
                let slot = match Collection::open(&folder, embedding.clone(), &fingerprint, min_similarity) {
                    Ok(collection) => {
                        let chunks = collection.len().unwrap_or(0);
                        log_info!(
                            "collection {user}/{name} ready: {chunks} chunks, opened in {:.0} ms",
                            start.elapsed().as_secs_f64() * 1000.0
                        );
                        Slot::Ready(Arc::new(collection))
                    }
                    Err(error) => {
                        log_error!("collection {user}/{name} UNAVAILABLE and left untouched: {error}");
                        Slot::Unavailable
                    }
                };
                slots.insert((user.to_owned(), name), slot);
            }
        }
        Self {
            root: root.to_path_buf(),
            embedding,
            fingerprint,
            bits,
            slots: RwLock::new(slots),
        }
    }

    pub fn get(&self, user: &str, name: &str) -> Lookup {
        match self.read().get(&(user.to_owned(), name.to_owned())) {
            Some(Slot::Ready(collection)) => Lookup::Ready(collection.clone()),
            Some(Slot::Unavailable) => Lookup::Unavailable,
            None => Lookup::Missing,
        }
    }

    /// The collections of `user`, sorted by name.
    pub fn list(&self, user: &str) -> Vec<Listed> {
        let mut listed: Vec<Listed> = self
            .read()
            .iter()
            .filter(|((owner, _), _)| owner == user)
            .map(|((_, name), slot)| Listed {
                name: name.clone(),
                chunks: match slot {
                    Slot::Ready(collection) => collection.len().ok(),
                    Slot::Unavailable => None,
                },
            })
            .collect();
        listed.sort_by(|a, b| a.name.cmp(&b.name));
        listed
    }

    /// Numbers of ready and unavailable collections, across all users.
    pub fn counts(&self) -> (usize, usize) {
        let slots = self.read();
        let ready = slots.values().filter(|s| matches!(s, Slot::Ready(_))).count();
        (ready, slots.len() - ready)
    }

    /// Creates an empty collection. Either it is created completely and can be
    /// used at once, or its folder is removed again and nothing is left behind.
    pub fn create(&self, user: &str, name: &str) -> Result<Arc<Collection>, CreateError> {
        // Held for the whole creation, so two requests cannot create the same name.
        let mut slots = self.write();
        let key = (user.to_owned(), name.to_owned());
        if slots.contains_key(&key) {
            return Err(CreateError::Exists);
        }
        if slots.keys().filter(|(owner, _)| owner == user).count() >= MAX_COLLECTIONS_PER_USER {
            return Err(CreateError::TooMany);
        }
        let folder = self.root.join(user).join(name);
        // A folder that was not opened at startup (for example with an invalid
        // name) is never reused or removed.
        if fs::symlink_metadata(&folder).is_ok() {
            return Err(CreateError::Exists);
        }

        match Collection::create(&folder, self.embedding.clone(), &self.fingerprint, self.bits) {
            Ok(collection) => {
                let collection = Arc::new(collection);
                slots.insert(key, Slot::Ready(collection.clone()));
                log_info!("collection {user}/{name} created");
                Ok(collection)
            }
            Err(error) => {
                log_error!("creating collection {user}/{name} failed: {error}");
                // The folder did not exist before this call, so it is ours to remove.
                if let Err(e) = fs::remove_dir_all(&folder)
                    && e.kind() != std::io::ErrorKind::NotFound
                {
                    log_error!("cannot remove the unfinished collection {}: {e}", folder.display());
                }
                Err(CreateError::Failed(error))
            }
        }
    }

    // A panic while the map was locked cannot leave it half-changed (every
    // change is a single insert), so a poisoned lock is still safe to use.
    fn read(&self) -> RwLockReadGuard<'_, HashMap<(String, String), Slot>> {
        self.slots.read().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, HashMap<(String, String), Slot>> {
        self.slots.write().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// The collection folders of one user, by name. Files (such as macOS's
/// `.DS_Store`) are ignored; folders with invalid names are reported and skipped.
fn collection_folders(user_folder: &Path) -> Vec<(String, PathBuf)> {
    let entries = match fs::read_dir(user_folder) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => {
            log_error!("cannot read {}: {e}", user_folder.display());
            return Vec::new();
        }
    };
    let mut folders = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        match entry.file_name().to_str().filter(|name| check_name(name).is_ok()) {
            Some(name) => folders.push((name.to_owned(), path)),
            None => log_warn!("skipping {}: not a valid collection name", path.display()),
        }
    }
    folders.sort();
    folders
}

/// Locks the data folder for as long as the returned file is kept. A second
/// server on the same folder stops at once instead of corrupting the indexes,
/// since TurboVec allows only one process to save a file. The operating system
/// releases the lock when the process ends, even after a crash.
pub fn lock_data_folder(data: &Path) -> Result<File> {
    let path = data.join(LOCK_FILE);
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => {
            bail!("another retrieval-server is already using {}", data.display())
        }
        Err(TryLockError::Error(e)) => {
            Err(e).with_context(|| format!("cannot lock {}", path.display()))
        }
    }
}
