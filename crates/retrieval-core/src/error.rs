use std::path::Path;

/// Everything that can go wrong in the library. Each phase adds the variants it needs.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("embedding failed: {0}")]
    Embedding(String),

    #[error("vector store problem: {0}")]
    VectorStore(String),

    /// No usable reply: connection problems, timeouts and unreadable responses.
    #[error("request to the embedding service failed")]
    Request(#[from] reqwest::Error),

    #[error("cannot read or write {path}")]
    File {
        path: String,
        source: std::io::Error,
    },

    /// Data sent by a caller breaks a rule, for example a chunk without text.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// The caller expected another version of a chunk. Version 0 means "does not exist".
    #[error("chunk {chunk_id} has version {current}, not the expected {expected}")]
    VersionConflict {
        chunk_id: String,
        expected: u64,
        current: u64,
    },

    /// A collection that must not be used: made by another model, or its files disagree.
    #[error("collection unavailable: {0}")]
    Unavailable(String),
}

impl Error {
    pub(crate) fn file(path: &Path, source: std::io::Error) -> Self {
        Error::File {
            path: path.display().to_string(),
            source,
        }
    }
}
