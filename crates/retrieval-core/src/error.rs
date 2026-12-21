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
}

impl Error {
    pub(crate) fn file(path: &Path, source: std::io::Error) -> Self {
        Error::File {
            path: path.display().to_string(),
            source,
        }
    }
}
