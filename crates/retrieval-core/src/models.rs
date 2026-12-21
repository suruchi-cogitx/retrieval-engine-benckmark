//! Data types shared by every part of the library.

use serde::Deserialize;

/// One piece of a document: the unit that is embedded, stored and retrieved.
#[derive(Debug, Clone, Deserialize)]
pub struct Chunk {
    pub chunk_id: String,
    pub document_id: String,
    pub filename: String,
    pub format: String,
    /// Position of this chunk within its document, from 0.
    pub chunk_index: usize,
    /// First word in the document. Included.
    pub start_word: usize,
    /// Last word in the document. Not included.
    pub end_word: usize,
    pub word_count: usize,
    pub text: String,
}
