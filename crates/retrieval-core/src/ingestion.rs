//! Embeds chunks and saves the vectors, so an interrupted run can continue.
//!
//! A folder holds two files:
//! - `manifest.json`: what the vectors were made with.
//! - `vectors.f32`: the numbers alone, in the same order as the chunks.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::embedding::EmbeddingProvider;
use crate::error::Error;
use crate::models::Chunk;

const MANIFEST_FILE: &str = "manifest.json";
const VECTORS_FILE: &str = "vectors.f32";

/// Vectors may only be reused or extended if all of this is unchanged.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingManifest {
    pub model: String,
    pub dimensions: usize,
    pub document_prefix: String,
    pub dataset_sha256: String,
}

/// Embeds the chunks that are not in `folder` yet. Returns how many were added.
/// `on_progress` receives the total number of saved vectors after each batch.
pub async fn embed_chunks(
    provider: &dyn EmbeddingProvider,
    chunks: &[Chunk],
    dataset_sha256: &str,
    folder: &Path,
    batch_size: usize,
    mut on_progress: impl FnMut(usize),
) -> Result<usize, Error> {
    let manifest = EmbeddingManifest {
        model: provider.model().into(),
        dimensions: provider.dimensions(),
        document_prefix: provider.document_prefix().into(),
        dataset_sha256: dataset_sha256.into(),
    };
    fs::create_dir_all(folder).map_err(|e| Error::file(folder, e))?;
    check_or_create_manifest(&manifest, &folder.join(MANIFEST_FILE))?;

    let path = folder.join(VECTORS_FILE);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| Error::file(&path, e))?;

    // The file size shows how many vectors are complete. A half-written one is removed.
    let vector_bytes = (manifest.dimensions * size_of::<f32>()) as u64;
    let file_bytes = file.metadata().map_err(|e| Error::file(&path, e))?.len();
    let mut saved = (file_bytes / vector_bytes) as usize;
    file.set_len(saved as u64 * vector_bytes)
        .map_err(|e| Error::file(&path, e))?;

    let remaining = chunks.get(saved..).unwrap_or_default();
    for batch in remaining.chunks(batch_size) {
        let texts: Vec<&str> = batch.iter().map(|chunk| chunk.text.as_str()).collect();
        let vectors = provider.embed_documents(&texts).await?;
        let bytes: Vec<u8> = vectors
            .iter()
            .flatten()
            .flat_map(|number| number.to_le_bytes())
            .collect();
        file.write_all(&bytes).map_err(|e| Error::file(&path, e))?;
        saved += batch.len();
        on_progress(saved);
    }
    Ok(remaining.len())
}

fn check_or_create_manifest(manifest: &EmbeddingManifest, path: &Path) -> Result<(), Error> {
    if !path.exists() {
        let json = serde_json::to_vec_pretty(manifest).map_err(|e| Error::file(path, e.into()))?;
        return fs::write(path, json).map_err(|e| Error::file(path, e));
    }
    let json = fs::read(path).map_err(|e| Error::file(path, e))?;
    let saved: EmbeddingManifest =
        serde_json::from_slice(&json).map_err(|e| Error::file(path, e.into()))?;
    if &saved != manifest {
        return Err(Error::InvalidConfig(format!(
            "{} describes different embeddings.\nSaved: {saved:?}\nNow:   {manifest:?}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::embedding::mock::MockEmbeddingProvider;

    fn chunks() -> Vec<Chunk> {
        ["disk is full", "swap is low", "red shirt"]
            .into_iter()
            .enumerate()
            .map(|(index, text)| Chunk {
                chunk_id: format!("C{index}"),
                document_id: "D".into(),
                filename: "d.md".into(),
                format: "md".into(),
                chunk_index: index,
                start_word: 0,
                end_word: 0,
                word_count: 0,
                text: text.into(),
            })
            .collect()
    }

    /// An empty folder that no other test uses.
    fn test_folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("ingestion-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        folder
    }

    async fn embed(chunks: &[Chunk], dataset: &str, folder: &Path) -> Result<usize, Error> {
        let provider = MockEmbeddingProvider::new(16);
        embed_chunks(&provider, chunks, dataset, folder, 2, |_| {}).await
    }

    #[tokio::test]
    async fn interrupted_run_continues_with_the_same_result() {
        let (whole, interrupted) = (test_folder("whole"), test_folder("interrupted"));
        assert_eq!(embed(&chunks(), "data", &whole).await.unwrap(), 3);

        // Stop after two chunks, with part of the third vector already written.
        assert_eq!(embed(&chunks()[..2], "data", &interrupted).await.unwrap(), 2);
        let path = interrupted.join(VECTORS_FILE);
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(embed(&chunks(), "data", &interrupted).await.unwrap(), 1);

        let expected = fs::read(whole.join(VECTORS_FILE)).unwrap();
        assert_eq!(fs::read(&path).unwrap(), expected);
        assert_eq!(expected.len(), 3 * 16 * 4);
        fs::remove_dir_all(whole).unwrap();
        fs::remove_dir_all(interrupted).unwrap();
    }

    #[tokio::test]
    async fn vectors_of_another_dataset_are_not_mixed() {
        let folder = test_folder("mixed");
        embed(&chunks(), "old data", &folder).await.unwrap();
        let result = embed(&chunks(), "new data", &folder).await;
        fs::remove_dir_all(folder).unwrap();
        assert!(matches!(result, Err(Error::InvalidConfig(_))));
    }
}
