//! Loads the chunks and questions, and checks them. It never changes them.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use retrieval_core::models::Chunk;
use serde::{Deserialize, Deserializer};
use sha2::{Digest, Sha256};

use crate::config::DatasetConfig;

/// One row of the ground-truth CSV. Columns not listed here are ignored.
#[derive(Debug, Deserialize)]
pub struct Question {
    pub question_id: String,
    pub question: String,
    /// The chunks that answer the question. The CSV separates them with `;`.
    #[serde(deserialize_with = "split_ids")]
    pub expected_chunk_ids: Vec<String>,
}

#[derive(Debug)]
pub struct Dataset {
    /// Fingerprint of the chunk file. Any change to the file changes it.
    pub sha256: String,
    pub chunks: Vec<Chunk>,
    pub questions: Vec<Question>,
}

impl Dataset {
    pub fn load(config: &DatasetConfig) -> Result<Self> {
        let chunk_bytes = read(&config.chunks)?;
        let dataset = Dataset {
            sha256: format!("{:x}", Sha256::digest(&chunk_bytes)),
            chunks: parse_chunks(&chunk_bytes)
                .with_context(|| format!("problem in {}", config.chunks.display()))?,
            questions: parse_questions(&read(&config.questions)?)
                .with_context(|| format!("problem in {}", config.questions.display()))?,
        };
        dataset.validate(config.expected_chunks, config.expected_questions)?;
        Ok(dataset)
    }

    fn validate(&self, expected_chunks: usize, expected_questions: usize) -> Result<()> {
        ensure!(
            self.chunks.len() == expected_chunks,
            "expected {expected_chunks} chunks, found {}",
            self.chunks.len()
        );
        ensure!(
            self.questions.len() == expected_questions,
            "expected {expected_questions} questions, found {}",
            self.questions.len()
        );

        let mut chunk_ids = HashSet::new();
        for chunk in &self.chunks {
            let id = &chunk.chunk_id;
            ensure!(chunk_ids.insert(id), "chunk {id} appears twice");
            ensure!(!chunk.text.trim().is_empty(), "chunk {id} has no text");
            ensure!(
                chunk.text.split_whitespace().count() == chunk.word_count,
                "chunk {id} has a wrong word_count"
            );
        }

        let mut question_ids = HashSet::new();
        for question in &self.questions {
            let id = &question.question_id;
            ensure!(question_ids.insert(id), "question {id} appears twice");
            ensure!(!question.question.trim().is_empty(), "question {id} has no text");
            ensure!(
                !question.expected_chunk_ids.is_empty(),
                "question {id} has no expected chunks"
            );
            for expected in &question.expected_chunk_ids {
                ensure!(
                    chunk_ids.contains(expected),
                    "question {id} expects chunk {expected}, which does not exist"
                );
            }
        }
        Ok(())
    }
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))
}

fn parse_chunks(json: &[u8]) -> Result<Vec<Chunk>> {
    Ok(serde_json::from_slice(json)?)
}

fn parse_questions(bytes: &[u8]) -> Result<Vec<Question>> {
    let mut questions = Vec::new();
    for row in csv::Reader::from_reader(bytes).deserialize() {
        questions.push(row?);
    }
    Ok(questions)
}

fn split_ids<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    let text = String::deserialize(deserializer)?;
    Ok(text
        .split(';')
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHUNKS: &str = r#"[
        {"chunk_id": "A", "document_id": "D", "filename": "d.md", "format": "md",
         "chunk_index": 0, "start_word": 0, "end_word": 2, "word_count": 2, "text": "disk full"},
        {"chunk_id": "B", "document_id": "D", "filename": "d.md", "format": "md",
         "chunk_index": 1, "start_word": 2, "end_word": 5, "word_count": 3, "text": "swap is low"}
    ]"#;
    const QUESTIONS: &str = "question_id,domain,question,expected_chunk_ids\n\
                             Q1,linux,\"Disk, or swap?\",A;B\n";

    /// Loads the small dataset above and returns the validation result.
    fn check(chunks: &str, questions: &str) -> Result<Dataset> {
        let dataset = Dataset {
            sha256: String::new(),
            chunks: parse_chunks(chunks.as_bytes())?,
            questions: parse_questions(questions.as_bytes())?,
        };
        dataset.validate(2, 1)?;
        Ok(dataset)
    }

    #[test]
    fn valid_dataset_is_loaded() {
        let dataset = check(CHUNKS, QUESTIONS).unwrap();
        assert_eq!(dataset.chunks[1].text, "swap is low");
        assert_eq!(dataset.questions[0].question, "Disk, or swap?");
        assert_eq!(dataset.questions[0].expected_chunk_ids, ["A", "B"]);
    }

    #[test]
    fn repeated_chunk_id_is_rejected() {
        let chunks = CHUNKS.replace(r#""chunk_id": "B""#, r#""chunk_id": "A""#);
        let error = check(&chunks, QUESTIONS).unwrap_err();
        assert_eq!(error.to_string(), "chunk A appears twice");
    }

    #[test]
    fn wrong_word_count_is_rejected() {
        let chunks = CHUNKS.replace("swap is low", "swap is very low");
        let error = check(&chunks, QUESTIONS).unwrap_err();
        assert_eq!(error.to_string(), "chunk B has a wrong word_count");
    }

    #[test]
    fn unknown_expected_chunk_is_rejected() {
        let questions = QUESTIONS.replace("A;B", "A;X");
        let error = check(CHUNKS, &questions).unwrap_err();
        assert_eq!(
            error.to_string(),
            "question Q1 expects chunk X, which does not exist"
        );
    }
}
