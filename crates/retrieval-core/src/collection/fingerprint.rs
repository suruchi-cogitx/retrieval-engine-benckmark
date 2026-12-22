//! Checks that a collection is used with the model that made it.
//!
//! A model name can stay the same while the model changes, for example another
//! quantisation saved under the same file name. So each collection also stores
//! the vectors of a few fixed sentences, made through both the document path and
//! the query path. When the collection is opened, the same sentences are embedded
//! again and compared with cosine similarity.

use serde::{Deserialize, Serialize};

use crate::embedding::EmbeddingProvider;
use crate::error::Error;

/// Short, varied sentences: Linux, food, clothing, a question and a policy.
pub const SENTENCES: [&str; 5] = [
    "The kernel writes dirty pages back to disk when free memory runs low.",
    "Keep frozen vegetables at minus eighteen degrees Celsius or colder.",
    "This cotton shirt may shrink slightly after the first warm wash.",
    "How do I find which process is using the most memory?",
    "Items can be returned within thirty days with the original receipt.",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fingerprint {
    /// Stored with the vectors, so a later change to [`SENTENCES`] is detected.
    pub sentences: Vec<String>,
    /// One vector per sentence, from `embed_documents`.
    pub documents: Vec<Vec<f32>>,
    /// One vector per sentence, from `embed_query`.
    pub queries: Vec<Vec<f32>>,
}

/// Cosine similarity between two fingerprints, per sentence. 1 means identical.
#[derive(Debug, Clone, PartialEq)]
pub struct Similarity {
    pub documents: Vec<f64>,
    pub queries: Vec<f64>,
}

impl Similarity {
    /// The worst sentence on either path. This is what a threshold is compared with.
    pub fn lowest(&self) -> f64 {
        self.documents
            .iter()
            .chain(&self.queries)
            .copied()
            .fold(f64::INFINITY, f64::min)
    }
}

impl Fingerprint {
    /// Embeds [`SENTENCES`] through both paths of `provider`.
    pub async fn measure(provider: &dyn EmbeddingProvider) -> Result<Self, Error> {
        Self::measure_sentences(provider, &SENTENCES).await
    }

    pub async fn measure_sentences(
        provider: &dyn EmbeddingProvider,
        sentences: &[&str],
    ) -> Result<Self, Error> {
        if sentences.is_empty() {
            return Err(Error::InvalidInput("a fingerprint needs sentences".into()));
        }
        let documents = provider.embed_documents(sentences).await?;
        let mut queries = Vec::with_capacity(sentences.len());
        for sentence in sentences {
            queries.push(provider.embed_query(sentence).await?);
        }
        Ok(Self {
            sentences: sentences.iter().map(|s| s.to_string()).collect(),
            documents,
            queries,
        })
    }

    /// Dimensions of the vectors, or `None` if the fingerprint holds no vectors.
    pub fn dimensions(&self) -> Option<usize> {
        self.documents.first().map(Vec::len)
    }

    /// Compares two fingerprints of the same sentences.
    pub fn compare(&self, other: &Fingerprint) -> Result<Similarity, Error> {
        if self.sentences != other.sentences {
            return Err(Error::InvalidInput(
                "the fingerprints were made from different sentences".into(),
            ));
        }
        let pairs = |a: &[Vec<f32>], b: &[Vec<f32>]| -> Result<Vec<f64>, Error> {
            if a.len() != self.sentences.len() || b.len() != self.sentences.len() {
                return Err(Error::InvalidInput(
                    "a fingerprint does not have one vector per sentence".into(),
                ));
            }
            a.iter()
                .zip(b)
                .map(|(x, y)| {
                    cosine(x, y).ok_or_else(|| {
                        Error::InvalidInput(
                            "fingerprint vectors have different dimensions or length 0".into(),
                        )
                    })
                })
                .collect()
        };
        Ok(Similarity {
            documents: pairs(&self.documents, &other.documents)?,
            queries: pairs(&self.queries, &other.queries)?,
        })
    }
}

/// Cosine similarity, added up in `f64` so that tiny differences are not lost
/// to rounding. `None` if the lengths differ or a vector is all zeros.
pub fn cosine(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let (mut dot, mut aa, mut bb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 {
        return None;
    }
    Some(dot / (aa.sqrt() * bb.sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::mock::MockEmbeddingProvider;

    #[test]
    fn cosine_of_known_vectors() {
        assert_eq!(cosine(&[1.0, 0.0], &[2.0, 0.0]), Some(1.0));
        assert_eq!(cosine(&[1.0, 0.0], &[0.0, 1.0]), Some(0.0));
        assert_eq!(cosine(&[1.0], &[1.0, 0.0]), None);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), None);
    }

    #[tokio::test]
    async fn the_same_model_gives_the_same_fingerprint() {
        let provider = MockEmbeddingProvider::new(256);
        let first = Fingerprint::measure(&provider).await.unwrap();
        let second = Fingerprint::measure(&provider).await.unwrap();
        assert_eq!(first.documents.len(), SENTENCES.len());
        assert_eq!(first.dimensions(), Some(256));
        assert!(first.compare(&second).unwrap().lowest() > 0.999_999);
    }

    #[tokio::test]
    async fn the_lowest_sentence_is_reported() {
        let provider = MockEmbeddingProvider::new(256);
        let stored = Fingerprint::measure(&provider).await.unwrap();
        let mut changed = stored.clone();
        changed.queries[3][0] += 0.5;

        let similarity = stored.compare(&changed).unwrap();
        assert!(similarity.documents.iter().all(|&s| s > 0.999_999));
        assert!(similarity.lowest() < 0.99);
        assert_eq!(similarity.lowest(), similarity.queries[3]);
    }

    #[tokio::test]
    async fn fingerprints_of_other_sentences_cannot_be_compared() {
        let provider = MockEmbeddingProvider::new(64);
        let a = Fingerprint::measure(&provider).await.unwrap();
        let b = Fingerprint::measure_sentences(&provider, &["something else"])
            .await
            .unwrap();
        assert!(a.compare(&b).is_err());
    }
}
