//! Load test: several workers search at the same time. Each worker asks its
//! next question as soon as its previous answer arrives, for a fixed time.
//!
//! The pipeline is shared by every worker: the core's embedding providers and
//! vector stores are `Send + Sync`, so no lock is needed here.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use retrieval_core::pipeline::RetrievalPipeline;
use serde::{Deserialize, Serialize};

use crate::evaluation::percentile;

/// A search without an answer by then counts as an error. The same limit as
/// the server's search timeout.
pub const TIMEOUT: Duration = Duration::from_secs(10);

/// A worker stops after this many errors in a row, so that a stopped
/// llama-server does not produce thousands of instant errors.
const MAX_ERRORS_IN_A_ROW: usize = 20;

pub struct Question {
    pub id: String,
    pub text: String,
}

/// One search made during the measurement.
#[derive(Debug, Serialize)]
pub struct Request {
    pub worker: usize,
    pub question_id: String,
    /// When it started, counted from the start of the measurement.
    pub started_ms: f64,
    /// Including any waiting inside llama-server for a free slot or the GPU.
    pub total_ms: f64,
    pub embedding_ms: Option<f64>,
    pub search_ms: Option<f64>,
    pub error: Option<String>,
    /// Chunk IDs and scores, best first. Kept for the comparison, not saved.
    #[serde(skip)]
    pub found: Vec<(String, f32)>,
}

/// Runs `workers` workers for `duration`, after one uncounted warm-up search
/// per worker. Returns every request and the time until the last one ended.
pub async fn run(
    pipeline: Arc<RetrievalPipeline>,
    questions: Arc<Vec<Question>>,
    workers: usize,
    duration: Duration,
    top_k: usize,
) -> Result<(Vec<Request>, Duration)> {
    let mut warmups = Vec::new();
    for worker in 0..workers {
        let (pipeline, questions) = (pipeline.clone(), questions.clone());
        warmups.push(tokio::spawn(async move {
            let question = &questions[worker % questions.len()];
            pipeline.search(&question.text, top_k).await.map(drop)
        }));
    }
    for warmup in warmups {
        warmup.await.context("a warm-up search stopped")??;
    }

    let start = Instant::now();
    let mut handles = Vec::new();
    for worker in 0..workers {
        let (pipeline, questions) = (pipeline.clone(), questions.clone());
        handles.push(tokio::spawn(async move {
            let mut requests = Vec::new();
            // Workers start at different questions, so they do not ask the same one together.
            let mut next = worker * questions.len() / workers;
            let mut errors_in_a_row = 0;
            while start.elapsed() < duration && errors_in_a_row < MAX_ERRORS_IN_A_ROW {
                let question = &questions[next % questions.len()];
                next += 1;
                let started = start.elapsed();
                let outcome =
                    tokio::time::timeout(TIMEOUT, pipeline.search(&question.text, top_k)).await;
                let mut request = Request {
                    worker,
                    question_id: question.id.clone(),
                    started_ms: ms(started),
                    total_ms: ms(start.elapsed() - started),
                    embedding_ms: None,
                    search_ms: None,
                    error: None,
                    found: Vec::new(),
                };
                match outcome {
                    Ok(Ok(response)) => {
                        errors_in_a_row = 0;
                        request.embedding_ms = Some(ms(response.embedding_time));
                        request.search_ms = Some(ms(response.search_time));
                        request.found = response
                            .hits
                            .into_iter()
                            .map(|hit| (hit.chunk_id, hit.score))
                            .collect();
                    }
                    Ok(Err(error)) => {
                        errors_in_a_row += 1;
                        request.error = Some(error.to_string());
                    }
                    Err(_) => {
                        errors_in_a_row += 1;
                        request.error = Some(format!("no answer within {} s", TIMEOUT.as_secs()));
                    }
                }
                requests.push(request);
            }
            requests
        }));
    }

    let mut requests = Vec::new();
    for handle in handles {
        requests.extend(handle.await.context("a load test worker stopped")?);
    }
    Ok((requests, start.elapsed()))
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Latency {
    pub mean: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

/// `None` when there are no values, for example when every request failed.
pub fn latency(mut values: Vec<f64>) -> Option<Latency> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(Latency {
        mean: values.iter().sum::<f64>() / values.len() as f64,
        p50: percentile(&values, 0.50),
        p95: percentile(&values, 0.95),
        p99: percentile(&values, 0.99),
        max: values[values.len() - 1],
    })
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub workers: usize,
    /// From the start of the measurement until the last request ended.
    pub seconds: f64,
    pub completed: usize,
    pub errors: usize,
    /// Completed searches per second.
    pub per_second: f64,
    /// Successful requests only.
    pub total_ms: Option<Latency>,
    pub embedding_ms: Option<Latency>,
    pub search_ms: Option<Latency>,
}

pub fn summarize(requests: &[Request], workers: usize, elapsed: Duration) -> Summary {
    let ok: Vec<&Request> = requests.iter().filter(|r| r.error.is_none()).collect();
    let seconds = elapsed.as_secs_f64();
    Summary {
        workers,
        seconds,
        completed: ok.len(),
        errors: requests.len() - ok.len(),
        per_second: ok.len() as f64 / seconds,
        total_ms: latency(ok.iter().map(|r| r.total_ms).collect()),
        embedding_ms: latency(ok.iter().filter_map(|r| r.embedding_ms).collect()),
        search_ms: latency(ok.iter().filter_map(|r| r.search_ms).collect()),
    }
}

/// The parts of a saved evaluation (see `evaluate`) that the comparison needs.
#[derive(Deserialize)]
pub struct SavedEvaluation {
    pub pipeline: String,
    pub dataset_sha256: String,
    pub top_k: usize,
    pub questions: Vec<SavedQuestion>,
}

#[derive(Deserialize)]
pub struct SavedQuestion {
    pub question_id: String,
    pub found: Vec<SavedFound>,
}

#[derive(Deserialize)]
pub struct SavedFound {
    pub chunk_id: String,
    pub score: f32,
}

/// How the rankings under load compare with the same questions asked one at a time.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Comparison {
    /// Same chunks in the same order.
    pub identical: usize,
    /// Same chunks, another order.
    pub different_order: usize,
    /// At least one chunk differs.
    pub different_chunks: usize,
    /// Largest score change of a chunk found in both.
    pub largest_score_difference: f32,
}

pub fn compare(requests: &[Request], baseline: &SavedEvaluation) -> Comparison {
    let expected: HashMap<&str, &[SavedFound]> = baseline
        .questions
        .iter()
        .map(|q| (q.question_id.as_str(), q.found.as_slice()))
        .collect();
    let mut comparison = Comparison::default();
    for request in requests.iter().filter(|r| r.error.is_none()) {
        let Some(saved) = expected.get(request.question_id.as_str()) else {
            continue;
        };
        let same_order = saved.len() == request.found.len()
            && saved
                .iter()
                .zip(&request.found)
                .all(|(s, (id, _))| &s.chunk_id == id);
        let same_set = saved.len() == request.found.len()
            && saved
                .iter()
                .all(|s| request.found.iter().any(|(id, _)| &s.chunk_id == id));
        if same_order {
            comparison.identical += 1;
        } else if same_set {
            comparison.different_order += 1;
        } else {
            comparison.different_chunks += 1;
        }
        for s in saved.iter() {
            if let Some((_, score)) = request.found.iter().find(|(id, _)| &s.chunk_id == id) {
                let difference = (score - s.score).abs();
                comparison.largest_score_difference =
                    comparison.largest_score_difference.max(difference);
            }
        }
    }
    comparison
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(question_id: &str, found: &[(&str, f32)], error: Option<&str>) -> Request {
        Request {
            worker: 0,
            question_id: question_id.into(),
            started_ms: 0.0,
            total_ms: 10.0,
            embedding_ms: Some(9.0),
            search_ms: Some(1.0),
            error: error.map(String::from),
            found: found.iter().map(|(id, s)| (id.to_string(), *s)).collect(),
        }
    }

    fn baseline() -> SavedEvaluation {
        let found = |ids: &[(&str, f32)]| {
            ids.iter()
                .map(|(id, score)| SavedFound {
                    chunk_id: id.to_string(),
                    score: *score,
                })
                .collect()
        };
        SavedEvaluation {
            pipeline: "p".into(),
            dataset_sha256: "s".into(),
            top_k: 2,
            questions: vec![
                SavedQuestion {
                    question_id: "Q1".into(),
                    found: found(&[("A", 0.9), ("B", 0.8)]),
                },
                SavedQuestion {
                    question_id: "Q2".into(),
                    found: found(&[("C", 0.7), ("D", 0.6)]),
                },
            ],
        }
    }

    #[test]
    fn comparison_sorts_rankings_into_three_kinds() {
        let requests = [
            request("Q1", &[("A", 0.9), ("B", 0.8)], None),
            request("Q1", &[("B", 0.85), ("A", 0.84)], None),
            request("Q2", &[("C", 0.7), ("X", 0.65)], None),
            request("Q2", &[], Some("timeout")), // errors are not compared
        ];
        let comparison = compare(&requests, &baseline());
        assert_eq!(comparison.identical, 1);
        assert_eq!(comparison.different_order, 1);
        assert_eq!(comparison.different_chunks, 1);
        assert!((comparison.largest_score_difference - 0.06).abs() < 1e-6); // A: 0.9 against 0.84
    }

    #[test]
    fn summary_counts_errors_apart() {
        let requests = [
            request("Q1", &[], None),
            request("Q1", &[], None),
            request("Q2", &[], Some("timeout")),
        ];
        let summary = summarize(&requests, 2, Duration::from_secs(2));
        assert_eq!(summary.completed, 2);
        assert_eq!(summary.errors, 1);
        assert_eq!(summary.per_second, 1.0);
        assert_eq!(summary.total_ms.unwrap().p99, 10.0);
    }

    #[test]
    fn latency_of_no_values_is_none() {
        assert_eq!(latency(Vec::new()), None);
        let one_to_hundred = latency((1..=100).map(f64::from).collect()).unwrap();
        assert_eq!(one_to_hundred.p50, 50.0);
        assert_eq!(one_to_hundred.p99, 99.0);
        assert_eq!(one_to_hundred.mean, 50.5);
    }
}
