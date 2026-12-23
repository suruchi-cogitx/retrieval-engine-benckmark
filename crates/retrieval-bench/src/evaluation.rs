//! Scores search results against the expected chunks: whether they were found,
//! how high they ranked, and how long each search took. Needs no model, so it
//! is tested on its own.

use std::collections::BTreeMap;

use serde::Serialize;

/// The outcome of one question.
#[derive(Debug, Serialize)]
pub struct QuestionResult {
    pub question_id: String,
    pub domain: String,
    pub expected_chunk_ids: Vec<String>,
    /// Best first.
    pub found: Vec<Found>,
    pub embedding_ms: f64,
    pub search_ms: f64,
}

#[derive(Debug, Serialize)]
pub struct Found {
    pub chunk_id: String,
    pub score: f32,
}

impl QuestionResult {
    /// Position, from 1, of the first expected chunk. `None` if none was returned.
    pub fn first_rank(&self) -> Option<usize> {
        self.found
            .iter()
            .position(|found| self.expected_chunk_ids.contains(&found.chunk_id))
            .map(|position| position + 1)
    }

    /// Share of the expected chunks that are among the first `k` results.
    /// Differs from a hit only for questions that need more than one chunk.
    pub fn recall_at(&self, k: usize) -> f64 {
        let first_k = &self.found[..k.min(self.found.len())];
        let found = self
            .expected_chunk_ids
            .iter()
            .filter(|id| first_k.iter().any(|found| &found.chunk_id == *id))
            .count();
        found as f64 / self.expected_chunk_ids.len() as f64
    }
}

/// Figures for a group of questions.
#[derive(Debug, Serialize)]
pub struct Summary {
    pub questions: usize,
    /// For each cutoff k: questions with at least one expected chunk in the first k.
    pub hits_at: BTreeMap<usize, usize>,
    /// Average share of the expected chunks found in all results (top_k).
    pub recall: f64,
    /// Mean reciprocal rank: the average of 1 / rank of the first expected
    /// chunk, counting 0 when it is missing. 1.0 means always first.
    pub mrr: f64,
    pub embedding_ms: Timing,
    pub search_ms: Timing,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Timing {
    pub median: f64,
    pub p95: f64,
    pub max: f64,
}

/// All questions together, and each domain on its own.
#[derive(Debug, Serialize)]
pub struct Report {
    pub all: Summary,
    pub by_domain: BTreeMap<String, Summary>,
}

/// The cutoffs reported: 1, 5 and top_k, without repeats or values above top_k.
pub fn cutoffs(top_k: usize) -> Vec<usize> {
    let mut cutoffs: Vec<usize> = [1, 5, top_k].into_iter().filter(|k| *k <= top_k).collect();
    cutoffs.sort();
    cutoffs.dedup();
    cutoffs
}

impl Report {
    /// `results` must not be empty.
    pub fn new(results: &[QuestionResult], top_k: usize) -> Self {
        let mut domains: BTreeMap<String, Vec<&QuestionResult>> = BTreeMap::new();
        for result in results {
            domains.entry(result.domain.clone()).or_default().push(result);
        }
        let all: Vec<&QuestionResult> = results.iter().collect();
        Report {
            all: summarize(&all, top_k),
            by_domain: domains
                .into_iter()
                .map(|(domain, group)| (domain, summarize(&group, top_k)))
                .collect(),
        }
    }
}

/// `results` must not be empty.
fn summarize(results: &[&QuestionResult], top_k: usize) -> Summary {
    let count = results.len();
    let hits_at = cutoffs(top_k)
        .into_iter()
        .map(|k| {
            let hits = results
                .iter()
                .filter(|r| r.first_rank().is_some_and(|rank| rank <= k))
                .count();
            (k, hits)
        })
        .collect();
    let reciprocal: f64 = results
        .iter()
        .filter_map(|r| r.first_rank())
        .map(|rank| 1.0 / rank as f64)
        .sum();
    let recall: f64 = results.iter().map(|r| r.recall_at(top_k)).sum();

    Summary {
        questions: count,
        hits_at,
        recall: recall / count as f64,
        mrr: reciprocal / count as f64,
        embedding_ms: timing(results.iter().map(|r| r.embedding_ms).collect()),
        search_ms: timing(results.iter().map(|r| r.search_ms).collect()),
    }
}

/// `values` must not be empty.
fn timing(mut values: Vec<f64>) -> Timing {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let median = if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    };
    Timing {
        median,
        p95: percentile(&values, 0.95),
        max: values[n - 1],
    }
}

/// Nearest rank: the smallest value with at least `fraction` of the values at
/// or below it. `sorted` must be sorted and not empty.
pub fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let rank = (fraction * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(domain: &str, expected: &[&str], found: &[&str], ms: f64) -> QuestionResult {
        QuestionResult {
            question_id: "Q".into(),
            domain: domain.into(),
            expected_chunk_ids: expected.iter().map(|id| id.to_string()).collect(),
            found: found
                .iter()
                .map(|id| Found {
                    chunk_id: id.to_string(),
                    score: 0.5,
                })
                .collect(),
            embedding_ms: ms,
            search_ms: ms / 10.0,
        }
    }

    #[test]
    fn rank_is_the_first_expected_chunk() {
        assert_eq!(result("a", &["B"], &["A", "B", "C"], 1.0).first_rank(), Some(2));
        assert_eq!(result("a", &["X"], &["A", "B"], 1.0).first_rank(), None);
    }

    #[test]
    fn recall_counts_each_expected_chunk() {
        let two = result("a", &["A", "D"], &["A", "B", "C", "D"], 1.0);
        assert_eq!(two.recall_at(2), 0.5);
        assert_eq!(two.recall_at(4), 1.0);
        // A cutoff above the number of results is not an error.
        assert_eq!(two.recall_at(10), 1.0);
    }

    #[test]
    fn cutoffs_never_exceed_top_k() {
        assert_eq!(cutoffs(10), [1, 5, 10]);
        assert_eq!(cutoffs(5), [1, 5]);
        assert_eq!(cutoffs(3), [1, 3]);
        assert_eq!(cutoffs(1), [1]);
    }

    #[test]
    fn report_scores_all_questions_and_each_domain() {
        let results = [
            result("linux", &["A"], &["A", "B"], 10.0),  // rank 1
            result("linux", &["B"], &["A", "B"], 20.0),  // rank 2
            result("retail", &["X"], &["A", "B"], 30.0), // not found
        ];
        let report = Report::new(&results, 2);

        assert_eq!(report.all.questions, 3);
        assert_eq!(report.all.hits_at, BTreeMap::from([(1, 1), (2, 2)]));
        assert!((report.all.mrr - 0.5).abs() < 1e-12); // (1 + 1/2 + 0) / 3
        assert!((report.all.recall - 2.0 / 3.0).abs() < 1e-12);

        assert_eq!(report.by_domain["linux"].questions, 2);
        assert!((report.by_domain["linux"].mrr - 0.75).abs() < 1e-12);
        assert_eq!(report.by_domain["retail"].hits_at[&2], 0);
    }

    #[test]
    fn timing_uses_median_and_nearest_rank_p95() {
        let values: Vec<f64> = (1..=20).map(f64::from).collect();
        let twenty = timing(values);
        assert_eq!(twenty.median, 10.5);
        assert_eq!(twenty.p95, 19.0); // 19 of 20 values are at or below it
        assert_eq!(twenty.max, 20.0);
        assert_eq!(timing(vec![7.0]).p95, 7.0);
    }
}
