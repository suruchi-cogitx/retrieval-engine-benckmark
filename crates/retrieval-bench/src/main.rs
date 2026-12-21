mod config;
mod dataset;

use std::path::Path;

use config::BenchmarkConfig;
use dataset::Dataset;

fn main() -> anyhow::Result<()> {
    let config = BenchmarkConfig::load(Path::new("config/benchmark.toml"))?;
    println!("Top K: {}", config.top_k);
    for name in config.pipelines.keys() {
        println!("Pipeline: {name}");
    }

    let dataset = Dataset::load(&config.dataset)?;
    println!(
        "\nDataset is valid: {} chunks, {} questions",
        dataset.chunks.len(),
        dataset.questions.len()
    );

    // Show one example, to confirm the fields were read correctly.
    let question = &dataset.questions[0];
    println!("\n{}: {}", question.question_id, question.question);
    for chunk in &dataset.chunks {
        if question.expected_chunk_ids.contains(&chunk.chunk_id) {
            println!("Expected {}: {}", chunk.chunk_id, chunk.text);
        }
    }
    Ok(())
}
