mod config;
mod dataset;

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use retrieval_core::{embedding, ingestion};

use config::BenchmarkConfig;
use dataset::Dataset;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check the dataset
    Validate,
    /// Embed the chunks and save the vectors. Run it again to continue
    Embed {
        /// Name of a pipeline in config/benchmark.toml
        #[arg(long)]
        pipeline: String,
        /// Only embed the first N chunks
        #[arg(long)]
        limit: Option<usize>,
        /// Texts per request
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = BenchmarkConfig::load(Path::new("config/benchmark.toml"))?;
    let dataset = Dataset::load(&config.dataset)?;
    println!(
        "Dataset is valid: {} chunks, {} questions",
        dataset.chunks.len(),
        dataset.questions.len()
    );

    match cli.command {
        Command::Validate => Ok(()),
        Command::Embed {
            pipeline,
            limit,
            batch_size,
        } => embed(&config, &dataset, &pipeline, limit, batch_size).await,
    }
}

async fn embed(
    config: &BenchmarkConfig,
    dataset: &Dataset,
    pipeline: &str,
    limit: Option<usize>,
    batch_size: usize,
) -> Result<()> {
    ensure!(batch_size > 0, "batch size must be at least 1");
    let settings = config
        .pipelines
        .get(pipeline)
        .with_context(|| format!("config/benchmark.toml has no pipeline {pipeline}"))?;
    let provider = embedding::connect(&settings.embedding).await?;
    println!("Model: {}", provider.model());

    let total = limit.unwrap_or(usize::MAX).min(dataset.chunks.len());
    let folder = Path::new("artifacts").join(pipeline).join("embeddings");
    let start = Instant::now();
    let added = ingestion::embed_chunks(
        provider.as_ref(),
        &dataset.chunks[..total],
        &dataset.sha256,
        &folder,
        batch_size,
        |saved| eprint!("\r{saved} of {total} chunks"),
    )
    .await?;
    let seconds = start.elapsed().as_secs_f64();

    if added == 0 {
        println!("Nothing to do: these chunks are already embedded.");
        return Ok(());
    }
    println!(
        "\nEmbedded {added} chunks in {seconds:.1} s ({:.1} per second)",
        added as f64 / seconds
    );

    // Keep the timing, because the full run is too slow to repeat for every report.
    let run = serde_json::json!({
        "chunks": added,
        "seconds": seconds,
        "batch_size": batch_size,
    });
    let path = folder.join("runs.jsonl");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    writeln!(file, "{run}")?;
    Ok(())
}
