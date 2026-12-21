mod config;
mod dataset;

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use retrieval_core::config::PipelineConfig;
use retrieval_core::pipeline::RetrievalPipeline;
use retrieval_core::{embedding, ingestion};

use config::BenchmarkConfig;
use dataset::Dataset;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// PIPELINE is the name of a pipeline in config/benchmark.toml.
#[derive(Subcommand)]
enum Command {
    /// Check the dataset
    Validate,
    /// Embed the chunks and save the vectors. Run it again to continue
    Embed {
        #[arg(long)]
        pipeline: String,
        /// Only embed the first N chunks
        #[arg(long)]
        limit: Option<usize>,
        /// Texts per request
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
    },
    /// Build the index from the saved vectors, replacing an earlier one
    Index {
        #[arg(long)]
        pipeline: String,
    },
    /// Search the index with one question
    Search {
        #[arg(long)]
        pipeline: String,
        question: String,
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
        Command::Index { pipeline } => index(&config, &dataset, &pipeline),
        Command::Search { pipeline, question } => {
            search(&config, &dataset, &pipeline, &question).await
        }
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
    let settings = pipeline_settings(config, pipeline)?;
    let provider = embedding::connect(&settings.embedding).await?;
    println!("Model: {}", provider.model());

    let total = limit.unwrap_or(usize::MAX).min(dataset.chunks.len());
    let folder = embeddings_folder(pipeline);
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

fn index(config: &BenchmarkConfig, dataset: &Dataset, pipeline: &str) -> Result<()> {
    let settings = pipeline_settings(config, pipeline)?;
    let folder = index_folder(pipeline, settings);
    let start = Instant::now();
    let count = ingestion::build_index(
        &settings.vector_store,
        &dataset.chunks,
        &dataset.sha256,
        &embeddings_folder(pipeline),
        &folder,
    )?;
    println!(
        "Indexed {count} of {} chunks in {:.2} s: {}",
        dataset.chunks.len(),
        start.elapsed().as_secs_f64(),
        folder.display()
    );
    Ok(())
}

async fn search(
    config: &BenchmarkConfig,
    dataset: &Dataset,
    name: &str,
    question: &str,
) -> Result<()> {
    let settings = pipeline_settings(config, name)?;
    let pipeline = RetrievalPipeline::open(settings, &index_folder(name, settings)).await?;
    println!("Searching {} indexed chunks", pipeline.indexed_chunks());

    let response = pipeline.search(question, config.top_k).await?;
    println!(
        "Embedding: {:.2} ms, search: {:.3} ms\n",
        response.embedding_time.as_secs_f64() * 1000.0,
        response.search_time.as_secs_f64() * 1000.0
    );
    for (position, hit) in response.hits.iter().enumerate() {
        let chunk = dataset.chunks.iter().find(|c| c.chunk_id == hit.chunk_id);
        let text = chunk.map_or("(not in the dataset)", |c| c.text.as_str());
        let preview: String = text.chars().take(110).collect();
        println!(
            "{:>2}. {:.3}  {}  {preview}",
            position + 1,
            hit.score,
            hit.chunk_id
        );
    }
    Ok(())
}

fn pipeline_settings<'a>(config: &'a BenchmarkConfig, name: &str) -> Result<&'a PipelineConfig> {
    config
        .pipelines
        .get(name)
        .with_context(|| format!("config/benchmark.toml has no pipeline {name}"))
}

fn embeddings_folder(pipeline: &str) -> PathBuf {
    Path::new("artifacts").join(pipeline).join("embeddings")
}

fn index_folder(pipeline: &str, settings: &PipelineConfig) -> PathBuf {
    Path::new("artifacts")
        .join(pipeline)
        .join("indexes")
        .join(settings.vector_store.name())
}
