mod config;
mod dataset;

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use retrieval_core::collection::{EmbeddingSettings, Fingerprint};
use retrieval_core::config::PipelineConfig;
use retrieval_core::pipeline::RetrievalPipeline;
use retrieval_core::{embedding, ingestion};
use serde::{Deserialize, Serialize};

use config::BenchmarkConfig;
use dataset::Dataset;

#[derive(Parser)]
struct Cli {
    /// Settings file, for example config/benchmark-v2.toml
    #[arg(long, global = true, default_value = "config/benchmark.toml")]
    config: PathBuf,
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
    /// Embed the fixed fingerprint sentences and save the vectors
    Fingerprint {
        #[arg(long)]
        pipeline: String,
        /// File to create, for example artifacts/fingerprints/bf16-run1.json
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare two saved fingerprints, sentence by sentence
    CompareFingerprints { first: PathBuf, second: PathBuf },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = BenchmarkConfig::load(&cli.config)?;

    match cli.command {
        Command::Validate => load_dataset(&config).map(drop),
        Command::Embed {
            pipeline,
            limit,
            batch_size,
        } => embed(&config, &load_dataset(&config)?, &pipeline, limit, batch_size).await,
        Command::Index { pipeline } => index(&config, &load_dataset(&config)?, &pipeline),
        Command::Search { pipeline, question } => {
            search(&config, &load_dataset(&config)?, &pipeline, &question).await
        }
        Command::Fingerprint { pipeline, out } => fingerprint(&config, &pipeline, &out).await,
        Command::CompareFingerprints { first, second } => compare_fingerprints(&first, &second),
    }
}

/// The fingerprint commands do not need the dataset, so only the others load it.
fn load_dataset(config: &BenchmarkConfig) -> Result<Dataset> {
    let dataset = Dataset::load(&config.dataset)?;
    println!(
        "Dataset is valid: {} chunks, {} questions",
        dataset.chunks.len(),
        dataset.questions.len()
    );
    Ok(dataset)
}

/// What `fingerprint` saves: the settings, so files of different models are recognised.
#[derive(Serialize, Deserialize)]
struct FingerprintFile {
    embedding: EmbeddingSettings,
    fingerprint: Fingerprint,
}

async fn fingerprint(config: &BenchmarkConfig, pipeline: &str, out: &Path) -> Result<()> {
    ensure!(!out.exists(), "{} already exists", out.display());
    let settings = pipeline_settings(config, pipeline)?;
    let provider = embedding::connect(&settings.embedding).await?;
    let file = FingerprintFile {
        embedding: EmbeddingSettings::of(provider.as_ref()),
        fingerprint: Fingerprint::measure(provider.as_ref()).await?,
    };

    if let Some(folder) = out.parent() {
        std::fs::create_dir_all(folder)
            .with_context(|| format!("cannot create {}", folder.display()))?;
    }
    std::fs::write(out, serde_json::to_vec_pretty(&file)?)
        .with_context(|| format!("cannot write {}", out.display()))?;
    println!(
        "Model: {}\nSaved {} sentences, as documents and as queries, to {}",
        file.embedding.model,
        file.fingerprint.sentences.len(),
        out.display()
    );
    Ok(())
}

fn compare_fingerprints(first: &Path, second: &Path) -> Result<()> {
    let read = |path: &Path| -> Result<FingerprintFile> {
        let bytes =
            std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        serde_json::from_slice(&bytes).with_context(|| format!("problem in {}", path.display()))
    };
    let (a, b) = (read(first)?, read(second)?);
    println!("First:  {} ({})", a.embedding.model, first.display());
    println!("Second: {} ({})", b.embedding.model, second.display());
    if a.embedding != b.embedding {
        println!("Note: the embedding settings differ.");
    }

    let similarity = a.fingerprint.compare(&b.fingerprint)?;
    // 1 - similarity is easier to read than a row of nines.
    println!("\n{:>22} {:>22}  sentence", "document (1 - cos)", "query (1 - cos)");
    for (i, sentence) in a.fingerprint.sentences.iter().enumerate() {
        let (d, q) = (similarity.documents[i], similarity.queries[i]);
        println!(
            "{d:.9} ({:>8.1e}) {q:.9} ({:>8.1e})  {sentence}",
            1.0 - d,
            1.0 - q
        );
    }
    let lowest = similarity.lowest();
    println!("\nLowest similarity: {lowest:.9} (1 - cos = {:.1e})", 1.0 - lowest);
    Ok(())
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
    let folder = embeddings_folder(config, pipeline);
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
        &embeddings_folder(config, pipeline),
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

/// Shared with another pipeline when `embeddings_from` says so.
fn embeddings_folder(config: &BenchmarkConfig, pipeline: &str) -> PathBuf {
    Path::new("artifacts")
        .join(config.embeddings_source(pipeline))
        .join("embeddings")
}

fn index_folder(pipeline: &str, settings: &PipelineConfig) -> PathBuf {
    Path::new("artifacts")
        .join(pipeline)
        .join("indexes")
        .join(settings.vector_store.name())
}
