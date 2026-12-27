mod config;
mod dataset;
mod evaluation;
mod load;
mod resources;

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use resources::ResourceOptions;
use retrieval_core::collection::{EmbeddingSettings, Fingerprint};
use retrieval_core::config::{EmbeddingConfig, PipelineConfig};
use retrieval_core::ingestion::EmbeddingManifest;
use retrieval_core::pipeline::RetrievalPipeline;
use retrieval_core::{embedding, ingestion};
use serde::{Deserialize, Serialize};

use config::BenchmarkConfig;
use dataset::Dataset;
use evaluation::{Found, QuestionResult, Report, Summary};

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
    /// Ask every question, score the results and save them under artifacts/PIPELINE/evaluations
    Evaluate {
        #[arg(long)]
        pipeline: String,
        /// Also measure CPU, memory and GPU, and save them under artifacts/PIPELINE/resources
        #[arg(long)]
        resources: bool,
        #[command(flatten)]
        measure: ResourceOptions,
    },
    /// Search with several workers at once and measure throughput and latency
    Load {
        #[arg(long)]
        pipeline: String,
        /// Workers searching at the same time
        #[arg(long)]
        workers: usize,
        /// Seconds to measure, after one warm-up search per worker
        #[arg(long, default_value_t = 60)]
        seconds: u64,
        /// Evaluation to compare the rankings with. Default: the newest for this pipeline
        #[arg(long)]
        compare: Option<PathBuf>,
        /// Also measure CPU, memory and GPU, and save them under artifacts/PIPELINE/resources
        #[arg(long)]
        resources: bool,
        #[command(flatten)]
        measure: ResourceOptions,
    },
    /// Print one reading of CPU, memory and GPU, or sample for --seconds and save the samples
    Resources {
        #[arg(long)]
        pipeline: String,
        /// Sample for this many seconds, without a baseline (for measuring idle). 0: one reading
        #[arg(long, default_value_t = 0)]
        seconds: u64,
        #[command(flatten)]
        measure: ResourceOptions,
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
        Command::Evaluate {
            pipeline,
            resources,
            measure,
        } => {
            let dataset = load_dataset(&config)?;
            let measure = resources.then_some(&measure);
            evaluate(&config, &cli.config, &dataset, &pipeline, measure).await
        }
        Command::Load {
            pipeline,
            workers,
            seconds,
            compare,
            resources,
            measure,
        } => {
            let dataset = load_dataset(&config)?;
            let measure = resources.then_some(&measure);
            load_test(
                &config,
                &cli.config,
                &dataset,
                &pipeline,
                workers,
                seconds,
                compare,
                measure,
            )
            .await
        }
        Command::Resources {
            pipeline,
            seconds,
            measure,
        } => resources_command(&config, &pipeline, seconds, &measure).await,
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

/// Asks the questions one at a time, so the timings are of single searches,
/// not of searches competing with each other.
async fn evaluate(
    config: &BenchmarkConfig,
    config_path: &Path,
    dataset: &Dataset,
    name: &str,
    measure: Option<&ResourceOptions>,
) -> Result<()> {
    ensure!(!dataset.questions.is_empty(), "the dataset has no questions");
    let settings = pipeline_settings(config, name)?;
    // Started first, so a missing tool or llama-server stops the run before it begins.
    let mut monitor = match measure {
        Some(options) => Some(start_monitor(config, name, options)?),
        None => None,
    };
    let (pipeline, manifest) = open_checked(settings, dataset, name).await?;
    let top_k = config.top_k;
    println!(
        "Evaluating {name} ({}): {} questions, {} indexed chunks, top_k {top_k}, {} build",
        settings.vector_store.name(),
        dataset.questions.len(),
        pipeline.indexed_chunks(),
        resources::BUILD
    );

    // The baseline comes before the warm-up, so the warm-up's GPU use is not in it.
    if let Some(monitor) = monitor.as_mut() {
        measured_baseline(monitor, "evaluate").await?;
    }
    // The first request after llama-server starts is much slower (about 170 ms
    // against 20 ms), so one search is made first and not counted.
    pipeline.search(&dataset.questions[0].question, top_k).await?;
    if let Some(monitor) = monitor.as_mut() {
        monitor.open_stage("evaluate")?;
    }

    let mut results = Vec::with_capacity(dataset.questions.len());
    for question in &dataset.questions {
        let response = pipeline
            .search(&question.question, top_k)
            .await
            .with_context(|| format!("question {}", question.question_id))?;
        results.push(QuestionResult {
            question_id: question.question_id.clone(),
            domain: question.domain.clone(),
            expected_chunk_ids: question.expected_chunk_ids.clone(),
            found: response
                .hits
                .into_iter()
                .map(|hit| Found {
                    chunk_id: hit.chunk_id,
                    score: hit.score,
                })
                .collect(),
            embedding_ms: response.embedding_time.as_secs_f64() * 1000.0,
            search_ms: response.search_time.as_secs_f64() * 1000.0,
        });
        eprint!("\r{} of {} questions", results.len(), dataset.questions.len());
    }
    eprintln!();
    if let Some(monitor) = monitor.as_mut() {
        monitor.end()?;
    }

    let report = Report::new(&results, top_k);
    print_report(&report, top_k);

    let missed: Vec<&str> = results
        .iter()
        .filter(|r| r.first_rank().is_none())
        .map(|r| r.question_id.as_str())
        .collect();
    if !missed.is_empty() {
        println!(
            "\nNo expected chunk in the top {top_k} ({}): {}",
            missed.len(),
            missed.join(", ")
        );
    }

    let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let out_folder = Path::new("artifacts").join(name).join("evaluations");
    std::fs::create_dir_all(&out_folder)
        .with_context(|| format!("cannot create {}", out_folder.display()))?;
    let out = out_folder.join(format!("{created}.json"));
    let file = serde_json::json!({
        "pipeline": name,
        "config": config_path,
        "index": settings.vector_store.name(),
        "model": manifest.model,
        "build": resources::BUILD,
        "indexed_chunks": pipeline.indexed_chunks(),
        "dataset_sha256": dataset.sha256,
        "top_k": top_k,
        "created_unix_seconds": created,
        "report": report,
        "questions": results,
    });
    // create_new: an earlier evaluation is never overwritten.
    let mut writer = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&out)
        .with_context(|| format!("cannot create {}", out.display()))?;
    writer.write_all(&serde_json::to_vec_pretty(&file)?)?;
    println!("\nSaved every question's results to {}", out.display());
    if let Some(monitor) = monitor {
        finish_measured(monitor, name, "evaluate")?;
    }
    Ok(())
}

/// Opens the pipeline's index, but only if it was built from this dataset's
/// chunk file. Otherwise chunk IDs would be compared with the wrong chunks.
async fn open_checked(
    settings: &PipelineConfig,
    dataset: &Dataset,
    name: &str,
) -> Result<(RetrievalPipeline, EmbeddingManifest)> {
    let folder = index_folder(name, settings);
    let manifest = ingestion::read_manifest(&folder)?;
    ensure!(
        manifest.dataset_sha256 == dataset.sha256,
        "{} was built from another chunk file; run index again",
        folder.display()
    );
    Ok((RetrievalPipeline::open(settings, &folder).await?, manifest))
}

#[allow(clippy::too_many_arguments)]
async fn load_test(
    config: &BenchmarkConfig,
    config_path: &Path,
    dataset: &Dataset,
    name: &str,
    workers: usize,
    seconds: u64,
    compare: Option<PathBuf>,
    measure: Option<&ResourceOptions>,
) -> Result<()> {
    ensure!(workers > 0, "at least 1 worker is needed");
    ensure!(seconds > 0, "the test must last at least 1 second");
    ensure!(!dataset.questions.is_empty(), "the dataset has no questions");
    let settings = pipeline_settings(config, name)?;
    let top_k = config.top_k;

    // The baseline is read first, so a wrong file stops the test before it runs.
    let compare = match compare {
        Some(path) => Some(path),
        None => newest_evaluation(name)?,
    };
    let baseline = match &compare {
        Some(path) => {
            let bytes = std::fs::read(path)
                .with_context(|| format!("cannot read {}", path.display()))?;
            let saved: load::SavedEvaluation = serde_json::from_slice(&bytes)
                .with_context(|| format!("problem in {}", path.display()))?;
            ensure!(
                saved.pipeline == name && saved.dataset_sha256 == dataset.sha256,
                "{} is an evaluation of another pipeline or dataset",
                path.display()
            );
            ensure!(
                saved.top_k == top_k,
                "{} used top_k {}, not {top_k}",
                path.display(),
                saved.top_k
            );
            Some(saved)
        }
        None => None,
    };

    let mut monitor = match measure {
        Some(options) => Some(start_monitor(config, name, options)?),
        None => None,
    };
    let (pipeline, manifest) = open_checked(settings, dataset, name).await?;
    let questions: Vec<load::Question> = dataset
        .questions
        .iter()
        .map(|q| load::Question {
            id: q.question_id.clone(),
            text: q.question.clone(),
        })
        .collect();
    println!(
        "Load test {name} ({}): {workers} workers for {seconds} s, top_k {top_k}, {} questions, {} build",
        settings.vector_store.name(),
        questions.len(),
        resources::BUILD
    );

    // The stage includes the one warm-up search per worker that load::run makes first.
    if let Some(monitor) = monitor.as_mut() {
        measured_baseline(monitor, "load").await?;
        monitor.open_stage("load")?;
    }
    let (requests, elapsed) = load::run(
        Arc::new(pipeline),
        Arc::new(questions),
        workers,
        Duration::from_secs(seconds),
        top_k,
    )
    .await?;
    if let Some(monitor) = monitor.as_mut() {
        monitor.end()?;
    }
    let summary = load::summarize(&requests, workers, elapsed);

    println!(
        "\n{} searches completed, {} errors, {:.1} per second",
        summary.completed, summary.errors, summary.per_second
    );
    println!(
        "\n{:<10} {:>8} {:>8} {:>8} {:>8} {:>8}   (ms)",
        "", "mean", "p50", "p95", "p99", "max"
    );
    for (label, latency) in [
        ("total", &summary.total_ms),
        ("embedding", &summary.embedding_ms),
        ("search", &summary.search_ms),
    ] {
        match latency {
            Some(l) => println!(
                "{label:<10} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3}",
                l.mean, l.p50, l.p95, l.p99, l.max
            ),
            None => println!("{label:<10} (no successful searches)"),
        }
    }
    let errors: Vec<&str> = requests.iter().filter_map(|r| r.error.as_deref()).collect();
    if let Some(first) = errors.first() {
        println!("\nFirst error: {first}");
    }

    let comparison = baseline.as_ref().map(|saved| load::compare(&requests, saved));
    match (&comparison, &compare) {
        (Some(c), Some(path)) => println!(
            "\nRankings against {} (one at a time): {} identical, {} different order, \
             {} different chunks; largest score difference {:.2e}",
            path.display(),
            c.identical,
            c.different_order,
            c.different_chunks,
            c.largest_score_difference
        ),
        _ => println!("\nNo saved evaluation to compare the rankings with; run evaluate first."),
    }

    let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let out_folder = Path::new("artifacts").join(name).join("load");
    std::fs::create_dir_all(&out_folder)
        .with_context(|| format!("cannot create {}", out_folder.display()))?;
    let out = out_folder.join(format!("{created}-{workers}w.json"));
    let file = serde_json::json!({
        "pipeline": name,
        "config": config_path,
        "index": settings.vector_store.name(),
        "model": manifest.model,
        "build": resources::BUILD,
        "dataset_sha256": dataset.sha256,
        "top_k": top_k,
        "timeout_seconds": load::TIMEOUT.as_secs(),
        "created_unix_seconds": created,
        "compared_with": compare,
        "summary": summary,
        "comparison": comparison,
        "requests": requests,
    });
    let mut writer = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&out)
        .with_context(|| format!("cannot create {}", out.display()))?;
    writer.write_all(&serde_json::to_vec_pretty(&file)?)?;
    println!("Saved every request to {}", out.display());
    if let Some(monitor) = monitor {
        finish_measured(monitor, name, &format!("load-{workers}w"))?;
    }
    Ok(())
}

/// The bench llama-server's port, from the pipeline's URL.
fn bench_port(config: &BenchmarkConfig, name: &str) -> Result<u16> {
    match &pipeline_settings(config, name)?.embedding {
        EmbeddingConfig::LlamaServer(settings) => resources::port_of(&settings.url),
        _ => bail!("resource measurement needs a llama-server pipeline; {name} is not one"),
    }
}

fn start_monitor(
    config: &BenchmarkConfig,
    name: &str,
    options: &ResourceOptions,
) -> Result<resources::Monitor> {
    warn_if_debug();
    let probe = resources::Probe::new(options, bench_port(config, name)?)?;
    resources::print_probe(&probe);
    println!();
    Ok(resources::Monitor::start(probe))
}

/// Debug builds are many times slower in the bench's own code (decision 70).
fn warn_if_debug() {
    if resources::BUILD == "debug" {
        eprintln!(
            "Warning: this is a debug build. Its timings and the bench's CPU use cannot be \
             compared with release runs; use cargo run --release."
        );
    }
}

async fn measured_baseline(monitor: &mut resources::Monitor, stage: &str) -> Result<()> {
    eprintln!(
        "Idle baseline: {} s, keep the machine quiet",
        resources::BASELINE.as_secs()
    );
    monitor.baseline(stage).await
}

fn finish_measured(monitor: resources::Monitor, name: &str, command: &str) -> Result<()> {
    let report = monitor.finish()?;
    resources::print_stages(&report);
    save_resources(name, command, &report)
}

/// `resources`: one reading, or idle sampling for `seconds`.
async fn resources_command(
    config: &BenchmarkConfig,
    name: &str,
    seconds: u64,
    options: &ResourceOptions,
) -> Result<()> {
    warn_if_debug();
    let probe = resources::Probe::new(options, bench_port(config, name)?)?;
    if seconds == 0 {
        let sample = probe.read(Instant::now(), true, "snapshot".into());
        resources::print_snapshot(&probe, &sample);
        return Ok(());
    }
    resources::print_probe(&probe);
    let mut monitor = resources::Monitor::start(probe);
    monitor.open_stage("idle")?;
    eprintln!("\nSampling for {seconds} s: keep the machine idle");
    tokio::time::sleep(Duration::from_secs(seconds)).await;
    finish_measured(monitor, name, "idle")
}

/// Every run is kept, never overwritten.
fn save_resources(pipeline: &str, command: &str, report: &resources::Report) -> Result<()> {
    let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let folder = Path::new("artifacts").join(pipeline).join("resources");
    std::fs::create_dir_all(&folder)
        .with_context(|| format!("cannot create {}", folder.display()))?;
    let out = folder.join(format!("{created}-{command}.json"));
    let mut writer = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&out)
        .with_context(|| format!("cannot create {}", out.display()))?;
    writer.write_all(&serde_json::to_vec_pretty(report)?)?;
    println!("\nSaved the resource samples to {}", out.display());
    Ok(())
}

/// The newest saved evaluation of a pipeline: files are named by their time.
fn newest_evaluation(pipeline: &str) -> Result<Option<PathBuf>> {
    let folder = Path::new("artifacts").join(pipeline).join("evaluations");
    if !folder.exists() {
        return Ok(None);
    }
    let mut newest: Option<(u64, PathBuf)> = None;
    for entry in
        std::fs::read_dir(&folder).with_context(|| format!("cannot read {}", folder.display()))?
    {
        let path = entry?.path();
        let time = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.parse::<u64>().ok());
        if let Some(time) = time
            && newest.as_ref().is_none_or(|(best, _)| time > *best)
        {
            newest = Some((time, path));
        }
    }
    Ok(newest.map(|(_, path)| path))
}

fn print_report(report: &Report, top_k: usize) {
    let cutoffs = evaluation::cutoffs(top_k);
    let mut header = format!("\n{:<10} {:>9}", "group", "questions");
    for k in &cutoffs {
        header += &format!(" {:>13}", format!("top {k}"));
    }
    header += &format!(
        " {:>9} {:>6} {:>17} {:>17}",
        format!("recall@{top_k}"),
        "MRR",
        "embed med/p95 ms",
        "search med/p95 ms"
    );
    println!("{header}");

    print_row("all", &report.all, &cutoffs);
    for (domain, summary) in &report.by_domain {
        print_row(domain, summary, &cutoffs);
    }
}

fn print_row(group: &str, summary: &Summary, cutoffs: &[usize]) {
    let mut row = format!("{group:<10} {:>9}", summary.questions);
    for k in cutoffs {
        let hits = summary.hits_at[k];
        let percent = 100.0 * hits as f64 / summary.questions as f64;
        row += &format!(" {:>13}", format!("{hits} ({percent:.1}%)"));
    }
    row += &format!(
        " {:>9.3} {:>6.3} {:>17} {:>17}",
        summary.recall,
        summary.mrr,
        format!(
            "{:.1} / {:.1}",
            summary.embedding_ms.median, summary.embedding_ms.p95
        ),
        format!(
            "{:.3} / {:.3}",
            summary.search_ms.median, summary.search_ms.p95
        )
    );
    println!("{row}");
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
