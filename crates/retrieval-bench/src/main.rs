mod config;

use std::path::Path;

use config::BenchmarkConfig;

fn main() -> anyhow::Result<()> {
    let config = BenchmarkConfig::load(Path::new("config/benchmark.toml"))?;

    println!(
        "Dataset: {} ({} chunks expected)",
        config.dataset.chunks.display(),
        config.dataset.expected_chunks
    );
    println!("Top K: {}", config.top_k);
    for (name, pipeline) in &config.pipelines {
        println!("\n{name}\n{pipeline:#?}");
    }
    Ok(())
}
