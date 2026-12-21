//! Tests against a real llama-server on port 8099. Skipped unless requested:
//! cargo test --package retrieval-core --test llama_server -- --ignored --nocapture

use retrieval_core::config::LlamaServerConfig;
use retrieval_core::embedding::EmbeddingProvider;
use retrieval_core::embedding::llama_server::LlamaServerProvider;

async fn connect() -> LlamaServerProvider {
    LlamaServerProvider::connect(LlamaServerConfig {
        url: "http://127.0.0.1:8099".into(),
        dimensions: 768,
        document_prefix: "title: none | text: ".into(),
        query_prefix: "task: search result | query: ".into(),
    })
    .await
    .expect("start llama-server first")
}

fn similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[tokio::test]
#[ignore = "needs llama-server"]
async fn relevant_document_scores_highest() {
    let provider = connect().await;
    println!("model: {}", provider.model());

    let query = provider
        .embed_query("How do I find out what is using up my disk space?")
        .await
        .unwrap();
    let documents = provider
        .embed_documents(&[
            "Use the du command to list which directories consume the most storage.",
            "Swap extends memory by moving inactive pages to a drive.",
            "Wash red cotton shirts in cold water to protect the colour.",
        ])
        .await
        .unwrap();

    let scores: Vec<f32> = documents.iter().map(|d| similarity(&query, d)).collect();
    println!("scores: {scores:.3?}");
    assert!(scores[0] > scores[1] && scores[0] > scores[2]);
}

#[tokio::test]
#[ignore = "needs llama-server"]
async fn too_long_text_is_refused_and_not_cut() {
    let text = "disk ".repeat(2000);
    let error = connect().await.embed_query(&text).await.unwrap_err();
    println!("error: {error}");
}
