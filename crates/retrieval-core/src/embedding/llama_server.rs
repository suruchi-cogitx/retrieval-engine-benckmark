//! Embeddings from a llama-server that is already running.

use std::time::Duration;

use async_trait::async_trait;
use reqwest::{Client, RequestBuilder};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::{EmbeddingProvider, check_vectors};
use crate::config::LlamaServerConfig;
use crate::error::Error;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

pub struct LlamaServerProvider {
    /// Keeps connections open and reuses them.
    client: Client,
    config: LlamaServerConfig,
    model: String,
}

#[derive(Serialize)]
struct EmbeddingRequest {
    input: Vec<String>,
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingItem>,
}

#[derive(Deserialize)]
struct EmbeddingItem {
    /// Position of the matching text in the request.
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct ModelsResponse {
    data: Vec<ModelItem>,
}

#[derive(Deserialize)]
struct ModelItem {
    id: String,
}

impl LlamaServerProvider {
    /// Contacts the server and asks which model it has loaded.
    pub async fn connect(config: LlamaServerConfig) -> Result<Self, Error> {
        let client = Client::builder().timeout(REQUEST_TIMEOUT).build()?;
        let models: ModelsResponse =
            send(client.get(format!("{}/v1/models", config.url))).await?;
        let id = models
            .data
            .into_iter()
            .next()
            .ok_or_else(|| Error::Embedding("llama-server has no model loaded".into()))?
            .id;
        // The ID can be a full path. Only the file name identifies the model.
        let model = id.rsplit('/').next().unwrap_or(&id).to_string();
        Ok(Self {
            client,
            config,
            model,
        })
    }

    async fn embed(&self, input: Vec<String>) -> Result<Vec<Vec<f32>>, Error> {
        let count = input.len();
        let request = self
            .client
            .post(format!("{}/v1/embeddings", self.config.url))
            .json(&EmbeddingRequest { input });
        let response: EmbeddingResponse = send(request).await?;

        let vectors = in_request_order(response);
        check_vectors(&vectors, count, self.config.dimensions)?;
        Ok(vectors)
    }
}

#[async_trait]
impl EmbeddingProvider for LlamaServerProvider {
    fn model(&self) -> &str {
        &self.model
    }

    fn dimensions(&self) -> usize {
        self.config.dimensions
    }

    fn document_prefix(&self) -> &str {
        &self.config.document_prefix
    }

    fn query_prefix(&self) -> &str {
        &self.config.query_prefix
    }

    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
        let prefix = &self.config.document_prefix;
        let input = texts.iter().map(|text| format!("{prefix}{text}")).collect();
        self.embed(input).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, Error> {
        let input = vec![format!("{}{text}", self.config.query_prefix)];
        // `embed` has checked that there is exactly one vector.
        Ok(self.embed(input).await?.remove(0))
    }
}

fn in_request_order(mut response: EmbeddingResponse) -> Vec<Vec<f32>> {
    response.data.sort_by_key(|item| item.index);
    response.data.into_iter().map(|item| item.embedding).collect()
}

/// Sends a request and reads the JSON reply. A refusal keeps the server's explanation.
async fn send<T: DeserializeOwned>(request: RequestBuilder) -> Result<T, Error> {
    let response = request.send().await?;
    let status = response.status();
    if !status.is_success() {
        let message = response.text().await.unwrap_or_default();
        return Err(Error::Embedding(format!(
            "the server answered {status}: {message}"
        )));
    }
    Ok(response.json().await?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_follow_the_request_order() {
        let item = |index, value| EmbeddingItem {
            index,
            embedding: vec![value],
        };
        let response = EmbeddingResponse {
            data: vec![item(1, 0.1), item(0, 0.0)],
        };
        assert_eq!(in_request_order(response), [[0.0], [0.1]]);
    }

    #[tokio::test]
    async fn unreachable_server_is_an_error() {
        let config = LlamaServerConfig {
            url: "http://127.0.0.1:1".into(), // Nothing listens on this port.
            dimensions: 768,
            document_prefix: String::new(),
            query_prefix: String::new(),
        };
        let result = LlamaServerProvider::connect(config).await;
        assert!(matches!(result, Err(Error::Request(_))));
    }
}
