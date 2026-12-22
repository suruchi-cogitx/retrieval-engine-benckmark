# Decisions

| # | Date | Decision | Reason |
|---:|---|---|---|
| 1 | 2026-12-21 | Two crates: `retrieval-core` (library) and `retrieval-bench` (program). Bench depends on core, never the reverse. | A production application can use the core without the benchmark code. |
| 2 | 2026-12-21 | Both crates live in this repository. | Requested. Separate crates already keep the core reusable. |
| 3 | 2026-12-21 | One config file holds every pipeline. | All pipelines share the same dataset and `top_k`, which keeps the comparison fair. |
| 4 | 2026-12-21 | Unknown settings are errors. | A misspelled setting would otherwise be ignored silently. |
| 5 | 2026-12-21 | Credentials come only from environment variables. | They must never be committed. |
| 6 | 2026-12-21 | `thiserror` in core, `anyhow` in bench. | Library users need precise error types. The program only needs readable messages. |
| 7 | 2026-12-21 | Serve EmbeddingGemma2 with llama-server. | It keeps the model loaded, batches requests and can be deployed separately. The previous project validated its vectors. |
| 8 | 2026-12-21 | Start with `text-embedding-3-small` and FAISS `IndexFlatIP`. | Exact search gives a baseline before testing compressed indexes. |
| 9 | 2026-12-22 | Separate functions embed documents and queries. | EmbeddingGemma2 needs a different prefix for each. |
| 10 | 2026-12-22 | Embedding is async, vector search is not. | Embedding waits on a network. Search is CPU work. |
| 11 | 2026-12-22 | Search returns chunk IDs, not positions. | Each store keeps its own mapping, so other code cannot mix them up. |
| 12 | 2026-12-22 | Providers must return vectors of length 1. Others are rejected, not repaired. | Normalisation is never changed silently, and inner product then equals cosine similarity. |
| 13 | 2026-12-22 | The pipeline only answers queries. Embedding documents and building the index are separate steps. | Each stage can be measured, saved and resumed on its own. |
| 14 | 2026-12-22 | Every search returns its embedding time and search time. | Both pipelines are timed by the same code. |
| 15 | 2026-12-22 | The model name comes from llama-server, not from the config. | It records what is really loaded. |
| 16 | 2026-12-22 | No automatic retries for llama-server. | A local failure is a real problem and should be visible. Azure will need retries (Phase 4). |
| 17 | 2026-12-22 | TurboVec pinned to 1.1.2, without its optional calibration. | Same version and setup as the previous project, so it is a known baseline. |
| 18 | 2026-12-22 | An index is a folder with the vectors and their chunk IDs. Loading fails if the counts differ. | Catches a missing or incomplete ID file. It would not catch different IDs with the same count. |
| 19 | 2026-12-22 | Embeddings are saved separately from the index, in chunk order, after every batch. | A stopped run continues, and new index settings do not need new embeddings. |
| 20 | 2026-12-22 | Saved embeddings record the model, dimensions, prefix and dataset fingerprint. Any difference is an error. | Vectors from different models, prompts or datasets can never be mixed. |
| 21 | 2026-12-22 | Each index keeps a copy of the embedding manifest, checked when it is opened. | An index can only be searched with the model that made it. |
| 22 | 2026-12-22 | Each index setting has its own folder, such as `turbovec-4bit`. | 2-bit and 4-bit indexes can be compared without rebuilding. |
| 23 | 2026-12-22 | Wait for the v2 dataset before embedding a full corpus. Use the 1,000-chunk sample until then. | In the original data, the top 10 results for LIN-Q0001 were ten copies of one template (scores 0.846 to 0.856). The expected chunk came sixth, by chance. |
| 24 | 2026-12-22 | Build the FAISS store before the full Phase 3 run. | It needs neither the v2 dataset nor paid Azure calls. |
| 25 | 2026-12-22 | FAISS is an optional Cargo feature, off by default. `faiss-next` is pinned to 0.6.0. | It needs a native library. An application that only uses TurboVec should not have to install it. |
| 26 | 2026-12-22 | A higher score is always better. For `IndexFlatL2` the score is minus the squared distance. | FAISS returns distances for L2, where lower is better. One rule for every store avoids sorting mistakes. |
| 27 | 2026-12-22 | FAISS searches run one at a time, behind a lock. | `faiss-next` requires exclusive access to search. |
| 28 | 2026-12-22 | A third crate, `retrieval-server`, serves a search demo over HTTP using `axum`. | Reviewers can try searches through ngrok. Web code stays out of the core and the benchmark. |
| 29 | 2026-12-22 | The server only listens on 127.0.0.1. | ngrok runs on the same computer, so nothing else needs to connect directly. |
| 30 | 2026-12-22 | Searches need a key from `RETRIEVAL_API_KEY`, at least 20 characters. The server will not start without one. | The ngrok address is public. |
| 31 | 2026-12-22 | The demo uses Gemma + TurboVec and the 1,000-chunk sample. It is not hosting for production. | Azure is not implemented yet, and the full corpus waits for the v2 dataset (decision 23). |
| 32 | 2026-12-22 | At startup the server checks that the chunk file has the fingerprint recorded in the index. `read_manifest` in the core is now public for this. | Results must show the text the index was really built from. |
| 33 | 2026-12-22 | When 4 searches are already running, the next one gets a "busy" error at once instead of waiting. | A waiting line would hide overload, and callers can simply try again. |

## Open questions

- Would TurboVec calibration improve recall? Its documentation claims about 2.5 points on average. Test only after the baseline.

- Vector search currently runs on an async thread, so a slow search could delay other requests. Measure this in Phase 5 before moving it to a separate thread.

- Does `faiss-next` 0.6.0 support `IndexPQFastScan`? Test in Phase 4.
- ~~`faiss-next` 0.6.0 is tested by its authors with FAISS 1.14, but 1.16.1 is installed.~~ Answered 2026-12-22: our FAISS tests pass with 1.16.1, for `IndexFlatIP` and `IndexFlatL2`. Other index types are still untested.
- How should FAISS handle concurrent searches? The lock (decision 27) is provisional. The FAISS store now compiles and passes its tests (2026-12-22), but this decision is still open.
- Do all chunks fit the 512-token limit of the previous llama-server settings? Check in Phase 3.
- The dataset loader reads the original question CSV. v2 uses `ground_truth.json`, so it needs its own loader.
