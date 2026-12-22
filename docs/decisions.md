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
| 23 | 2026-12-22 | Wait for the v2 dataset before embedding a full corpus. Use the 1,000-chunk sample until then. Answered 2026-12-22: v2 (10,000 chunks, 209 draft questions) no longer has the duplicate templates. | In the original data, the top 10 results for LIN-Q0001 were ten copies of one template (scores 0.846 to 0.856). The expected chunk came sixth, by chance. |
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
| 34 | 2026-12-22 | The server's goal changes: external users upload chunks, the server embeds and stores them, and then searches them. Built in six phases: ID store, collections, server endpoints and users, page, v2 end-to-end test, merging the TurboVec wrappers. | Requested. Search over a fixed index alone does not serve external applications. |
| 35 | 2026-12-22 | Each user's collection has its own folder and its own TurboVec index. There is no shared index with filtering. | A bug cannot return another user's chunks, search covers only that collection, and deleting a collection deletes a folder. |
| 36 | 2026-12-22 | Chunk text and metadata are kept in an append-only JSONL log beside the index. There is no database. | Adding chunks stays cheap, restarts replay the log, and the deployment has nothing extra to run. |
| 37 | 2026-12-22 | A new trait, `IdVectorStore`, for stores whose vectors keep a stable number ID. `TurbovecIdStore` implements it with TurboVec's `IdMapIndex`. `VectorStore` and `TurbovecStore` are unchanged. | Uploads need removal and incremental saves, which the positional store lacks. The bench keeps working. |
| 38 | 2026-12-22 | `TurbovecIdStore` saves with TurboVec's `sync`, which appends only the changes. `create` never overwrites an existing file. | No full rewrite per upload. A crash during a save reopens the previous save. |
| 39 | 2026-12-22 | The server assigns the number IDs. Clients never choose them. | TurboVec's ID hashing assumes the IDs are not chosen by an attacker. |
| 40 | 2026-12-22 | Same chunk ID with new text: the content and vector are replaced. Same text with new metadata: only the metadata changes, without new embeddings. | Requested. Retrying an upload is safe, and no embedding is wasted. |
| 41 | 2026-12-22 | Users and keys come from server commands to add users, rotate keys and revoke keys. Only key hashes are stored, in a file with `0600` permissions. Replaces `RETRIEVAL_API_KEY` in Phase 3. | Several external users need separate keys that can be withdrawn. A copied keys file reveals no key. |
| 42 | 2026-12-22 | Merging the two TurboVec wrappers comes last (Phase 6) and keeps the bench interfaces. | It changes code that already works, so it waits until the new store has been proven. |
| 43 | 2026-12-22 | Each collection stores a behavioural fingerprint in `collection.json`: vectors of 5 fixed sentences, made through both `embed_documents` and `embed_query`, together with the model name, dimensions, both prefixes and the bit setting. A collection opens only if every sentence on both paths has a cosine similarity of at least a threshold. There is no GGUF checksum. | A changed model under the same name is caught, without relying on the path of the model file. |
| 44 | 2026-12-22 | An incompatible or inconsistent collection cannot be opened at all, so it can never be searched or changed, and its files are left untouched. | The type system guarantees that it is unavailable. Nothing needs to remember to check a flag. |
| 45 | 2026-12-22 | One log line per batch. Commit order: write the log line and flush it to disk, then change and save the index. On opening, an incomplete last line is cut off. If only the last batch is missing from the index, that batch is removed. Any other difference keeps the collection closed. | A batch is atomic, and recovery can only ever remove a batch that was never confirmed to anyone. |
| 46 | 2026-12-22 | Versions come from one counter per collection and are never reused. Version 0 means "does not exist". An optional `expected_version` is checked under the write lock before the commit, and a conflict rejects the whole batch. Without it, the later commit wins. | Optimistic concurrency without holding a lock while embedding. A counter shared by the whole collection rules out the same version being reused after a delete (the ABA problem). |
| 47 | 2026-12-22 | Embedding happens without a lock. The commit re-plans under the write lock and embeds again if another upload changed a text in the meantime, at most 3 attempts. | Searches and other uploads are never blocked by the embedding service. |
| 48 | 2026-12-22 | New priority: a working V1 today. Users authenticate, create a collection, upload chunks, and search it, locally and then through ngrok. Remaining phases: 1 users and keys, 2 collection endpoints, 3 local end-to-end with llama-server, 4 page and ngrok. Phases 1 and 2 of decision 34 are kept unchanged. Deferred: exposing `expected_version` (the server passes none, so the last commit wins), more crash recovery, per-user quotas and rate limits, index optimisation, and merging the TurboVec wrappers. | Requested. Correctness comes first. Hardening comes later. |
| 49 | 2026-12-22 | The fingerprint threshold is 0.99 to start with, set in `server.toml`. A compatibility failure is never solved by lowering it. The collection stays closed and untouched. | The same model on the same llama-server gives about 1.0, so 0.99 leaves room without letting another model through. |
| 50 | 2026-12-22 | At startup each collection is opened on its own. One that is corrupt or incompatible is logged and answers "unavailable". The others are served. | A problem in one collection must not take down every user. |
| 51 | 2026-12-22 | One upload runs at a time across the whole server. Another upload gets a "busy" reply at once. | Protects llama-server and keeps memory use predictable. Callers can retry. |
| 52 | 2026-12-22 | Users: `add-user <name>` prints a new key once, and for an existing user replaces the key (rotation). `remove-user <name>` revokes the key, while the collections stay on disk. `list-users` shows names. Keys are `rk_` plus 32 bytes from `/dev/urandom`. `data/users.json` holds only SHA-256 hashes, with permissions 0600, in a 0700 folder. The server refuses a users file that other accounts can read. The file is read at startup, so changes need a restart. | Separate keys that can be withdrawn, with no extra library. A fast hash is enough because the keys are random, unlike passwords. |
| 53 | 2026-12-22 | Names of users and collections: 1–64 characters from `a-z`, `0-9`, `-`, `_`. They become folder names. | Rules out paths such as `../x`, and names that differ only in capitals, which macOS treats as one folder. |
| 54 | 2026-12-22 | In Phase 2 the fixed-index `/search` and `RETRIEVAL_API_KEY` are removed from the server. The benchmark and its interfaces are not changed. | One authentication system. The 1,000-chunk sample can be uploaded as a collection instead. |
| 55 | 2026-12-22 | Endpoints: `GET /collections`, `POST /collections`, `POST /collections/{name}/chunks`, `POST /collections/{name}/search`, plus `GET /` and `GET /health` without a key. Another user's collection answers 404, the same as a missing one. An unavailable collection answers 503 and is never replaced by a new one of the same name. | Isolation without revealing what other users have. |
| 56 | 2026-12-22 | Fixed limits instead of quotas: at most 256 chunks per upload, 20,000 characters per text, 10,000 bytes of metadata per chunk, an 8 MiB body, 20 collections per user, a 300 s upload timeout and a 10 s search timeout. The `fingerprint_min_similarity` setting must be between 0.9 and 1. | Simple protection for V1. A lower threshold would let a different model through. |
| 57 | 2026-12-22 | The server locks `data/server.lock` with `File::try_lock` (Rust 1.89 or later, declared as `rust-version`). A second server on the same folder stops at once. The operating system releases the lock when the process ends, even after a crash. | TurboVec allows only one process to save a file. Nothing extra to install, and no stale lock to clean up. |
| 58 | 2026-12-22 | If creating a collection fails, its folder is removed again. The folder did not exist before, so it can only hold the unfinished creation. | A failed creation leaves nothing behind that would block the name. |

## Open questions

- Would TurboVec calibration improve recall? Its documentation claims about 2.5 points on average. Test only after the baseline.

- Vector search currently runs on an async thread, so a slow search could delay other requests. Measure this in Phase 5 before moving it to a separate thread.

- Does `faiss-next` 0.6.0 support `IndexPQFastScan`? Test in Phase 4.
- ~~`faiss-next` 0.6.0 is tested by its authors with FAISS 1.14, but 1.16.1 is installed.~~ Answered 2026-12-22: our FAISS tests pass with 1.16.1, for `IndexFlatIP` and `IndexFlatL2`. Other index types are still untested.
- How should FAISS handle concurrent searches? The lock (decision 27) is provisional. The FAISS store now compiles and passes its tests (2026-12-22), but this decision is still open.
- Do all chunks fit the 512-token limit of the previous llama-server settings? Check in Phase 3.
- The dataset loader reads the original question CSV. v2 uses `ground_truth.json`, so it needs its own loader (Phase 5). Results on v2 are provisional while its questions are drafts.
- Fingerprint threshold (decision 43): to be chosen from measurements with `retrieval-bench fingerprint`. It must sit above BF16 compared with quantised variants, and below the repeatability of one model and backend. For V1, 0.99 (decision 49); to be checked against measurements later.
- ~~TurboVec allows only one process to save to a file at a time. Phase 3 adds a lock file so that two server processes cannot use the same data folder.~~ Answered 2026-12-22: decision 57.
