# Dependencies

This page shows the direct Cargo dependencies in these manifests:

- workspace root `Cargo.toml`
- `crates/docbert/Cargo.toml`
- `crates/docbert-core/Cargo.toml`
- `crates/docbert-plaid/Cargo.toml`
- `crates/docbert-pylate/Cargo.toml`

This page shows what each direct dependency does in this codebase. It also shows the primary feature relationships. These relationships are important when you change the build or the runtime function.

## Workspace root

The workspace root has no direct Rust dependencies.

It has only these two items:

- workspace members:
  - `crates/docbert`
  - `crates/docbert-core`
  - `crates/docbert-plaid`
  - `crates/docbert-pylate`
- resolver:
  - `resolver = "3"`

All dependency versions are in the crate manifests.

## `crates/docbert`

`docbert` is the application crate. It contains the CLI entrypoint, the MCP runtime, and the application-level control of indexing and runtime.

### Direct dependencies

| Dependency           | Version                | Role in current code                                                                            |
| -------------------- | ---------------------- | ----------------------------------------------------------------------------------------------- |
| `docbert-core`       | path `../docbert-core` | Shared storage, indexing, search, embedding, and model primitives used by the application crate |
| `clap`               | `4.6.2`                | CLI parsing and command definitions in `src/cli.rs`                                             |
| `clap_complete`      | `4.6`                  | Generates shell completion scripts                                                              |
| `globset`            | `0.4`                  | Glob filtering for MCP resource handling and some search/file filtering paths                   |
| `kdam`               | `0.6.4`                | Progress bars/spinners for indexing and embedding work in CLI flows                             |
| `percent-encoding`   | `2`                    | URI/resource encoding helpers in the MCP layer                                                  |
| `rmcp`               | `3`                    | MCP server implementation over stdio (`transport-io` feature)                                   |
| `schemars`           | `1.2.1`                | JSON schema generation for MCP tool/input shapes                                                |
| `serde`              | `1`                    | Serialization/deserialization for MCP request/response types and CLI JSON output                |
| `serde_json`         | `1`                    | JSON values and serialization for MCP payloads and CLI JSON output                              |
| `tokio`              | `1`                    | Async runtime for the MCP server                                                                |
| `tracing-subscriber` | `0.3`                  | Logging initialization and env-filter support                                                   |
| `xdg`                | `3.0.0`                | Resolves the default data directory for the app                                                 |

### Direct dev-dependencies

| Dependency  | Version | Role in current tests                                               |
| ----------- | ------- | ------------------------------------------------------------------- |
| `hegeltest` | `0.54`  | Property-based / parameterized test helpers                         |
| `rmcp`      | `3`     | MCP client-side test support (`client` + `transport-child-process`) |
| `tempfile`  | `3`     | Temporary directories/files in tests                                |

### `docbert` feature relationships

`docbert` has no runtime backend matrix. Each `docbert` feature flag activates the same feature in `docbert-core`:

```toml
[features]
default = []
mkl = ["docbert-core/mkl"]
accelerate = ["docbert-core/accelerate"]
metal = ["docbert-core/metal"]
cuda = ["docbert-core/cuda"]
```

Thus the core crate's model backend features control the acceleration and build selections of the application crate.

### Notes on primary application dependencies

#### `rmcp`

`docbert` uses `rmcp` in `crates/docbert/src/mcp.rs` for these functions:

- The MCP server connections
- The stdio transport
- The tool, prompt, and resource definitions
- The MCP request and response types, and the errors.

#### `tokio`

`docbert` uses `tokio` for these functions:

- The MCP runtime (`mcp.rs` makes a multi-thread runtime)
- The async tests of the MCP surface.

## `crates/docbert-core`

`docbert-core` is the library crate that other crates use. It contains storage, search, indexing helpers, model management, chunking, and document preparation.

### Direct dependencies

| Dependency       | Version                                                                  | Role in current code                                                                       |
| ---------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| `blake3`         | `1.8.5`                                                                  | Merkle snapshot hashing                                                                    |
| `bytemuck`       | `1.25.1`                                                                 | Efficient `f32`/byte conversions in embedding storage                                      |
| `candle-core`    | `0.11.0`                                                                 | Tensor representation and tensor operations for model/embedding work                       |
| `docbert-plaid`  | workspace path `crates/docbert-plaid`                                    | PLAID multi-vector index used by the semantic leg of search                                |
| `docbert-pylate` | workspace path `crates/docbert-pylate` (vendored from `pylate-rs` 1.0.4) | ColBERT model loading, query/document encoding, and similarity scoring                     |
| `half`           | `2.7`                                                                    | `bf16` conversion for embedding storage (`embedding_db.rs`)                                |
| `heed`           | `0.23`                                                                   | LMDB-backed `config.db` and `embeddings.db` storage with multi-process readers and writers |
| `ignore`         | `0.4`                                                                    | Filesystem walking with optional Git-ignore-aware discovery                                |
| `kodama`         | `0.3`                                                                    | Hierarchical Ward clustering for ColBERT token pooling                                     |
| `pdf_oxide`      | `0.3.74`                                                                 | PDF-to-markdown/text extraction during preparation                                         |
| `rayon`          | `1.12.0`                                                                 | Parallel document loading/preparation work                                                 |
| `rkyv`           | `0.8.17`                                                                 | Binary serialization for typed stored data                                                 |
| `serde`          | `1`                                                                      | Serialization support for public/config/runtime-facing data types                          |
| `serde_json`     | `1`                                                                      | JSON values and parsing for model configuration and result metadata                        |
| `tantivy`        | `0.27.0`                                                                 | Lexical indexing and BM25/fuzzy retrieval                                                  |
| `thiserror`      | `2`                                                                      | Error definition for `docbert_core::Error`                                                 |
| `tracing`        | `0.1`                                                                    | Logging instrumentation for the storage and indexing paths                                 |

### Direct dev-dependencies

| Dependency  | Version | Role in current tests                                              |
| ----------- | ------- | ------------------------------------------------------------------ |
| `criterion` | `0.8`   | Benchmarks (`embedding_trim`, `embedding_compression`)             |
| `hegeltest` | `0.54`  | Property-based / parameterized test helpers used by the core tests |
| `rand`      | `0.10`  | Random data generation in unit tests and benches                   |
| `tempfile`  | `3`     | Temporary directories/files in unit tests                          |

### `docbert-core` feature relationships

`docbert-core` controls the model-backend feature mapping:

```toml
[features]
default = []
mkl = ["docbert-pylate/mkl"]
accelerate = ["docbert-pylate/accelerate"]
metal = ["docbert-pylate/metal"]
cuda = ["docbert-pylate/cuda", "docbert-plaid/cuda"]
```

The CUDA feature also runs the [core build script](../crates/docbert-core/build.rs).
It compiles [the transfer before token pooling](../crates/docbert-core/src/embedding/pack.cu)
to PTX targeting compute capability 8.0. The script checks `NVCC`, then
`$CUDA_PATH/bin/nvcc`, then `nvcc` on the search path. CPU and Metal builds
skip this step. See the [CUDA environment](cuda-audit.md#test-environment)
for the compiler and GPU used in testing.

### Notes on primary core dependencies

#### `docbert-pylate`

`docbert-pylate` is the primary ColBERT integration layer.

`docbert-core` uses `docbert-pylate` for these functions:

- The model loading in `model_manager.rs`
- The query and document encoding
- The similarity computation for reranking.

The workspace has a copy of `docbert-pylate` under `crates/docbert-pylate`. `docbert-pylate` is a Rust-only fork of [`pylate-rs`](https://github.com/lightonai/pylate-rs). This fork starts from pylate-rs 1.0.4. The fork removes the upstream Python, WebAssembly, and npm packaging layers. Only code inside the workspace uses the crate. The crate uses the version number of the workspace release, not the upstream version number.

#### `tantivy`

`docbert-core` uses `tantivy` for these functions:

- The schema definition
- The lexical indexes on disk or in memory
- BM25 retrieval
- The collection and path lookups
- The fuzzy-matching support.

#### `heed`

`heed` is the [LMDB](https://www.symas.com/lmdb) wrapper for the two primary local databases:

- `config.db`
- `embeddings.db`

`docbert-core` uses `heed` to keep these items:

- The collection and config data
- The document metadata
- The collection Merkle snapshots
- The retrieval settings
- The chunk byte offsets
- The embedding matrix.

The LMDB reader and writer locks let many processes use one data dir at the same time. These processes include `docbert mcp` and the CLI. `docbert` does not open files in the pre-1.0 redb format. The `docbert clean` command sets these files to the initial state.

#### `rkyv`

`docbert-core` uses `rkyv` to keep these typed structures in a stable binary format:

- The document metadata
- The Merkle snapshot structures.

#### `ignore`

`docbert-core` uses `ignore` in `walker.rs` for the recursive search of files. This search has these functions:

- The hidden-file filtering
- The supported-extension filtering
- The Git-ignore rules, when the collection root is a Git repo.

#### `pdf_oxide`

`docbert-core` uses `pdf_oxide` in `preparation.rs`. `pdf_oxide` loads the PDF bytes and converts the PDFs to markdown when possible. When the markdown output is empty, `docbert-core` uses the extracted text.

## `crates/docbert-plaid`

`docbert-plaid` is the workspace-local crate for the PLAID multi-vector index. ColBERT late-interaction retrieval uses this index. `docbert-plaid` has no dependency on `docbert-core`. `docbert-core` has a dependency on `docbert-plaid`.

### Direct dependencies

| Dependency    | Version  | Role in current code                                                                  |
| ------------- | -------- | ------------------------------------------------------------------------------------- |
| `bytemuck`    | `1.25.1` | Efficient `f32`/byte conversions for on-disk index serialization                      |
| `candle-core` | `0.11.0` | Tensor ops for k-means assignment and MaxSim batch matmul (GPU under the `cuda` flag) |
| `rand`        | `0.10`   | Randomized centroid initialization                                                    |
| `tempfile`    | `3`      | Publish a completed PLAID index by atomic replacement and isolate round-trip tests    |
| `thiserror`   | `2`      | Error definitions                                                                     |

### Direct dev-dependencies

| Dependency  | Version | Role in current tests                                   |
| ----------- | ------- | ------------------------------------------------------- |
| `criterion` | `0.8`   | Benchmarks (`kmeans`, `codec`, `search`, `build_index`) |
| `hegeltest` | `0.54`  | Property-based / parameterized test helpers             |
| `rand`      | `0.10`  | Random fixtures for kmeans/MaxSim tests                 |

### `docbert-plaid` feature relationships

```toml
[features]
default = []
cuda = ["candle-core/cuda"]
```

## `crates/docbert-pylate`

`docbert-pylate` is the Rust-only fork of [pylate-rs](https://github.com/lightonai/pylate-rs). This fork starts from pylate-rs 1.0.4. The workspace has a copy of it. The fork removes the upstream Python, WebAssembly, and npm packaging layers. The crate uses the version number of the workspace release, not the upstream version number.

`docbert-pylate` contains the model loading, the query and document encoding, and the token-level similarity work for the ColBERT-family late-interaction models. `docbert-core::ModelManager` uses this work.

### Direct dependencies

| Dependency            | Version   | Role in current code                                                                         |
| --------------------- | --------- | -------------------------------------------------------------------------------------------- |
| `candle-core`         | `0.11.0`  | Tensor representation and ops for inference                                                  |
| `candle-nn`           | `0.11.0`  | Neural-network primitives used by the model stack                                            |
| `candle-transformers` | `0.11.0`  | Transformer building blocks (ModernBERT encoder, pooling, and other blocks)                  |
| `candle-flash-attn`   | `0.11.0`  | Optional flash-attention kernel. It is active only with the `cuda` feature                   |
| `tokenizers`          | `0.23`    | HuggingFace tokenizer runtime (`onig` backend)                                               |
| `serde`               | `1.0.228` | Model config / metadata deserialization                                                      |
| `serde_json`          | `1.0.150` | JSON parsing for model configuration files                                                   |
| `thiserror`           | `2.0.18`  | Error definitions                                                                            |
| `hf-hub`              | `1`       | Downloads model weights and configs from HuggingFace (`blocking`, `rustls-tls`, no defaults) |
| `kodama`              | `0.3.0`   | Hierarchical Ward clustering used by token-pooling encode paths                              |
| `rayon`               | `1.12.0`  | Parallelism in encoding/batching paths                                                       |

### Direct dev-dependencies

| Dependency  | Version   | Role in current tests                       |
| ----------- | --------- | ------------------------------------------- |
| `anyhow`    | `1.0.103` | Loose error chaining inside test helpers    |
| `criterion` | `0.8`     | Benchmarks (`encode_batch_size`)            |
| `hegeltest` | `0.54`    | Property-based / parameterized test helpers |

### CUDA build dependency

The optional `cudaforge` build dependency compiles the custom CUDA
kernels. The CUDA build also needs the pinned CUTLASS headers.

### `docbert-pylate` feature relationships

```toml
[features]
default = []
metal = ["candle-core/metal", "candle-nn/metal", "candle-transformers/metal"]
cuda = [
  "candle-core/cuda",
  "candle-nn/cuda",
  "candle-transformers/cuda",
  "dep:candle-flash-attn",
  "dep:cudaforge",
]
mkl = ["candle-core/mkl", "candle-nn/mkl", "candle-transformers/mkl"]
accelerate = ["candle-core/accelerate", "candle-nn/accelerate", "candle-transformers/accelerate"]
```

`docbert-core`'s `mkl`, `accelerate`, `metal`, and `cuda` features activate these leaf flags.

## Cross-crate relationships

A few relationships are more important than the version list.

### `docbert` uses `docbert-core`

The application crate uses the core crate for these items:

- `ConfigDb`
- `DataDir`
- `EmbeddingDb`
- `SearchIndex`
- `ModelManager`
- search functions
- document preparation and indexing helpers

### Feature flags flow from app to core to `docbert-pylate`

The feature chain is:

```text
docbert feature -> docbert-core feature -> docbert-pylate / docbert-plaid backend features
```

For example:

```text
cargo build -p docbert --features cuda
    -> enables docbert-core/cuda
    -> docbert-core/cuda enables docbert-pylate/cuda and docbert-plaid/cuda
```

## Related references

- [`architecture.md`](./architecture.md)
- [`pipeline.md`](./pipeline.md)
- [`storage.md`](./storage.md)
- [`library-usage.md`](./library-usage.md)
