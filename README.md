# docbert

docbert gives editors and agents local document search over [MCP](./docs/mcp.md).
Register a directory and index it with the CLI, then start `docbert mcp` from
your client. The server communicates over standard input and output.
You can also run the same searches from the command line.

Tantivy finds keyword matches. ColBERT scores semantic matches through a
PLAID index. Hybrid search combines the two rankings. Your files and
indexes stay local.

## What it does

docbert has these functions:

- Collections with names in filesystem directories
- Incremental indexing with collection snapshots (`docbert sync`), full index rebuilding (`docbert rebuild`), and PLAID-only reindexing of the embeddings (`docbert reindex`)
- Hybrid search with BM25, ColBERT and reciprocal rank fusion
- Semantic-only search with `docbert ssearch`
- Markdown, plain text, and PDF files as document sources
- Context strings for each collection (`docbert context add/list/remove`) that the retrieval tools use
- Runtime diagnostics through `docbert doctor` (the available accelerators) and `docbert status`
- MCP tools, prompt, and `bert://...` resources through `docbert mcp`
- CPU, CUDA, Metal, Accelerate, and MKL backends through feature flags

## Quick start

```bash
# Register a directory as a collection
# This records the collection but does not index it yet.
docbert collection add ~/notes --name notes

# Index new/changed/deleted files
docbert sync

# Hybrid search (default CLI search path)
docbert search "rust ownership"

# Semantic-only search
docbert ssearch "memory management"

# Keyword-only/BM25-only search
docbert search "nginx config" --bm25-only

# JSON output for scripts
docbert search "release notes" --json

# Start the MCP server over stdio
docbert mcp
```

## Installation

### With Nix

```bash
# CPU build
nix build github:cfcosta/docbert

# CUDA build
nix build github:cfcosta/docbert#docbert-cuda

# Metal build (macOS)
nix build github:cfcosta/docbert#docbert-metal
```

### From source

```bash
git clone https://github.com/cfcosta/docbert
cd docbert

# CPU build
cargo build --release

# CUDA build
cargo build --release --features cuda

# Metal build (macOS)
cargo build --release --features metal
```

## Basic steps

### 1. Add collections

```bash
docbert collection add /path/to/docs --name docs
docbert collection add /path/to/notes --name notes
docbert collection list
```

A collection is a root directory with a name. docbert keeps it in `config.db`.

When you add a collection, docbert does **not** index it. Use `docbert sync` or `docbert rebuild` after you add the collection.

### 2. Index documents

```bash
# Normal incremental update
docbert sync

# Sync one collection only
docbert sync -c notes

# Full rebuild
docbert rebuild

# Rebuild one collection
docbert rebuild -c docs

# Rebuild only the PLAID semantic index from existing embeddings,
# without re-encoding any documents
docbert reindex
```

**Upgrading an existing CUDA ModernBERT collection** — Run
`docbert rebuild --refresh-embeddings` once with the updated binary
and all collection roots available. Earlier CUDA attention could give
wrong embeddings for batches with a maximum width of 66–129 tokens
on models with a 128-token local window. The cache key contains the
model ID and text, so ordinary rebuilds can reuse affected vectors.
`reindex` only trains PLAID. See the [CUDA audit](docs/cuda-audit.md)
for the test cases and precision limits.

With the default BF16 GTE model on CUDA, DocBERT can
[encode two document batches at once](docs/pipeline.md#cuda-document-batches).
It checks the batch size and free GPU memory automatically. A server
that only answers queries never allocates the second copy of the weights.

docbert does these tasks when it indexes files:

- docbert finds the applicable files below each collection root.
- docbert reads `.md`, `.txt`, and `.pdf` files.
- docbert obeys the Git ignore rules only when the collection root is a Git repo.
- docbert uses the collection Merkle snapshots to find the new, changed, and removed files during `sync`.
- docbert keeps the lexical index data, the embeddings, the metadata, and the snapshot data on the local disk.

docbert keeps the embeddings for one model. If the active model is different, `sync` stops. Then `sync` tells you to use `docbert rebuild`.

### 3. Search

```bash
# Hybrid search
docbert search "query"

# Restrict to one collection
docbert search "query" -c notes

# More results
docbert search "query" -n 20

# Return all results instead of the top 10
docbert search "query" --all

# Disable fuzzy matching
docbert search "exact phrase" --no-fuzzy

# Print only matching file paths
docbert search "todo" --files

# Semantic-only search
docbert ssearch "same concept different wording"
```

### 4. Read documents

```bash
# By collection:path
docbert get notes:todo.md

# By short doc id
docbert get "#a1b2c3"

# JSON output
docbert get docs:api.md --json

# Multiple documents by glob
docbert multi-get "**/*.md" -c notes --files
```

## MCP server

The `docbert mcp` command starts a stdio MCP server for editor and agent integrations.

The server exposes `search`, `semantic_search`, `bm25_search`, `get`, `multi_get`
and `status`, the `query` prompt and the `bert://{+path}` resource template.
Run `docbert sync` after changing the source files. It can run while the
server is connected.

For a client that supports the Claude Desktop configuration format, add this
entry to its configuration file.

```json
{
  "mcpServers": {
    "docbert": {
      "command": "docbert",
      "args": ["mcp"]
    }
  }
}
```

Refer to:

- [MCP reference](./docs/mcp.md)

## Model selection

docbert selects the model in this sequence:

1. The `--model <id-or-path>` option
2. The `DOCBERT_MODEL` variable
3. The `model_name` value in `config.db`
4. The built-in default model

You can use these commands:

```bash
docbert model show
docbert model set /path/to/model
docbert model clear
```

To set a different model one time only:

```bash
docbert --model /path/to/model search "query"
```

docbert uses these environment variables:

- `DOCBERT_DATA_DIR`
- `DOCBERT_MODEL`
- `DOCBERT_LOG`
- `DOCBERT_EMBEDDING_BATCH_SIZE`
- `DOCBERT_EMBEDDING_DTYPE`

`DOCBERT_LOG` sets the tracing filter for stderr and overrides `-v`.
`DOCBERT_EMBEDDING_DTYPE` selects encoder precision.
`DOCBERT_EMBEDDING_BATCH_SIZE` limits document batch sizes to control
memory use. Both settings can change embedding values. Keep them fixed
when comparing builds. The former replay, scoring and cache overrides
are ignored. See the [upgrade notes](docs/release-results.md#upgrade).

## Data and storage

By default, docbert keeps its local data in the XDG data directory. The usual path is:

```text
~/.local/share/docbert/
```

This data includes these files:

- `config.db` (an LMDB env, with the `config.db-lock` file adjacent to it)
- `embeddings.db` (an LMDB env, with the `embeddings.db-lock` file adjacent to it)
- `plaid.idx`
- `tantivy/`

The `config.db` and `embeddings.db` files use LMDB through [`heed`](https://docs.rs/heed). Thus, `docbert mcp` and CLI processes can use one data dir at the same time.

docbert rejects data from releases before 1.0 and gives an error. This data includes redb-format files and `f32`-layout embeddings. You can use `docbert clean` to remove this data. Then you can use `docbert sync` to index it again.

The collection roots can be at different locations on the disk.

Refer to:

- [Storage reference](./docs/storage.md)

## How search operates

Hybrid search does a BM25 search and a ColBERT/PLAID search for the same query. Reciprocal Rank Fusion (RRF) then makes one ranking from the two result lists:

1. Tantivy gives a maximum of 100 BM25 candidates (docbert uses fuzzy matching by default).
2. The PLAID semantic index gives a maximum of 100 ColBERT MaxSim candidates for the same query.
3. RRF makes one ranking from the two ranked lists (`k = 60`). Each document gets a score of `1 / (k + rank_i)` from each list that contains it.
4. docbert shows the top `--count` results, or all results with `--all`.

RRF ignores `--min-score` because the RRF scores are not on the BM25 scale. docbert uses `--min-score` in `--bm25-only` mode and in semantic-only search (`docbert ssearch`, MCP `semantic_search`).

Semantic-only search does not do a BM25 search. This search ranks the documents directly with the PLAID index.

With the default BF16 CUDA encoder, DocBERT automatically
[records and replays GPU operations](docs/mcp.md#cuda-query-replay)
for single GTE queries, including those that fill all 48 positions.
The first eligible query takes extra time to record. A running MCP
server reuses that work on later requests. Replay itself requires
no index changes.

MCP and CLI score all indexed chunks on CUDA when
the decoded rows and offsets fit a 512 MiB CUDA cache. MCP reuses
those rows across requests when free memory permits. Larger CUDA
indexes, CPU and Metal use the PLAID shortlist.
Scoring all chunks can change semantic and hybrid
rankings on small CUDA indexes. See [how the scorer is selected](docs/mcp.md#semantic-search-settings)
and the [stdio measurements](docs/benchmarks/cuda/automatic/README.md).

A PLAID index is necessary for the two modes. Without this index, search gives `Error::PlaidIndexMissing`. You can make this index with `docbert sync`, `docbert rebuild`, or `docbert reindex`.

Refer to:

- [Pipeline reference](./docs/pipeline.md)
- [Architecture overview](./docs/architecture.md)

## Reference docs

- [CLI reference](./docs/cli.md)
- [Architecture overview](./docs/architecture.md)
- [Pipeline reference](./docs/pipeline.md)
- [Storage reference](./docs/storage.md)
- [Library usage (`docbert-core`)](./docs/library-usage.md)
- [Dependency reference](./docs/dependencies.md)
- [MCP release results, raw data and upgrade notes](./docs/release-results.md)
- [Automatic CUDA replay, scoring and document batches](./docs/benchmarks/cuda/automatic/README.md)
- [CUDA query embedding and indexing measurements](./docs/benchmarks/cuda/embedding/README.md)
- [CUDA audit and reproducible baselines](./docs/cuda-audit.md)
- [Strata model review and measured CUDA changes](./docs/strata.md)
- [MCP reference](./docs/mcp.md)

## License

MIT OR Apache-2.0
