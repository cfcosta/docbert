# Pipeline

## What the pipeline does

docbert's pipeline has two related parts:

- **indexing** finds the files, prepares the searchable body, updates Tantivy, writes the embeddings, and records the metadata.
- **retrieval** changes a query into a sequence of results. Then it adds the titles and the snippets, and reads the documents from disk.

The CLI and MCP server share the retrieval pipeline. The CLI manages indexing.

## Source files and indexed data

A collection is a filesystem root with a name. docbert keeps this data in `config.db`.

The pipeline uses these types of data:

- **Source files on disk** in the collection roots
- **`tantivy/`** for lexical search
- **`embeddings.db`** for ColBERT embeddings
- **`plaid.idx`** for the PLAID multi-vector index (the storage for the semantic part)
- **`config.db`** for the collection data, document metadata, chunk byte offsets, configuration, and collection Merkle snapshots.

The source files on disk are part of the read path. docbert reads the file data from disk when it adds data to the results. docbert also reads the file data when it gets a document. docbert does not use the index as the only data source.

## Indexing pipeline

## When indexing occurs

When you add a collection, docbert does not index it.

Indexing occurs through these operations:

- `docbert sync`
- `docbert rebuild`
- `docbert reindex`

`docbert reindex` is PLAID-only. It rebuilds the semantic index from the embeddings and does not encode again.

Both `sync` and `rebuild` use the same operations to find files, prepare documents, write metadata, and write snapshots.

## Stage 1: collection discovery

Discovery starts in `docbert_core::walker::discover_files`. This function does these steps:

- It examines the collection root and all subdirectories.
- It ignores the files and directories with names that start with `.`.
- It includes only these file extensions: `.md`, `.txt`, and `.pdf`.
- It puts the file modification time into `DiscoveredFile.mtime`.
- It puts the file list in sequence by relative path.
- It uses file symlinks when they point to files with these extensions.
- It ignores the symlinks that point to a missing file. It also prevents directory-cycle problems.

### Git ignore rules

Discovery uses Git rules, but only when the collection root is a Git repo.

If there is a `collection_root/.git` directory, discovery obeys these rules:

- `.gitignore`
- Git ignore files in subdirectories
- `.git/info/exclude`
- Git global excludes.

If the collection root is not a Git repo, a `.gitignore` file has no effect on indexing.

docbert obeys these rules in all indexing operations.

## Stage 2: which work to do

The step to select the work is different for `sync` and `rebuild`.

### `docbert sync`

`sync` selects the changed files in `crates/docbert/src/indexing.rs`. `sync` does these steps:

1. It finds the files with `walker::discover_files`.
2. It calculates a new collection Merkle snapshot from these files.
3. It compares this snapshot with the previous snapshot in `config.db`.
4. It divides the paths into three groups: new files, changed files, and deleted files.
5. It changes the deleted paths into stable document IDs.
6. It indexes and embeds only the new and changed files, and removes the data for the deleted files.

The Merkle snapshot diff controls which files docbert selects. docbert keeps `mtime` in `DocumentMetadata` as metadata for each document. docbert does not use `mtime` to find the changed files.

### `docbert rebuild`

`rebuild` does not select only the changes. `rebuild` does these steps:

1. It finds the files that docbert can index in the specified collection(s).
2. It removes the previous indexed data for these collections (the flags control this).
3. It reads the files again.
4. It re-indexes the files, re-embeds them, or does the two operations.
5. It writes a new collection snapshot only after docbert completes the rebuild.

The rebuild modes are:

- The default rebuild re-indexes all files and computes missing embeddings.
- `--index-only` removes and rebuilds Tantivy and the document metadata. It does not remove the embeddings and does not make them again.
- `--embeddings-only` updates the manifests, embeddings and metadata and skips Tantivy.
- `--refresh-embeddings` also recomputes cached chunks. It works with a full rebuild or `--embeddings-only`. Duplicate chunks still share one computation per batch.

If you set `--index-only` and `--embeddings-only` together, docbert does not read the documents. It updates only the metadata and the snapshots for these files.

## Stage 3: how docbert reads and prepares documents

docbert reads files through `docbert_core::ingestion::load_documents`. This function reads the files at the same time. It keeps the files with load errors and the files that it reads correctly in different groups.

Each file that docbert reads correctly becomes a `SearchDocument` with these parts:

- A stable document ID from the collection and relative path
- The relative path
- The title
- The searchable body
- Optional raw data or metadata, for some sources
- The `mtime`.

### How docbert prepares Markdown and text

For markdown and text data, docbert does these steps:

- It removes the YAML frontmatter from the searchable body.
- It gets the title from the first Markdown `# ` heading, if the file has one.
- It uses the filename without the extension if the file has no `# ` heading.

### How docbert prepares PDF files

docbert can index PDF files. The PDF steps are:

- docbert changes the PDF bytes to markdown when possible.
- If the change to markdown gives no text, docbert uses the raw text from the PDF.
- docbert then uses this text for the title and the embeddings, the same as the other document data.

### Load errors

Files that docbert cannot read or prepare do not stop discovery. docbert records these files as load errors. The files that docbert reads correctly continue through indexing and embedding.

## Stage 4: lexical indexing with Tantivy

Lexical indexing writes the prepared document body into `SearchIndex`.

For each prepared document, docbert keeps these fields:

- The full string of the document ID
- The numeric document ID
- The collection name
- The relative path
- The title
- The searchable body
- The `mtime`.

docbert commits a batch after it adds the prepared documents.

During `sync` and `rebuild`:

- docbert removes the deleted documents from Tantivy before it commits new work.
- `rebuild` can remove a full collection from Tantivy before it adds documents again.

## Stage 5: chunking and embedding

docbert embeds ColBERT-style document chunks. docbert makes these chunks from the prepared searchable body.

docbert makes the chunks with these parameters:

- The chunk size is in characters, not in tokens.
- docbert calculates the default chunk size from the model's `document_length` in `config_sentence_transformers.json` (approximately `document_length * 4` characters). docbert uses `300` tokens when `document_length` is not available.
- The overlap default is `0`.
- If the selected model path is local and has `config_sentence_transformers.json`, docbert reads `document_length` and calculates the chunk size from it.

Each chunk ID depends on its text and the model ID. Identical chunks
can share a single embedding across documents. Each document retains
its ordered list of chunks, including repeated text.

### CUDA document batches

DocBERT sorts chunks from longest to shortest and limits the padded
tokens in each batch. The default on CUDA is 64 × 300 tokens for
GTE-ModernColBERT-v1. Two batches can run at the same time when
the BF16 encoder has the tested GTE layout, the token budget per
batch is at most 19,200 and the GPU has at least 2 GiB free when
DocBERT starts the second stream. The encoder copies the loaded
weights directly on the GPU once, when it first has two batches to run.
A query-only server never needs that extra copy.

Each stream processes complete batches using the same kernels.
The encoder waits for the second result and copies it onto the
first stream before restoring input order. A leftover batch runs
on its own. If a CUDA allocation runs out of memory during a pair,
the encoder drops the extra weights and retries those batches in
order. Both attempts use the original token masks.

See the [document measurements](benchmarks/cuda/automatic/README.md#document-encoding)
for the memory cost, encoder times and complete indexing runs.

### Token pooling on CUDA

After encoding, DocBERT computes the full matrix of token dot products
for each padded chunk. A CUDA kernel checks both arrays for nonfinite
values, including padding. For each chunk it copies the valid vectors
and the dot products above the diagonal to the CPU in row order. The
CPU uses those values to compute cosine distances, run Ward clustering
and average the token vectors in each cluster.

Other devices, unsupported layouts and CUDA batches without space for
the temporary buffer use the dense transfer. Both layouts use the same
encoder lengths, distance calculation, clustering and storage format.
See the [indexing measurements](benchmarks/cuda/embedding/README.md#fresh-indexing)
for whole-process times, transfer volumes and checks on the saved data.

### Chunk byte offsets

docbert writes the byte offset and length of each chunk in the source document to the `doc_chunks` manifest in `config.db`. docbert keeps this manifest with the embeddings. The manifest holds one entry for each document.

The search code gets these offsets through `ConfigDb::get_chunk_offset_for_doc`. This function shows the correct byte range of the best chunk to the callers (see `FinalResult.best_chunk_doc_id`).

### Empty semantic bodies

docbert makes no embedding chunks if the prepared searchable body is empty.

This property is important for frontmatter-only documents. These documents can have metadata and a lexical entry, but they give no semantic embeddings.

### Embedding storage

For each batch the CLI plans chunks and checks which embeddings
already exist. It queues each distinct missing chunk once, encodes it
and commits it to `embeddings.db`. A full
`docbert rebuild --refresh-embeddings` skips the reuse check.
The CLI then commits the ordered chunk manifests and reverse ownership
entries in `config.db` before updating document metadata. The embedding
and configuration databases have separate transactions.

## Stage 6: metadata and snapshot storage

After docbert indexes and embeds the files correctly, docbert writes the metadata and the collection data.

### Document metadata

`config.db` keeps `DocumentMetadata` with a key of the numeric document ID:

- The collection
- The relative path
- The `mtime`.

### Collection snapshots

Collection Merkle snapshots record the files in each collection. docbert uses them to select files in a subsequent `sync`.

The snapshots have these properties:

- `sync` calculates the new snapshot first, but keeps it only after docbert completes all the work.
- `rebuild` calculates and keeps a new snapshot only after docbert completes the rebuild.

If docbert does not complete the indexing or the change step, docbert keeps the previous snapshot.

## Retrieval pipeline

## Search modes

docbert has two primary search modes:

- **hybrid**: a BM25 part on Tantivy and a ColBERT/PLAID part, with Reciprocal Rank Fusion
- **semantic**: only ColBERT/PLAID retrieval through all the documents.

The two search modes must have a PLAID index. If the index is missing, the search gives `Error::PlaidIndexMissing`. The commands `docbert sync`, `docbert rebuild`, and `docbert reindex` make the index.

CLI `search` and MCP `search` use hybrid search by default. CLI `ssearch`
and MCP `semantic_search` select semantic-only retrieval. CLI `search --bm25-only`
and MCP `bm25_search` need only the lexical index.

## Hybrid search sequence

DocBERT runs hybrid search in `docbert_core::search::run`. Once the
encoder is loaded on CUDA, a worker runs the BM25 lookup while the
calling thread encodes and scores the query. Fusion waits for both.
Cold searches, CPU searches and searches that cannot start a worker
run the two parts in sequence.

### Step 1: BM25 part

The BM25 part queries Tantivy. It gives a maximum of `100` candidates (the `RRF_CANDIDATE_LIMIT` constant).

The BM25 part has these properties:

- It can keep only the results from one collection.
- It uses fuzzy matching as the default.
- A CLI-only `--no-fuzzy` path uses BM25 retrieval without fuzzy matching.
- A CLI-only `--bm25-only` path does not use the semantic part. It gives the BM25 results directly, with a `min_score` filter.

### Step 2: semantic part

1. Load the current [PLAID snapshot](storage.md#plaid-index-and-cuda-cache)
   and encode the query with the active ColBERT model. Eligible CUDA
   queries [reuse the recorded operations](mcp.md#cuda-query-replay).
2. Score every indexed chunk on CUDA if the decoded index fits 512 MiB.
   On other devices and for larger indexes, select the PLAID shortlist
   and score the surviving chunks. See [scoring](mcp.md#semantic-search-settings).
3. Pass up to 800 highest-scoring chunks to owner lookup. Read owners
   and metadata in one `config.db` read transaction. Drop owners without
   metadata and apply any collection filter.
4. Keep the first and highest chunk score for each eligible document.
   After finding 100 documents, finish reading all chunks tied at the
   cutoff. Break equal document scores by ascending numeric document
   ID and send up to 100 documents to fusion.

### Step 3: Reciprocal Rank Fusion

Reciprocal Rank Fusion puts the two candidate lists together:

- Each document adds `1 / (k + rank_i)` from each list that it is in (`k = 60`, the `RRF_K` constant).
- A document that is not in a list does not add a score from that list.
- docbert puts the results in sequence by the RRF score, from high to low.

The fusion metadata uses the BM25 part when a document is in the two lists. Thus the titles from Tantivy stay. For semantic-only entries, docbert reads the titles again from disk.

### Step 4: result limits

After fusion, docbert does these steps:

- It uses the specified number of results unless you set `--all`.
- It gives each result a 1-based rank.

docbert ignores `min_score` in RRF mode, because the RRF scores do not use the BM25 score range. `min_score` applies in `--bm25-only` mode and in semantic-only search. In semantic-only search, docbert applies `min_score` to the PLAID MaxSim score.

## Semantic-only search sequence

`docbert_core::search::semantic` follows the same steps as the
[hybrid semantic part](#step-2-semantic-part) with a chunk limit of
`max(count × 8, 64)` before checking owners and collections.
It applies `min_score` to the best chunk score for each document, then
keeps up to `count` documents and reads their titles. The CLI's
`--all` checks all returned chunk owners and skips the final truncation.
The earlier chunk limit still
applies, even when MaxSim scores every chunk.

## Result data and document reads

A retrieval result is not the last data that docbert gives to the user.

### Titles

docbert reads the search result titles again from the on-disk data when possible.

As a result, the titles can show the on-disk file. docbert uses the on-disk title, not the previous fallback title from the first-stage index result.

### Snippets and document reads

MCP search tools read the current file to compute line and byte counts.
By default, the result includes a line-numbered snippet around the first
match. When the literal query is absent, it starts at the top of the file.
Use `includeSnippet: false` to omit the snippet. The `get` and `multi_get`
tools and `bert://` resources also read from the collection root.

## End-to-end steps for each interface

## CLI sync/rebuild

For the CLI collection pipeline, docbert does these steps:

1. It finds the specified collection(s).
2. It finds the files that it can index.
3. It selects the `sync` or `rebuild` work.
4. It reads and prepares the correct files.
5. It updates Tantivy.
6. It updates the embeddings.
7. It writes the metadata.
8. It writes the collection snapshot.

## MCP tools

The MCP server exposes search and retrieval through tools and resources.

Refer to [`mcp.md`](./mcp.md) for the MCP response formats.

## Important properties

These pipeline properties are important when you operate docbert:

- When you add a collection, docbert does not index it. You must use `sync` or `rebuild` to index it.
- Git ignore rules are important only when the collection root is a Git repo.
- docbert finds and prepares PDFs in the pipeline.
- `sync` uses collection snapshots to find new, changed, and deleted files.
- Hybrid search and semantic search must have a PLAID index. On a new data directory, the search gives `PlaidIndexMissing` until you use `docbert sync` (or `docbert rebuild` or `docbert reindex`).
- Search results and document reads can show the on-disk data after indexing. docbert reads the titles and snippets again from disk at retrieval time.
- After you change the embedding model, you must do a rebuild before `sync` can continue safely.

## Related documents

- [`architecture.md`](./architecture.md)
- [`storage.md`](./storage.md)
- [`mcp.md`](./mcp.md)
