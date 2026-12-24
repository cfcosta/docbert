# Storage

## Overview

docbert keeps its local state in one data directory.

By default this is the XDG data path for `docbert`. Usually this is:

```text
~/.local/share/docbert/
```

docbert finds the location in this sequence:

1. `--data-dir <path>`
2. `DOCBERT_DATA_DIR`
3. The XDG data directory (`$XDG_DATA_HOME/docbert` or the platform equivalent)

In that root, docbert uses five storage layers:

| Path / system                    | Role                                                                                                              |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `config.db` (+ `config.db-lock`) | collections, contexts, document metadata, chunk manifests and chunk ownership, collection snapshots, and settings |
| `embeddings.db` (+ `…-lock`)     | ColBERT embedding matrices, keyed by content-derived chunk ID                                                     |
| `tantivy/`                       | lexical search index                                                                                              |
| `plaid.idx`                      | PLAID semantic index — compressed centroid assignments over the embeddings for fast MaxSim                        |
| collection roots on disk         | source document contents for indexing, document reads, titles, and snippets                                       |

The `*.db` files are LMDB single-file environments (`NO_SUB_DIR`). The `*-lock` files are LMDB's inter-process lock files. docbert rejects files that use the redb format from before 1.0 when it opens them (see [Legacy formats from releases before 1.0](#legacy-formats-from-releases-before-10)).

docbert does **not** use only the index. The source files in the collection roots that you add stay part of the active system.

## Data directory layout

`DataDir` finds these paths:

```text
<docbert-data-dir>/
  config.db
  embeddings.db
  plaid.idx
  tantivy/
```

docbert makes `tantivy/` when it first opens the search index. The `sync`, `rebuild`, or `reindex` commands make `plaid.idx`. A new data directory does not have `plaid.idx`. Thus `semantic` and `hybrid` search give a `PlaidIndexMissing` error until one of those commands runs.

docbert does **not** keep the collection roots in the data directory, unless you add paths there. The roots can be at other locations on disk.

## Storage functions by layer

## `config.db`

`config.db` is the primary metadata and configuration database.

`ConfigDb` opens a local [LMDB](https://www.symas.com/lmdb) environment through the [`heed`](https://docs.rs/heed) crate. LMDB gives docbert correct cross-process readers and writers. Thus you can safely run `docbert mcp` and CLI commands at the same time on one data directory. Next to the data file, LMDB writes a `<path>-lock` file (`config.db-lock` next to `config.db`) for its inter-process lock. The lock file is small, and docbert makes it again when necessary.

`config.db` has these named LMDB databases:

- `collections`
- `contexts`
- `document_metadata`
- `doc_chunks`
- `chunk_owners`
- `collection_merkle_snapshots`
- `settings`

The CLI and MCP server use this database.

## `embeddings.db`

`embeddings.db` keeps the semantic retrieval data for ColBERT reranking and semantic search.

docbert keeps `embeddings.db` apart from `config.db`. The embeddings use much more space than the smaller metadata and config state. docbert also makes the embeddings again frequently, apart from that state.

## `tantivy/`

The `tantivy/` directory keeps the lexical search index. It holds Tantivy's on-disk format (segment files and `meta.json`). docbert makes this directory when it first opens the index.

docbert uses it for:

- Hybrid-search candidate lists
- The CLI and MCP retrieval paths that use BM25 or fuzzy search
- Collection-wide delete or rebuild operations that rewrite the lexical state

## Collection roots on disk

The collection roots that you add stay the primary source for the document contents.

Docbert uses source files in these operations.

- The `sync` and `rebuild` commands find and read files from the collection roots
- docbert makes search result titles and snippets again from the files on disk when possible
- The CLI and MCP retrieval tools read the files from disk
- Semantic search examines the on-disk contents to find if a document has a non-empty semantic body

So docbert keeps **indexed state** on the local disk. But docbert continues to use the active filesystem for many read operations.

## `config.db` details

## Encoding model

`config.db` does not use a SQL schema.

`config.db` is an LMDB environment with seven active named databases. The keys have types (`&str` or `u64`). docbert keeps the values as binary blobs, and `ConfigDb` decodes them.

The encoding patterns:

- Most typed structs use checked `rkyv` serialization.
- docbert keeps the string settings as encoded string values.

## Table: `collections`

Purpose:

- Maps a collection name to its filesystem root.

Shape:

- Key: the collection name (`&str`)
- Value: the encoded path string blob

Examples:

- `notes -> /home/user/notes`
- `docs -> /srv/wiki`

All the runtime parts use this table to find where a document is on disk.

## Table: `contexts`

Purpose:

- Keeps the context descriptions that a person writes for URIs, for example `bert://notes`.

Shape:

- Key: the URI string
- Value: the encoded description string blob

In most cases, retrieval and MCP flows use this for the collection or document context text.

## Table: `document_metadata`

Purpose:

- Keeps the primary per-document metadata that connects doc IDs to collection paths.
- Gives lookup by short doc ID or relative path.
- Records the file mtimes for the metadata.

Shape:

- Key: the numeric document ID (`u64`)
- Value: the serialized `DocumentMetadata`

`DocumentMetadata` contains:

- `collection`
- `relative_path`
- `mtime`

Important notes:

- docbert calculates the numeric ID from `(collection, relative_path)`. The same values always give the same ID.
- Merkle snapshots control `sync` change detection, and not only these mtimes.
- docbert uses the metadata to find and delete documents, to add information to the results, and to find the semantic-search candidates.

## Table: `doc_chunks`

Purpose:

- Keeps each document's chunk manifest. The manifest is the list of the chunks in sequence. docbert divided the document into these chunks. Each entry has the byte range that the chunk uses in the source file.

Shape:

- Key: the numeric document ID (`u64`)
- Value: the list of `DocChunkEntry` records in sequence

Each `DocChunkEntry` contains:

- `chunk_doc_id`: the content-derived ID of the chunk, and the same ID that keys the chunk's row in `embeddings.db`
- `start_byte`: the byte offset where the chunk starts in the source document
- `byte_len`: the byte length of the chunk in the source document

Important notes:

- Chunk IDs are content-derived. Thus the same chunk text can be in many documents at different byte offsets. The manifest is the per-document record of those offsets.
- The same chunk text can appear twice in one document. This makes two entries with the same ID and different byte ranges.
- docbert calculates `ChunkByteOffset` values from the manifest with `ConfigDb::get_chunk_offset_for_doc(doc_num_id, chunk_doc_id)`. docbert does not keep them for each chunk ID.
- The search code finds a chunk's byte range. It gives `FinalResult.best_chunk_doc_id` to `get_chunk_offset_for_doc`. If a manifest or chunk entry is missing, docbert gives no chunk-range information.
- docbert writes this during `sync` and `rebuild`. `ConfigDb::remove_doc_chunks` and `batch_remove_doc_chunks` remove it. These update `chunk_owners` in the same transaction and keep the embedding rows.

## Table: `chunk_owners`

Purpose:

- A reverse index from chunk ID to the documents that contain it.

Shape:

- Key: the chunk ID (`u64`)
- Value: the numeric document IDs of the documents that contain the chunk, in numeric sequence. Each ID is in the list one time only.

Important notes:

- docbert updates this and `doc_chunks` in the same LMDB write transaction. Each manifest write or removal changes the applicable `chunk_owners` lists. docbert removes a `chunk_owners` entry when its list is empty.
- This lets documents use the same chunk text. docbert keeps a record of each document that uses the chunk. Semantic search uses this to map a chunk hit in the PLAID index back to each document that contains the chunk.
- `docbert clean` uses it for garbage collection. If a chunk ID has no document in `chunk_owners`, its embedding row is an orphan. `docbert clean` removes the orphan rows.

## Table: `collection_merkle_snapshots`

Purpose:

- Keeps one Merkle snapshot for each collection.
- Lets `sync` compare snapshots to find new, changed, and deleted files.

Shape:

- Key: the collection name (`&str`)
- Value: the serialized `Snapshot`

A snapshot includes:

- The collection name
- The root hash
- The directory nodes
- The file leaves

File and directory hashes use BLAKE3.

Important notes:

- `sync` calculates a new snapshot before it does the work. `sync` keeps the snapshot only after the work completes correctly.
- `rebuild` keeps a new snapshot only after it completes correctly.
- If the operation does not complete correctly, docbert keeps the previous snapshot.

## Table: `settings`

Docbert stores retrieval settings as encoded strings.

- `model_name` holds the default retrieval model selected by `docbert model set`.
- `embedding_model` identifies the model used to build the embeddings. A mismatch stops `sync` until the index is rebuilt.

### Older data directories

Opening an existing LMDB file leaves unrelated tables and settings intact.
Older files may still contain conversation history and provider credentials.
The MCP server does not read or expose these records. Protect backups accordingly.
Removing a document's state also deletes its old `doc_content:{doc_id}` and
`doc_meta:{doc_id}` keys without decoding them.

## Snapshot storage and change records

Merkle snapshots are part of the storage model. They give the method that docbert uses to find the changes in a collection.

docbert uses this general flow:

1. It finds the applicable files in a collection.
2. It makes a deterministic Merkle snapshot from those files.
3. It compares that snapshot to the snapshot in `config.db`.
4. It identifies each path as new, changed, or deleted.
5. It updates `tantivy/`, `embeddings.db`, and the metadata.
6. It replaces the snapshot on disk only if the operation completes correctly.

This keeps `config.db` as the primary record of the last indexing view of each collection that fully completed.

## `embeddings.db` details

`embeddings.db` keeps embedding matrices, keyed by numeric chunk IDs.

Chunk IDs are content-derived. Each ID is a hash of the embedding model ID and the chunk text (`chunking::chunk_doc_id`). The same chunk text makes the same ID in each document that contains it. Thus many documents can use one row. One source document usually maps to some rows through its `doc_chunks` manifest.

The storage functions:

- Hybrid search reranking
- Semantic-only search
- Content-addressed embedding cache. docbert keeps the rows when a document changes and when docbert removes the document. Thus a re-index of the same chunk text is a cache hit and not a re-encode.

Only `docbert clean` removes the orphan rows. An orphan row has a chunk ID with no document in `chunk_owners`.

docbert writes each value in this format:

- 4 bytes: the token count (`u32`, little-endian)
- 4 bytes: the embedding dimension (`u32`, little-endian)
- `token_count × dimension × 2` bytes: the `bf16` values (little-endian, 2 bytes each) in row-major sequence

The encoder converts the projection output to `f32` before normalization,
even when the CUDA ModernBERT trunk and projection use `bf16`. Rounding those values to `bf16` for storage
loses precision and can affect near ties. The writer rejects nonfinite
components, including finite inputs that overflow when rounded. The PLAID
codec later quantizes residuals to 2 bits per dimension by default.

A bf16 component uses 2 bytes. An f32 component uses 4 bytes. `embeddings.db` uses much more space than the other files in the data directory. Thus the bf16 layout makes `embeddings.db` smaller.

Entries from docbert releases before 1.0 had row-major `f32` data. docbert does not decode that layout. Reads give an error that points to `docbert clean`. `docbert clean` removes the rows that do not decode. It also removes the per-document state. Thus the next `sync` re-embeds the applicable documents (see [Legacy formats from releases before 1.0](#legacy-formats-from-releases-before-10)).

The embeddings use the most space of all docbert data. Thus `embeddings.db` usually uses the most disk space in docbert.

## PLAID index and CUDA cache

A writer creates a temporary file beside `plaid.idx` and publishes the
finished index by atomic replacement. Keep enough disk space for both
versions during a write. A failed write leaves the previous index
available. This replacement covers one file. The LMDB databases and
Tantivy commit separately.

The process shares one deserialized index across requests. It checks
the path, modification time, length and, on Unix, device and inode on
the same open handle that supplies the bytes. A replacement or removal
invalidates that entry on the next lookup. In-flight queries can finish
with their previous version. Two versions may briefly occupy memory
during a refresh. On systems without Unix file identity, avoid replacing
an index externally while preserving both length and modification time.

For CUDA searches the process also keeps a decoded copy of that
version when its size bound fits 512 MiB. The bound in bytes is
`4 × pooled_token_count × dimension + 8 × indexed_chunk_count`.
The actual allocation for offsets depends on the number of nonempty
chunks and batches. Before preparing the copy, docbert checks for at
least 256 MiB of free VRAM beyond the estimate. It streams the same rows
if that check fails. This check cannot reserve memory against competing
processes. See [semantic search settings](mcp.md#semantic-search-settings).

## Tantivy storage details

The `tantivy/` directory keeps the lexical index entries for each prepared document.

The schema includes:

- The document ID string (kept)
- The numeric document ID (kept, fast)
- The collection (kept, fast)
- The relative path (kept)
- The title (kept, indexed with English stemming and 2x boost)
- The body (indexed with English stemming, **not kept**)
- The mtime (kept, fast)

Important notes:

- Tantivy keeps sufficient metadata to add information to retrieval results. Tantivy does not keep the body. The body bytes are only in the inverted index.
- Tantivy is **not** the only source of the titles, snippets, or document contents that docbert gives.

## Storage lifecycle by operation

## `docbert collection add`

`docbert collection add` writes to these:

- `config.db` `collections`

`docbert collection add` does not write to these:

- `embeddings.db`
- `tantivy/`
- collection snapshots

## `docbert sync`

`sync` can update these:

- `tantivy/`
- `embeddings.db`
- `plaid.idx` (docbert makes it again, or updates it for the touched documents)
- `config.db` `document_metadata`
- `config.db` `doc_chunks` and `chunk_owners`
- `config.db` `settings` through `embedding_model`
- `config.db` `collection_merkle_snapshots`

`sync` can remove these:

- deleted documents from Tantivy
- the chunk manifests of deleted documents from `config.db` `doc_chunks`, with the applicable `chunk_owners` entries
- deleted document metadata and legacy document settings from `config.db`

`sync` does not remove embedding rows. They stay in `embeddings.db` as a content-addressed cache. Only `docbert clean` removes embedding rows.

## `docbert rebuild`

`rebuild` can remove these and make them again:

- `tantivy/`
- `plaid.idx`
- `config.db` `document_metadata`
- `config.db` `doc_chunks` and `chunk_owners`
- `config.db` `collection_merkle_snapshots`

`rebuild` also updates this:

- `config.db` `settings.embedding_model`

`rebuild` keeps `embeddings.db`. A full rebuild replaces manifests,
document artifacts and Tantivy entries. Chunks with matching text and
model ID reuse their cached embedding by default. The key excludes
the implementation version, device, precision and model revision.
Use `docbert rebuild --refresh-embeddings` to replace those rows after an
encoder correction or a change to the weights under the same name.
The command only updates chunks it can read. Keep every collection
root available and check warnings before relying on the new index.

## `docbert reindex`

`reindex` rewrites only this:

- `plaid.idx`

`reindex` does not read or write the source files, embeddings, Tantivy, or other `config.db` tables. `reindex` retrains the PLAID index over all embeddings in `embeddings.db`. Use `reindex` only when the PLAID builder parameters changed (centroid count, codec bit-width, k-means iterations) and the embeddings stay correct.

## Operational notes

## Rebuildability

The source files stay the primary source. Thus docbert can make most of these again from disk:

- The Tantivy entries
- The embeddings
- The metadata
- The collection snapshots

A rebuild does **not** make all the data in `config.db` again from the documents. docbert keeps some state only in `config.db`. This state includes the collections, contexts and model settings.

## Model mismatch safety

docbert uses `embedding_model` in `config.db` as a safety check.

You can change to a different embedding model. If you then run `sync`, docbert does not mix the previous and new embeddings. docbert tells you to run `rebuild`.

## Schema compatibility

On open, `ConfigDb` makes sure that `config.db` contains the necessary named LMDB databases.

### Legacy formats from releases before 1.0

docbert 1.0 removed all migration paths for data from previous releases. `docbert clean` is the only command that repairs legacy data. It finds each legacy artifact and repairs only the necessary data. To see the changes first, use `--dry-run`. `docbert clean` repairs these legacy artifacts:

- **redb-format `config.db` or `embeddings.db`** (releases before 1.0): `ConfigDb::open` and `EmbeddingDb::open` read the first nine bytes and reject redb files. `clean` repairs them below the open layer. For a legacy `embeddings.db`, `clean` deletes it, `plaid.idx`, and the per-document state. The collections stay in the database, and the next `sync` re-embeds all the documents. For a legacy `config.db`, `clean` removes all data in the data directory. Then you must add the collections again.
- **`f32`-layout embedding rows** (pre-bf16 releases): reads reject them. `clean` removes the rows and removes the document state. Thus `sync` re-embeds the applicable documents. `clean` keeps and reuses the rows that are in the bf16 layout.
- **`plaid.idx` versions 1–2**: docbert rejects them. `docbert reindex` (or a full `rebuild`) makes the index again from the embeddings in `embeddings.db`.

docbert does not make or touch `.redb-bak` files. If previous releases made `.redb-bak` files, delete them by hand.

### Hard schema breaks

The LMDB env can report a database type or layout that is not correct. This does not occur frequently. Then docbert gives a configuration error. docbert tells you to make a backup of `config.db` and then to remove it.

## Related references

- [`architecture.md`](./architecture.md)
- [`pipeline.md`](./pipeline.md)
