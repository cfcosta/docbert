//! Bridge between docbert's embedding database and the `docbert-plaid`
//! crate.
//!
//! This module is thin by design: it translates between docbert's native
//! types (`EmbeddingDb`, `DataDir`, candle tensors) and `docbert-plaid`'s
//! algorithm-facing types (`DocumentTokens`, `Index`, flat `&[f32]`).
//! The actual PLAID machinery (k-means, residual codec, IVF, search) all
//! lives in `docbert-plaid`. This module manages the search snapshot.
//!
//! Lifecycle:
//!
//! - [`build_index_from_embedding_db`] scans every stored embedding,
//!   flattens it into a `DocumentTokens` row, and hands the whole corpus
//!   to `docbert_plaid::index::build_index`.
//! - [`save_index`] / [`load_index`] persist the result under
//!   [`crate::DataDir::plaid_index`].
//! - [`search`] runs a query tensor through the stored index and returns
//!   ranked `(doc_id, score)` pairs.
//!
//! MCP semantic and hybrid search share the last deserialized index.
//! Publishing a new file invalidates the snapshot on the next load.

use std::sync::{Arc, Mutex, OnceLock};

use candle_core::Tensor;
use docbert_plaid::{
    index::{
        self as plaid_index,
        DocumentTokens,
        Index as PlaidIndex,
        IndexParams,
    },
    persistence,
    search::{self as plaid_search, SearchParams},
    update::{self as plaid_update, IndexUpdate},
};

use crate::{
    data_dir::DataDir,
    embedding_db::EmbeddingDb,
    error::{Error, Result},
};

/// Parameters controlling how the PLAID index is trained over docbert's
/// embeddings.
///
/// The defaults (via [`PlaidBuildParams::default`]) are tuned for a
/// small personal-notes corpus: 256 coarse centroids with 2-bit residual
/// quantization and a generous k-means iteration cap. Larger corpora
/// typically want proportionally more centroids.
#[derive(Debug, Clone, Copy)]
pub struct PlaidBuildParams {
    /// Number of coarse centroids trained by k-means.
    pub k_centroids: usize,
    /// Residual quantization bit-width per dimension (typically 2 or 4).
    pub nbits: u32,
    /// Upper bound on k-means iterations during training.
    pub max_kmeans_iters: usize,
}

impl Default for PlaidBuildParams {
    fn default() -> Self {
        Self {
            k_centroids: 256,
            nbits: 2,
            max_kmeans_iters: 20,
        }
    }
}

/// A scored document returned by a PLAID search over docbert's corpus.
///
/// This mirrors `docbert_plaid::search::SearchResult` but is re-exported
/// so callers don't have to reach into the inner crate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaidResult {
    pub doc_id: u64,
    pub score: f32,
}

/// Build a PLAID index over every embedding currently stored in
/// `embedding_db`.
///
/// All embeddings must share the same dimensionality (enforced here with
/// a clear error; normally guaranteed by the encoder). Empty databases
/// produce a [`Error::Config`] rather than a panic so callers can treat
/// "nothing indexed yet" as a recoverable state.
pub fn build_index_from_embedding_db(
    embedding_db: &EmbeddingDb,
    params: PlaidBuildParams,
) -> Result<PlaidIndex> {
    // First pass: read every entry's 8-byte header to learn its shape.
    // This lets us validate a uniform dim and preallocate the pool with
    // the exact final size — preventing mid-build `Vec::extend` doublings
    // from briefly tripling peak RSS on a multi-GB corpus.
    let shapes = embedding_db.list_shapes()?;
    if shapes.is_empty() {
        return Err(Error::Config(
            "cannot build PLAID index: embedding_db is empty".to_string(),
        ));
    }

    let dim = shapes[0].2 as usize;
    let mut total_tokens: usize = 0;
    for &(id, n_tokens, this_dim) in &shapes {
        if this_dim as usize != dim {
            return Err(Error::Config(format!(
                "cannot build PLAID index: embedding {id} has dim \
                 {this_dim}, expected {dim}",
            )));
        }
        total_tokens += n_tokens as usize;
    }

    if total_tokens < params.k_centroids {
        return Err(Error::Config(format!(
            "cannot build PLAID index: need at least {} tokens for \
             {} centroids, got {total_tokens}",
            params.k_centroids, params.k_centroids,
        )));
    }

    // Second pass: load matrices one at a time, copy their tokens into
    // the pool, and drop each matrix before the next load. Peak memory
    // is now `pool + one matrix`, not `pool + every matrix`.
    let mut pool: Vec<f32> = Vec::with_capacity(total_tokens * dim);
    let mut doc_meta: Vec<(u64, usize)> = Vec::with_capacity(shapes.len());
    for (id, n_tokens, _) in shapes {
        let Some(matrix) = embedding_db.load(id)? else {
            continue;
        };
        pool.extend_from_slice(&matrix.data);
        doc_meta.push((id, n_tokens as usize));
    }

    let index_params = IndexParams {
        dim,
        nbits: params.nbits,
        k_centroids: params.k_centroids,
        max_kmeans_iters: params.max_kmeans_iters,
    };

    Ok(plaid_index::build_index_from_pool(
        pool,
        doc_meta,
        index_params,
    )?)
}

/// Apply the given sync deltas to `existing`, reusing its codec.
///
/// `changed_ids` are doc_ids whose embeddings have changed since the
/// last build (treated as upserts: the old entry is removed, new
/// tokens are read from `embedding_db` and encoded against the
/// existing codec). `deleted_ids` are removed outright.
///
/// Returns [`Error::Config`] if any `changed_ids` entry is missing
/// from `embedding_db`, or if the stored dimensionality disagrees
/// with the existing index — the caller is responsible for falling
/// back to a full rebuild in those cases.
///
/// Does not re-train centroids or the residual codec. For a corpus
/// whose distribution hasn't drifted much, this is strictly cheaper
/// than [`build_index_from_embedding_db`] since k-means and quantizer
/// training are skipped; the heavy work reduces to encoding just the
/// `changed_ids` tokens.
pub fn update_index_from_embedding_db(
    embedding_db: &EmbeddingDb,
    existing: PlaidIndex,
    changed_ids: &[u64],
    deleted_ids: &[u64],
) -> Result<PlaidIndex> {
    let dim = existing.params.dim;
    let mut upserts: Vec<DocumentTokens> =
        Vec::with_capacity(changed_ids.len());
    for &id in changed_ids {
        let Some(matrix) = embedding_db.load(id)? else {
            return Err(Error::Config(format!(
                "cannot update PLAID index: changed doc_id {id} not found \
                 in embedding_db",
            )));
        };
        let this_dim = matrix.dimension as usize;
        if this_dim != dim {
            return Err(Error::Config(format!(
                "cannot update PLAID index: doc {id} has dim {this_dim} \
                 but index expects {dim}",
            )));
        }
        upserts.push(DocumentTokens {
            doc_id: id,
            tokens: matrix.data,
            n_tokens: matrix.num_tokens as usize,
        });
    }

    Ok(plaid_update::apply_update(
        existing,
        IndexUpdate {
            deletions: deleted_ids,
            upserts: &upserts,
        },
    )?)
}

/// Incrementally sync `existing` against `embedding_db` for an explicit
/// list of chunk ids and a separate explicit deletion list.
///
/// Callers are expected to derive both lists from the per-document
/// chunk manifests (`ConfigDb::doc_chunks`) so that:
///
/// 1. `upsert_chunk_ids` is the deduplicated union of every chunk
///    referenced by the documents that changed during this pass — the
///    bridge re-reads each chunk's tokens from `embedding_db` and
///    re-encodes them against the existing codec.
/// 2. `deleted_chunk_ids` is whichever chunks the old index still
///    remembers but no live document owns any more (the chunk_owners
///    list collapsed to empty after the update).
///
/// Returns [`Error::Config`] when a chunk in `upsert_chunk_ids` is
/// missing from `embedding_db` or has a dimensionality that doesn't
/// match the index. Returns a fresh `PlaidIndex` with the same codec.
pub fn update_index_with_chunks(
    embedding_db: &EmbeddingDb,
    existing: PlaidIndex,
    upsert_chunk_ids: &[u64],
    deleted_chunk_ids: &[u64],
) -> Result<PlaidIndex> {
    use std::collections::HashSet;

    let dim = existing.params.dim;

    let mut seen: HashSet<u64> = HashSet::with_capacity(upsert_chunk_ids.len());
    let mut upserts: Vec<DocumentTokens> =
        Vec::with_capacity(upsert_chunk_ids.len());
    for &chunk_doc_id in upsert_chunk_ids {
        if !seen.insert(chunk_doc_id) {
            // apply_update rejects duplicate ids in one batch; the
            // caller deduplicates, but be defensive in case a
            // dedup-by-content path slips up.
            continue;
        }
        let Some(matrix) = embedding_db.load(chunk_doc_id)? else {
            return Err(Error::Config(format!(
                "cannot update PLAID index: chunk {chunk_doc_id} not found \
                 in embedding_db",
            )));
        };
        let this_dim = matrix.dimension as usize;
        if this_dim != dim {
            return Err(Error::Config(format!(
                "cannot update PLAID index: chunk {chunk_doc_id} has dim \
                 {this_dim} but index expects {dim}",
            )));
        }
        upserts.push(DocumentTokens {
            doc_id: chunk_doc_id,
            tokens: matrix.data,
            n_tokens: matrix.num_tokens as usize,
        });
    }

    // Deletions are the caller-supplied list, restricted to chunks
    // the old index actually carries — silently ignoring stragglers
    // keeps the bridge safe to call on disjoint inputs.
    let known: HashSet<u64> = existing.doc_ids.iter().copied().collect();
    let deletions: Vec<u64> = deleted_chunk_ids
        .iter()
        .copied()
        .filter(|id| known.contains(id))
        .filter(|id| !seen.contains(id))
        .collect();

    Ok(plaid_update::apply_update(
        existing,
        IndexUpdate {
            upserts: &upserts,
            deletions: &deletions,
        },
    )?)
}

/// Write `index` to the canonical PLAID index path under `data_dir`.
pub fn save_index(index: &PlaidIndex, data_dir: &DataDir) -> Result<()> {
    persistence::save(index, &data_dir.plaid_index())?;
    // Drop any cached copy: mtime alone can miss a same-second,
    // same-length rewrite on coarse-timestamp filesystems.
    *plaid_index_cache()
        .lock()
        .expect("plaid index cache poisoned") = None;
    Ok(())
}

/// Load the PLAID index from `data_dir` if one has been built.
///
/// Returns `Ok(None)` when the file does not exist — callers typically
/// treat that as "fall back to the linear-scan semantic leg".
///
/// Always deserializes from disk and hands back an owned index; the
/// index-update path needs that ownership. Read-only per-query callers
/// should prefer [`load_index_cached`].
pub fn load_index(data_dir: &DataDir) -> Result<Option<PlaidIndex>> {
    let path = data_dir.plaid_index();
    if !path.exists() {
        return Ok(None);
    }
    Ok(Some(persistence::load(&path)?))
}

/// A rebuild can publish the same number of bytes in one filesystem
/// tick. On Unix the new file identity distinguishes that replacement.
#[derive(PartialEq)]
struct IndexVersion {
    path: std::path::PathBuf,
    modified: std::time::SystemTime,
    len: u64,
    #[cfg(unix)]
    identity: (u64, u64),
}

impl IndexVersion {
    fn read(
        path: &std::path::Path,
        file: &std::fs::File,
    ) -> std::io::Result<Self> {
        let meta = file.metadata()?;
        Ok(Self {
            path: path.to_owned(),
            modified: meta.modified()?,
            len: meta.len(),
            #[cfg(unix)]
            identity: {
                use std::os::unix::fs::MetadataExt;
                (meta.dev(), meta.ino())
            },
        })
    }
}

pub(crate) struct CachedIndex {
    version: IndexVersion,
    index: Arc<PlaidIndex>,
    #[cfg(feature = "cuda")]
    resident: Mutex<Option<Arc<plaid_search::ResidentIndex>>>,
}

type IndexCache = Mutex<Option<Arc<CachedIndex>>>;

/// One process normally serves one data directory. Another directory
/// evicts the previous entry without disturbing in-flight queries.
fn plaid_index_cache() -> &'static IndexCache {
    static CACHE: OnceLock<IndexCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

/// Shared counterpart to [`load_index`]. Checks path, size, modification
/// time and (on Unix) device and inode on each call. A successful
/// [`save_index`] in this process also clears the entry explicitly.
pub fn load_index_cached(
    data_dir: &DataDir,
) -> Result<Option<Arc<PlaidIndex>>> {
    Ok(cached_index(data_dir, plaid_index_cache())?
        .map(|entry| Arc::clone(&entry.index)))
}

fn cached_index(
    data_dir: &DataDir,
    cache: &IndexCache,
) -> Result<Option<Arc<CachedIndex>>> {
    let path = data_dir.plaid_index();
    let mut guard = cache.lock().expect("plaid index cache poisoned");
    let file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if guard
                .as_ref()
                .is_some_and(|entry| entry.version.path == path)
            {
                *guard = None;
            }
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };

    let version = IndexVersion::read(&path, &file)?;
    if let Some(entry) = guard.as_ref()
        && entry.version == version
    {
        return Ok(Some(Arc::clone(entry)));
    }

    // Share one load between concurrent cold requests. Already-running
    // queries retain their own Arc and never hold the cache lock.
    *guard = None;
    let entry = Arc::new(CachedIndex {
        version,
        index: Arc::new(persistence::load_from_file(file)?),
        #[cfg(feature = "cuda")]
        resident: Mutex::new(None),
    });
    *guard = Some(Arc::clone(&entry));
    Ok(Some(entry))
}

/// Obtain a single version for the lifetime of a semantic or hybrid query.
pub(crate) fn for_search(data_dir: &DataDir) -> Result<Arc<CachedIndex>> {
    cached_index(data_dir, plaid_index_cache())?.ok_or(Error::PlaidIndexMissing)
}

// The ranking policy depends on the index and device alone. Transient
// memory pressure can change how we read rows, never which rows we score.
const CACHE_BUDGET: usize = 512 << 20;

fn cache_bound(tokens: usize, dim: usize, docs: usize) -> Option<usize> {
    // F32 rows and at most two U32 offsets per document, including
    // the end of each decode batch. Overflow always means too large.
    let rows = tokens.checked_mul(dim)?.checked_mul(4)?;
    let bytes = rows.checked_add(docs.checked_mul(8)?)?;
    (rows > 0 && docs > 0 && bytes <= CACHE_BUDGET).then_some(bytes)
}

fn cuda_cache_bytes(index: &PlaidIndex) -> Option<usize> {
    if !docbert_plaid::device::default_device().is_cuda() {
        return None;
    }
    cache_bound(index.num_tokens(), index.params.dim, index.num_documents())
}

impl CachedIndex {
    pub(crate) fn search(
        &self,
        query: &Tensor,
        top_k: usize,
    ) -> Result<Vec<PlaidResult>> {
        validate_query_dim(&self.index, query)?;
        let bound = cuda_cache_bytes(&self.index);
        #[cfg(feature = "cuda")]
        if let Some(bytes) = bound {
            if let Some(snapshot) = self.snapshot(bytes)? {
                tracing::debug!("PLAID exhaustive search with resident rows");
                return Ok(convert_results(
                    snapshot.search_tensor(query, top_k)?,
                ));
            }
            tracing::debug!("PLAID exhaustive search with streamed rows");
            return Ok(convert_results(
                plaid_search::search_exhaustive_tensor(
                    &self.index,
                    query,
                    top_k,
                )?,
            ));
        }
        let flat = flatten_query(&self.index, query)?;
        search_uncached(&self.index, &flat, top_k, bound)
    }

    #[cfg(feature = "cuda")]
    fn snapshot(
        &self,
        bytes: usize,
    ) -> Result<Option<Arc<plaid_search::ResidentIndex>>> {
        // Serialize preparation only. Once built, all callers share the
        // immutable snapshot without holding either cache lock.
        let mut entry =
            self.resident.lock().expect("plaid snapshot cache poisoned");
        if let Some(cached) = &*entry {
            return Ok(Some(Arc::clone(cached)));
        }
        // Allow scratch for a 64 MiB decode chunk, GEMM and query
        // encoding. Low headroom must never change which rows we score.
        const HEADROOM: usize = 256 << 20;
        if !docbert_plaid::device::device_memory_info()
            .is_some_and(|(free, _)| free.saturating_sub(bytes) >= HEADROOM)
        {
            tracing::debug!(bytes, "PLAID streaming rows on a busy device");
            return Ok(None);
        }
        let Some(resident) =
            plaid_search::ResidentIndex::try_new(&self.index, CACHE_BUDGET)?
        else {
            return Ok(None);
        };
        tracing::debug!(
            bytes = resident.storage_bytes(),
            "PLAID prepared CUDA snapshot"
        );
        let resident = Arc::new(resident);
        *entry = Some(Arc::clone(&resident));
        Ok(Some(resident))
    }
}

/// Evict the cached CUDA search snapshot and release CUDA's async
/// memory pool back to the driver.
///
/// Thin re-export of [`docbert_plaid::device::release_cached_device_memory`]
/// so downstream callers (notably the CLI's `rebuild`/`sync` commands)
/// can request the trim without adding `docbert-plaid` as a direct
/// dependency. See the inner function's doc comment for why this
/// matters: without it, the encoder's ModernBert caches keep the
/// ~3.47 GB pool tensor the PLAID builder needs out of reach on 12 GB
/// cards.
///
/// Returns the underlying candle error as [`Error::Config`] so callers
/// don't have to know about candle.
pub fn release_cached_device_memory() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        *plaid_index_cache()
            .lock()
            .expect("plaid index cache poisoned") = None;
    }
    docbert_plaid::device::release_cached_device_memory().map_err(|e| {
        Error::Config(format!("failed to release CUDA memory pool: {e}"))
    })
}

/// Search `index` with a ColBERT-shaped `query_embedding` and return the
/// top-`top_k` `(doc_id, score)` pairs.
///
/// `query_embedding` must be a 2-D tensor of shape `[n_query_tokens, dim]`
/// as returned by [`crate::ModelManager::encode_query`]. This one-shot
/// call uses the same scoring policy as MCP. On eligible CUDA indexes
/// it streams every row because the caller has no persistent cache.
pub fn search(
    index: &PlaidIndex,
    query_embedding: &Tensor,
    top_k: usize,
) -> Result<Vec<PlaidResult>> {
    validate_query_dim(index, query_embedding)?;
    let bound = cuda_cache_bytes(index);
    if bound.is_some() && query_embedding.device().is_cuda() {
        tracing::debug!("PLAID exhaustive search with streamed rows");
        return Ok(convert_results(plaid_search::search_exhaustive_tensor(
            index,
            query_embedding,
            top_k,
        )?));
    }
    let query = flatten_query(index, query_embedding)?;
    search_uncached(index, &query, top_k, bound)
}

fn search_uncached(
    index: &PlaidIndex,
    query: &[f32],
    top_k: usize,
    cache_bound: Option<usize>,
) -> Result<Vec<PlaidResult>> {
    let params = if cache_bound.is_some() {
        tracing::debug!("PLAID exhaustive search with streamed rows");
        SearchParams::exhaustive(top_k)
    } else {
        tracing::debug!("PLAID shortlist search");
        SearchParams::paper_defaults(top_k)
    };
    Ok(convert_results(plaid_search::search(index, query, params)?))
}

fn validate_query_dim(
    index: &PlaidIndex,
    query_embedding: &Tensor,
) -> Result<(usize, usize)> {
    let (query_tokens, query_dim) = query_embedding.dims2()?;
    if query_dim != index.params.dim {
        return Err(Error::Config(format!(
            "PLAID query has dim {query_dim} but index expects {}",
            index.params.dim,
        )));
    }
    Ok((query_tokens, query_dim))
}

fn flatten_query(
    index: &PlaidIndex,
    query_embedding: &Tensor,
) -> Result<Vec<f32>> {
    let (query_tokens, query_dim) = validate_query_dim(index, query_embedding)?;
    let query_flat: Vec<f32> = query_embedding
        .contiguous()?
        .to_device(&candle_core::Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    debug_assert_eq!(query_flat.len(), query_tokens * query_dim);

    Ok(query_flat)
}

fn convert_results(out: Vec<plaid_search::SearchResult>) -> Vec<PlaidResult> {
    out.into_iter()
        .map(|r| PlaidResult {
            doc_id: r.doc_id,
            score: r.score,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Seed an embedding db with three tiny, well-separated documents
    /// (two in one cluster, one in another).
    fn seed_small_db(db: &EmbeddingDb) {
        // doc 1: two tokens in "origin" cluster
        db.store(1, 2, 2, &[0.0, 0.0, 0.1, 0.1]).unwrap();
        // doc 2: two tokens in "far" cluster
        db.store(2, 2, 2, &[10.0, 10.0, 10.1, 9.9]).unwrap();
        // doc 3: one token near origin
        db.store(3, 1, 2, &[0.05, -0.05]).unwrap();
    }

    fn small_build_params() -> PlaidBuildParams {
        PlaidBuildParams {
            k_centroids: 2,
            nbits: 2,
            max_kmeans_iters: 50,
        }
    }

    #[test]
    fn build_from_empty_db_returns_config_error() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();

        let err = build_index_from_embedding_db(&db, small_build_params())
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)));
    }

    #[test]
    fn build_index_reads_every_stored_document() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);

        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        assert_eq!(index.num_documents(), 3);
        let mut ids = index.doc_ids.clone();
        ids.sort();
        assert_eq!(ids, vec![1, 2, 3]);
    }

    #[test]
    fn build_rejects_mixed_dimensionalities() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        db.store(1, 1, 2, &[0.0, 0.0]).unwrap();
        db.store(2, 1, 3, &[1.0, 2.0, 3.0]).unwrap();

        let err = build_index_from_embedding_db(&db, small_build_params())
            .unwrap_err();
        match err {
            Error::Config(msg) => {
                assert!(msg.contains("dim"), "unexpected message: {msg}");
            }
            other => panic!("expected Config error, got {other:?}"),
        }
    }

    #[test]
    fn build_rejects_when_total_tokens_below_k_centroids() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        db.store(1, 1, 2, &[0.0, 0.0]).unwrap();

        let mut params = small_build_params();
        params.k_centroids = 16;
        let err = build_index_from_embedding_db(&db, params).unwrap_err();
        match err {
            Error::Config(msg) => assert!(msg.contains("centroids")),
            other => panic!("expected Config error, got {other:?}"),
        }
    }

    #[test]
    fn save_and_load_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let db = EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();
        seed_small_db(&db);

        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        save_index(&index, &data_dir).unwrap();

        let loaded = load_index(&data_dir).unwrap().expect("present");
        assert_eq!(loaded.doc_ids, index.doc_ids);
        assert_eq!(loaded.codec.centroids, index.codec.centroids);
    }

    #[test]
    fn load_returns_none_when_no_index_exists() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        assert!(load_index(&data_dir).unwrap().is_none());
    }

    #[test]
    fn cached_load_reuses_until_index_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        assert!(load_index_cached(&data_dir).unwrap().is_none());

        let db = EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        save_index(&index, &data_dir).unwrap();

        // The cache is one process-wide entry, so a concurrently
        // running test hitting its own data dir can evict ours between
        // the two loads; retry a few times instead of flaking.
        let reused = (0..3).any(|_| {
            let first = load_index_cached(&data_dir).unwrap().expect("built");
            let second = load_index_cached(&data_dir).unwrap().expect("built");
            Arc::ptr_eq(&first, &second)
        });
        assert!(reused, "unchanged index file should be served from cache");

        // A rewrite must be picked up on the next load. Interference
        // can only cause extra reloads, never a stale hit, so these
        // assertions are race-free.
        let stale = load_index_cached(&data_dir).unwrap().expect("built");
        db.store(4, 1, 2, &[5.0, 5.0]).unwrap();
        let bigger =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        save_index(&bigger, &data_dir).unwrap();
        let fresh = load_index_cached(&data_dir).unwrap().expect("rebuilt");
        assert!(!Arc::ptr_eq(&stale, &fresh));
        assert_eq!(fresh.num_documents(), 4);
    }

    #[cfg(unix)]
    #[test]
    fn identical_size_and_mtime_cannot_hide_an_atomic_replacement() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let db = EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();
        seed_small_db(&db);
        let mut index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        let path = data_dir.plaid_index();
        let cache = IndexCache::new(None);
        persistence::save(&index, &path).unwrap();
        let first = cached_index(&data_dir, &cache).unwrap().unwrap();
        let same = cached_index(&data_dir, &cache).unwrap().unwrap();
        assert!(Arc::ptr_eq(&first, &same));

        // Simulate another process. It cannot clear our in-process cache.
        index.doc_ids[0] = 404;
        persistence::save(&index, &path).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(first.version.modified)
            .unwrap();
        let second = cached_index(&data_dir, &cache).unwrap().unwrap();
        assert_eq!(first.version.modified, second.version.modified);
        assert_eq!(first.version.len, second.version.len);
        assert_ne!(first.version.identity, second.version.identity);
        assert_ne!(first.index.doc_ids[0], 404);
        assert_eq!(second.index.doc_ids[0], 404);

        std::fs::remove_file(&path).unwrap();
        assert!(cached_index(&data_dir, &cache).unwrap().is_none());
        assert!(cache.lock().unwrap().is_none());
        assert_eq!(second.index.doc_ids[0], 404);
    }

    #[test]
    fn cache_budget_includes_offsets_and_rejects_overflow() {
        assert_eq!(CACHE_BUDGET, 512 * 1024 * 1024);
        let rows = (CACHE_BUDGET - 8) / 4;
        assert_eq!(cache_bound(rows, 1, 1), Some(CACHE_BUDGET));
        assert_eq!(cache_bound(rows + 1, 1, 1), None);
        assert_eq!(cache_bound(rows, 1, 2), None);
        assert_eq!(cache_bound(812_287, 128, 9_000), Some(415_962_944));
        assert_eq!(cache_bound(3_026_227, 128, 37_567), None);
        for n in [0, usize::MAX] {
            assert_eq!(cache_bound(n, 1, 1), None);
            assert_eq!(cache_bound(1, n, 1), None);
            assert_eq!(cache_bound(1, 1, n), None);
        }
    }

    #[test]
    fn small_index_scores_every_chunk_only_on_cuda() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = DataDir::new(tmp.path());
        let db = EmbeddingDb::open(&dir.embeddings_db()).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        persistence::save(&index, &dir.plaid_index()).unwrap();
        let entry =
            cached_index(&dir, &IndexCache::new(None)).unwrap().unwrap();
        // The zero query misses the paper threshold. Exhaustive search
        // must return every document with tied zero scores.
        let query =
            Tensor::from_slice(&[0f32, 0.], (1, 2), &candle_core::Device::Cpu)
                .unwrap();
        let hits = entry.search(&query, 10).unwrap();
        assert_eq!(hits, search(&index, &query, 10).unwrap());
        if docbert_plaid::device::default_device().is_cuda() {
            assert_eq!(
                hits.iter()
                    .map(|r| (r.doc_id, r.score.to_bits()))
                    .collect::<Vec<_>>(),
                [(1, 0), (2, 0), (3, 0)]
            );
        } else {
            assert!(hits.is_empty());
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA with space for a snapshot"]
    fn cuda_snapshot_is_shared_across_workers_and_invalidated_on_replace() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = DataDir::new(tmp.path());
        let db = EmbeddingDb::open(&dir.embeddings_db()).unwrap();
        seed_small_db(&db);
        let mut index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        let cache = IndexCache::new(None);
        persistence::save(&index, &dir.plaid_index()).unwrap();
        let first = cached_index(&dir, &cache).unwrap().unwrap();
        // Simulate insufficient headroom without exhausting the device.
        assert!(first.snapshot(usize::MAX).unwrap().is_none());
        let q = Tensor::from_slice(
            &[0.4f32, 0.2],
            (1, 2),
            &candle_core::Device::Cpu,
        )
        .unwrap();
        let run = |entry: &CachedIndex| entry.search(&q, 3).unwrap();
        let expected = search(&index, &q, 3).unwrap();
        std::thread::scope(|scope| {
            let workers = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        let entry =
                            cached_index(&dir, &cache).unwrap().unwrap();
                        assert_eq!(run(&entry), expected);
                        entry.resident.lock().unwrap().as_ref().unwrap().clone()
                    })
                })
                .collect::<Vec<_>>();
            let snapshots = workers
                .into_iter()
                .map(|w| w.join().unwrap())
                .collect::<Vec<_>>();
            for next in &snapshots[1..] {
                assert!(Arc::ptr_eq(&snapshots[0], next));
            }
        });
        index.doc_ids[0] = 404;
        persistence::save(&index, &dir.plaid_index()).unwrap();
        let second = cached_index(&dir, &cache).unwrap().unwrap();
        assert!(second.resident.lock().unwrap().is_none());
        assert!(run(&second).iter().any(|r| r.doc_id == 404));
        assert_eq!(run(&first), expected);
        let weak =
            Arc::downgrade(first.resident.lock().unwrap().as_ref().unwrap());
        drop(first);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn search_returns_some_document_from_seeded_corpus() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();

        // Use doc 2's direction (10, 10) so the paper-default Stage 2
        // pruning (t_cs = 0.5 for top_k ≤ 10) has a strong query-centroid
        // score to clear — the seeded corpus has huge-magnitude tokens
        // on that side, so picking a small-magnitude query from the
        // other cluster would prune everything and defeat the smoke
        // test. Semantic "nearest cluster wins" is covered by the
        // hegel properties; this test just pins the wiring.
        let c = std::f32::consts::FRAC_1_SQRT_2;
        let query = Tensor::from_slice(
            &[c, c],
            (1, 2),
            &crate::test_util::test_device(),
        )
        .unwrap();

        let results = search(&index, &query, 2).unwrap();
        assert!(!results.is_empty());
        let ids: std::collections::HashSet<u64> =
            results.iter().map(|r| r.doc_id).collect();
        assert!(ids.iter().all(|id| [1u64, 2, 3].contains(id)));
    }

    #[test]
    fn update_with_no_changes_returns_equivalent_index() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        let before_ids = index.doc_ids.clone();
        let before_codec = index.codec.clone();

        let updated =
            update_index_from_embedding_db(&db, index, &[], &[]).unwrap();

        assert_eq!(updated.doc_ids, before_ids);
        assert_eq!(updated.codec.centroids, before_codec.centroids);
        assert_eq!(updated.codec.bucket_cutoffs, before_codec.bucket_cutoffs);
        assert_eq!(updated.codec.bucket_weights, before_codec.bucket_weights);
    }

    #[test]
    fn update_preserves_existing_codec_when_adding_a_new_doc() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        let before_codec = index.codec.clone();

        // Introduce a new document after the codec has been frozen.
        db.store(4, 1, 2, &[0.2, -0.3]).unwrap();

        let updated =
            update_index_from_embedding_db(&db, index, &[4], &[]).unwrap();

        assert!(updated.doc_ids.contains(&4));
        assert_eq!(updated.codec.centroids, before_codec.centroids);
        assert_eq!(updated.codec.bucket_cutoffs, before_codec.bucket_cutoffs);
        assert_eq!(updated.codec.bucket_weights, before_codec.bucket_weights);
    }

    #[test]
    fn update_removes_deleted_docs() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();

        let updated =
            update_index_from_embedding_db(&db, index, &[], &[2]).unwrap();

        assert!(!updated.doc_ids.contains(&2));
        assert!(updated.doc_ids.contains(&1));
        assert!(updated.doc_ids.contains(&3));
    }

    #[test]
    fn update_reads_replacement_tokens_for_changed_id_from_db() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        let old_encoded = index.doc_tokens_vec(index.position_of(1).unwrap());

        // Overwrite doc 1's embedding with tokens from the far cluster.
        // After update, the encoded centroid_id should flip — proving
        // the bridge re-read tokens from the db rather than reusing
        // the cached encoding.
        db.store(1, 2, 2, &[10.0, 10.0, 10.1, 9.9]).unwrap();

        let updated =
            update_index_from_embedding_db(&db, index, &[1], &[]).unwrap();

        let pos = updated.position_of(1).expect("doc 1 must survive update");
        let new_encoded = &updated.doc_tokens_vec(pos);
        assert_eq!(new_encoded.len(), 2);
        assert_ne!(
            *new_encoded, old_encoded,
            "update must re-encode from the db's current tokens",
        );
    }

    #[test]
    fn update_errors_when_changed_id_is_missing_from_db() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();

        let err = update_index_from_embedding_db(&db, index, &[999], &[])
            .unwrap_err();
        match err {
            Error::Config(msg) => {
                assert!(
                    msg.contains("999"),
                    "message should cite the id: {msg}"
                );
                assert!(msg.contains("not found"));
            }
            other => panic!("expected Config error, got {other:?}"),
        }
    }

    #[test]
    fn update_errors_on_dim_mismatch_between_index_and_db() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db); // dim=2 entries
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();

        // Insert a 3-D embedding that the 2-D index can't possibly
        // encode against its trained centroids.
        db.store(42, 1, 3, &[1.0, 2.0, 3.0]).unwrap();

        let err =
            update_index_from_embedding_db(&db, index, &[42], &[]).unwrap_err();
        match err {
            Error::Config(msg) => {
                assert!(
                    msg.contains("dim"),
                    "message should mention dim: {msg}"
                );
            }
            other => panic!("expected Config error, got {other:?}"),
        }
    }

    #[test]
    fn update_with_chunks_rewrites_a_touched_chunk() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        let old_encoded = index.doc_tokens_vec(index.position_of(1).unwrap());

        db.store(1, 2, 2, &[10.0, 10.0, 10.1, 9.9]).unwrap();

        let updated = update_index_with_chunks(&db, index, &[1], &[]).unwrap();

        let pos = updated.position_of(1).expect("chunk 1 survives upsert");
        assert_ne!(
            updated.doc_tokens_vec(pos),
            old_encoded,
            "the touched chunk must be re-encoded with the new tokens",
        );
    }

    #[test]
    fn update_with_chunks_only_deletions_prunes_chunks() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        let before_codec = index.codec.clone();

        let updated = update_index_with_chunks(&db, index, &[], &[2]).unwrap();

        assert!(!updated.doc_ids.contains(&2));
        assert_eq!(updated.codec.centroids, before_codec.centroids);
    }

    #[test]
    fn update_with_chunks_errors_on_dim_mismatch() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db); // dim=2 entries
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();

        // Replace chunk 1 with a 3-D embedding — incompatible with the
        // 2-D codec on the existing index.
        db.remove(1).unwrap();
        db.store(1, 1, 3, &[1.0, 2.0, 3.0]).unwrap();

        let err = update_index_with_chunks(&db, index, &[1], &[]).unwrap_err();
        match err {
            Error::Config(msg) => assert!(
                msg.contains("dim"),
                "expected dim-related message, got: {msg}"
            ),
            other => panic!("expected Config error, got {other:?}"),
        }
    }

    #[test]
    fn update_with_chunks_preserves_untouched_chunks_verbatim() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();
        let untouched_2 = index.doc_tokens_vec(index.position_of(2).unwrap());
        let untouched_3 = index.doc_tokens_vec(index.position_of(3).unwrap());

        db.store(1, 1, 2, &[0.15, -0.15]).unwrap();

        let updated = update_index_with_chunks(&db, index, &[1], &[]).unwrap();

        assert_eq!(
            updated.doc_tokens_vec(updated.position_of(2).unwrap()),
            untouched_2,
        );
        assert_eq!(
            updated.doc_tokens_vec(updated.position_of(3).unwrap()),
            untouched_3,
        );
    }

    #[test]
    fn search_rejects_dim_mismatch() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        seed_small_db(&db);
        let index =
            build_index_from_embedding_db(&db, small_build_params()).unwrap();

        // Index was trained with dim=2; query has dim=3.
        let bad_query = Tensor::from_slice(
            &[1.0f32, 2.0, 3.0],
            (1, 3),
            &crate::test_util::test_device(),
        )
        .unwrap();

        let err = search(&index, &bad_query, 1).unwrap_err();
        match err {
            Error::Config(msg) => assert!(msg.contains("dim")),
            other => panic!("expected Config error, got {other:?}"),
        }
    }
}
