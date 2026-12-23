use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use crate::{
    config_db::ConfigDb,
    data_dir::DataDir,
    doc_id::{format_document_ref, strip_document_ref_prefix},
    error::Result,
    incremental::DocumentMetadata,
    ingestion,
    model_manager::ModelManager,
    plaid,
    reranker::RankedDocument,
    tantivy_index::{SearchIndex, SearchResult},
};

/// Reciprocal Rank Fusion constant.
///
/// RRF scores a document as `sum(1 / (k + rank_i))` across ranked lists it
/// appears in. Larger `k` flattens the contribution of high ranks; 60 is the
/// value from the original RRF paper and what most hybrid-search systems use.
pub const RRF_K: usize = 60;

/// Number of candidates pulled from each retriever before RRF fusion in
/// [`run`].
pub const RRF_CANDIDATE_LIMIT: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    Semantic,
    Hybrid,
    Bm25,
}

impl SearchMode {
    pub fn as_str(self) -> &'static str {
        match self {
            SearchMode::Semantic => "semantic",
            SearchMode::Hybrid => "hybrid",
            SearchMode::Bm25 => "bm25",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "semantic" => Some(SearchMode::Semantic),
            "hybrid" => Some(SearchMode::Hybrid),
            "bm25" => Some(SearchMode::Bm25),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SearchQuery {
    pub query: String,
    pub collection: Option<String>,
    pub count: usize,
    pub min_score: f32,
}

/// Options for hybrid search.
///
/// The default flow runs BM25 and semantic retrieval independently and fuses
/// them with Reciprocal Rank Fusion. Setting `bm25_only` bypasses the semantic
/// leg entirely and returns BM25 results directly.
///
/// # Examples
///
/// ```
/// use docbert_core::search::SearchParams;
///
/// let params = SearchParams {
///     query: "rust programming".to_string(),
///     count: 10,
///     collection: Some("docs".to_string()),
///     min_score: 0.5,
///     bm25_only: false,
///     no_fuzzy: false,
///     all: false,
/// };
/// ```
#[derive(Debug, Clone)]
pub struct SearchParams {
    /// The search query.
    pub query: String,
    /// Number of results to return.
    pub count: usize,
    /// Search only within this collection.
    pub collection: Option<String>,
    /// Minimum score threshold. Only applied in `bm25_only` mode; ignored
    /// under RRF fusion because fused scores are not on the BM25 scale.
    pub min_score: f32,
    /// Skip the semantic leg and return BM25 results directly (no RRF).
    pub bm25_only: bool,
    /// Disable fuzzy matching in the BM25 leg.
    pub no_fuzzy: bool,
    /// Return all results instead of capping at `count`.
    pub all: bool,
}

/// Options for semantic-only search.
///
/// # Examples
///
/// ```
/// use docbert_core::search::SemanticSearchParams;
///
/// let params = SemanticSearchParams {
///     query: "machine learning concepts".to_string(),
///     collection: None,
///     count: 5,
///     min_score: 0.0,
///     all: false,
/// };
/// ```
#[derive(Debug, Clone)]
pub struct SemanticSearchParams {
    /// The search query.
    pub query: String,
    /// Optional collection filter. When `None`, searches all collections.
    pub collection: Option<String>,
    /// Number of results to return.
    pub count: usize,
    /// Minimum score threshold.
    pub min_score: f32,
    /// Return all results above the score threshold.
    pub all: bool,
}

/// Search result returned by [`run`] or [`semantic`].
///
/// Results are sorted by score, highest first, and ranks are assigned after
/// filtering and limiting.
#[derive(Debug, Clone)]
#[cfg_attr(test, derive(PartialEq))]
pub struct FinalResult {
    /// 1-indexed position in the result list.
    pub rank: usize,
    /// Relevance score (BM25 or ColBERT MaxSim, depending on search mode).
    pub score: f32,
    /// Short hex document identifier (e.g., `"a1b2c3"`).
    pub doc_id: String,
    /// Numeric document identifier (key in embedding/metadata databases).
    pub doc_num_id: u64,
    /// Collection this document belongs to.
    pub collection: String,
    /// Relative file path within the collection.
    pub path: String,
    /// Document title extracted from content or filename.
    pub title: String,
    /// Numeric ID of the best-scoring chunk for this document, when the
    /// result came from the semantic leg. `None` for BM25-only matches
    /// where there is no per-chunk score, and for documents the
    /// semantic leg never surfaced. Equal to `doc_num_id` when chunk 0
    /// (the base chunk) was the best match.
    pub best_chunk_doc_id: Option<u64>,
}

/// Run the hybrid search pipeline.
///
/// When `bm25_only` is `false` (the default), BM25 and semantic retrieval
/// run independently and are fused with Reciprocal Rank Fusion:
///
/// 1. **BM25 leg** — Tantivy returns up to [`RRF_CANDIDATE_LIMIT`] candidates,
///    with optional fuzzy matching.
/// 2. **Semantic leg** — the prebuilt PLAID index at
///    [`DataDir::plaid_index`] is queried with the encoded query tokens
///    to produce up to [`RRF_CANDIDATE_LIMIT`] candidates. If no PLAID
///    index is present, the call fails with [`crate::error::Error::PlaidIndexMissing`]
///    so the caller can surface a clear "run `docbert sync`" message.
/// 3. **RRF fusion** — ranks from both lists are combined as
///    `sum(1 / (k + rank))` with `k = `[`RRF_K`].
/// 4. **Limit** — the top `count` fused results are returned, unless
///    `all` is set.
///
/// When `bm25_only` is `true`, the semantic leg is skipped entirely and
/// the PLAID index is not touched. `min_score` is ignored in the RRF
/// path because fused scores are not on the BM25 scale.
///
/// # Examples
///
/// ```no_run
/// use docbert_core::{ConfigDb, DataDir, SearchIndex, ModelManager};
/// use docbert_core::search::{run, SearchParams};
///
/// # let tmp = tempfile::tempdir().unwrap();
/// let data_dir = DataDir::new(tmp.path());
/// let index = SearchIndex::open_in_ram().unwrap();
/// let config_db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();
/// let mut model = ModelManager::new();
///
/// let params = SearchParams {
///     query: "rust programming".to_string(),
///     count: 10,
///     collection: None,
///     min_score: 0.0,
///     bm25_only: true,
///     no_fuzzy: false,
///     all: false,
/// };
///
/// // bm25_only skips the semantic leg; no PLAID index is required.
/// let results = run(&params, &index, &config_db, &data_dir, &mut model).unwrap();
/// for r in &results {
///     println!("{}: {} (score {:.3})", r.rank, r.title, r.score);
/// }
/// ```
pub fn run(
    args: &SearchParams,
    search_index: &SearchIndex,
    config_db: &ConfigDb,
    data_dir: &DataDir,
    model: &mut ModelManager,
) -> Result<Vec<FinalResult>> {
    if args.bm25_only {
        return execute_bm25_only(args, search_index);
    }

    rrf(args, search_index, config_db, data_dir, model)
}

fn execute_bm25_only(
    args: &SearchParams,
    search_index: &SearchIndex,
) -> Result<Vec<FinalResult>> {
    let bm25_limit = 1000;
    let bm25_results = run_bm25_leg(
        search_index,
        &args.query,
        args.collection.as_deref(),
        args.no_fuzzy,
        bm25_limit,
    )?;

    if bm25_results.is_empty() {
        return Ok(vec![]);
    }

    let filtered: Vec<FinalResult> = bm25_to_final(&bm25_results)
        .into_iter()
        .filter(|r| r.score >= args.min_score)
        .collect();

    let limit = if args.all { filtered.len() } else { args.count };
    Ok(filtered
        .into_iter()
        .take(limit)
        .enumerate()
        .map(|(i, mut r)| {
            r.rank = i + 1;
            r
        })
        .collect())
}

/// Keep the CUDA context on the caller's thread. Only the independent
/// Tantivy lookup moves to a worker. Cold and CPU queries remain serial.
fn retrieve_both<L: Send, S>(
    overlap: bool,
    lexical: impl Fn() -> Result<L> + Sync,
    semantic: impl FnOnce() -> Result<S>,
) -> Result<(L, S)> {
    if !overlap {
        return Ok((lexical()?, semantic()?));
    }
    std::thread::scope(|scope| {
        let Ok(worker) =
            std::thread::Builder::new().spawn_scoped(scope, &lexical)
        else {
            return Ok((lexical()?, semantic()?));
        };
        let semantic = semantic();
        // As with sequential retrieval, lexical failures take precedence.
        let lexical = worker
            .join()
            .unwrap_or_else(|e| std::panic::resume_unwind(e))?;
        Ok((lexical, semantic?))
    })
}

fn rrf(
    args: &SearchParams,
    search_index: &SearchIndex,
    config_db: &ConfigDb,
    data_dir: &DataDir,
    model: &mut ModelManager,
) -> Result<Vec<FinalResult>> {
    let (bm25_results, (sem_metadata, sem_ranked)) = retrieve_both(
        model.loaded_on_cuda(),
        || {
            run_bm25_leg(
                search_index,
                &args.query,
                args.collection.as_deref(),
                args.no_fuzzy,
                RRF_CANDIDATE_LIMIT,
            )
        },
        || {
            run_semantic_leg(
                config_db,
                data_dir,
                model,
                &args.query,
                args.collection.as_deref(),
                RRF_CANDIDATE_LIMIT,
            )
        },
    )?;

    if bm25_results.is_empty() && sem_ranked.is_empty() {
        return Ok(vec![]);
    }

    // RRF fusion on ranked doc_num_id lists
    let bm25_ids: Vec<u64> =
        bm25_results.iter().map(|r| r.doc_num_id).collect();
    let sem_ids: Vec<u64> = sem_ranked.iter().map(|r| r.doc_num_id).collect();
    let fused = rrf_fuse(&[&bm25_ids, &sem_ids], RRF_K);

    // Build FinalResults, preferring BM25-side metadata (which already carries
    // title) and falling back to semantic-side metadata for docs that only
    // surfaced semantically. The semantic-side carries the winning chunk
    // id (when known) so search consumers can surface that chunk's byte
    // range; a doc that only surfaced via BM25 has no chunk-level score
    // and gets `None`.
    let bm25_lookup: HashMap<u64, &SearchResult> =
        bm25_results.iter().map(|r| (r.doc_num_id, r)).collect();
    let sem_best_chunk: HashMap<u64, Option<u64>> = sem_ranked
        .iter()
        .map(|r| (r.doc_num_id, r.best_chunk_doc_id))
        .collect();

    let mut results: Vec<FinalResult> = fused
        .into_iter()
        .filter_map(|(doc_num_id, score)| {
            let best_chunk_doc_id =
                sem_best_chunk.get(&doc_num_id).copied().unwrap_or(None);
            if let Some(bm25) = bm25_lookup.get(&doc_num_id) {
                return Some(FinalResult {
                    rank: 0,
                    score,
                    doc_id: short_doc_id(doc_num_id, &bm25.doc_id),
                    doc_num_id,
                    collection: bm25.collection.clone(),
                    path: bm25.path.clone(),
                    title: bm25.title.clone(),
                    best_chunk_doc_id,
                });
            }
            let meta = sem_metadata.get(&doc_num_id)?;
            let did =
                crate::DocumentId::new(&meta.collection, &meta.relative_path);
            Some(FinalResult {
                rank: 0,
                score,
                doc_id: short_doc_id(doc_num_id, &did.full_hex()),
                doc_num_id,
                collection: meta.collection.clone(),
                path: meta.relative_path.clone(),
                title: String::new(),
                best_chunk_doc_id,
            })
        })
        .collect();

    let limit = if args.all { results.len() } else { args.count };
    results.truncate(limit);

    for (i, r) in results.iter_mut().enumerate() {
        r.rank = i + 1;
    }

    // Titles for semantic-only entries (BM25 entries already have them).
    if results.iter().any(|r| r.title.is_empty()) {
        populate_titles(&mut results, config_db);
    }

    Ok(results)
}

fn run_bm25_leg(
    search_index: &SearchIndex,
    query: &str,
    collection: Option<&str>,
    no_fuzzy: bool,
    limit: usize,
) -> Result<Vec<SearchResult>> {
    if no_fuzzy {
        if let Some(collection) = collection {
            search_index.search_in_collection(query, collection, limit)
        } else {
            search_index.search(query, limit)
        }
    } else {
        search_index.search_fuzzy(query, collection, limit)
    }
}

fn run_semantic_leg(
    config_db: &ConfigDb,
    data_dir: &DataDir,
    model: &mut ModelManager,
    query: &str,
    collection: Option<&str>,
    limit: usize,
) -> Result<(HashMap<u64, DocumentMetadata>, Vec<RankedDocument>)> {
    // Require a prebuilt PLAID index. The caller surfaces the error as
    // an actionable "run `docbert sync`" message.
    let plaid_index = plaid::for_search(data_dir)?;

    let query_embedding = model.encode_query(query)?;

    // Oversample PLAID so a collection filter + chunk-family collapse
    // don't starve the fused result set of candidates.
    let oversample = limit.saturating_mul(8).max(limit).max(64);
    let raw_results = plaid_index.search(&query_embedding, oversample)?;

    let (metadata, mut ranked) = collapse_chunks_to_documents(
        config_db,
        collection,
        &raw_results,
        limit,
    )?;
    rank_semantic(&mut ranked);
    ranked.truncate(limit);

    Ok((metadata, ranked))
}

/// Owners can share a chunk. Keep their order independent of the
/// hash table iteration order, including at the RRF and display limits.
fn rank_semantic(ranked: &mut [RankedDocument]) {
    ranked.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.doc_num_id.cmp(&b.doc_num_id))
    });
}

/// Expand descending PLAID hits into unique documents. Each document's
/// first occurrence wins, including the first chunk of a tied pair.
/// Once enough eligible owners have been found, only other chunks tied
/// at the cutoff can change the prefix under `rank_semantic`.
fn collapse_chunks_to_documents(
    config_db: &ConfigDb,
    collection: Option<&str>,
    raw_results: &[plaid::PlaidResult],
    limit: usize,
) -> Result<(HashMap<u64, DocumentMetadata>, Vec<RankedDocument>)> {
    debug_assert!(raw_results.is_sorted_by(|a, b| a.score >= b.score));
    let snapshot = config_db.search_metadata()?;
    let capacity = limit.min(raw_results.len());
    let mut visited = HashSet::with_capacity(capacity);
    let mut metadata = HashMap::with_capacity(capacity);
    let mut ranked: Vec<RankedDocument> = Vec::with_capacity(capacity);
    for result in raw_results {
        if ranked.len() >= limit
            && ranked.last().is_none_or(|last| result.score < last.score)
        {
            break;
        }
        for owner in snapshot.owners(result.doc_id)? {
            if !visited.insert(owner) {
                continue;
            }
            // A stale owner or a different collection cannot fill a slot.
            let Some(meta) = snapshot.document(owner)? else {
                continue;
            };
            if collection.is_some_and(|c| c != meta.collection) {
                continue;
            }
            metadata.insert(owner, meta);
            ranked.push(RankedDocument {
                doc_num_id: owner,
                score: result.score,
                best_chunk_doc_id: Some(result.doc_id),
            });
        }
    }
    Ok((metadata, ranked))
}

/// Fuse any number of ranked document-id lists using Reciprocal Rank Fusion.
///
/// For each list, the document at position `i` (0-indexed) contributes
/// `1 / (k + (i + 1))` to its fused score. Documents absent from a list
/// receive no contribution from it. The returned list is sorted by fused
/// score, highest first.
///
/// # Examples
///
/// ```
/// use docbert_core::search::{rrf_fuse, RRF_K};
///
/// let bm25 = [20u64, 10, 30];
/// let semantic = [20u64, 40];
/// let fused = rrf_fuse(&[&bm25, &semantic], RRF_K);
/// // 20 is rank 1 in both lists, so it tops the fused list.
/// assert_eq!(fused[0].0, 20);
/// ```
pub fn rrf_fuse(lists: &[&[u64]], k: usize) -> Vec<(u64, f32)> {
    let mut scores: HashMap<u64, f32> = HashMap::new();
    for list in lists {
        for (i, doc_id) in list.iter().enumerate() {
            let rank = (i + 1) as f32;
            let k = k as f32;
            *scores.entry(*doc_id).or_insert(0.0) += 1.0 / (k + rank);
        }
    }
    let mut fused: Vec<(u64, f32)> = scores.into_iter().collect();
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    fused
}

fn semantic_final_results_from_ranked(
    metadata: &HashMap<u64, DocumentMetadata>,
    ranked: Vec<RankedDocument>,
    min_score: f32,
    count: usize,
    all: bool,
) -> Vec<FinalResult> {
    let mut results: Vec<FinalResult> = ranked
        .into_iter()
        .filter(|ranked| ranked.score >= min_score)
        .filter_map(
            |RankedDocument {
                 doc_num_id,
                 score,
                 best_chunk_doc_id,
             }| {
                let meta = metadata.get(&doc_num_id)?;
                let did = crate::DocumentId::new(
                    &meta.collection,
                    &meta.relative_path,
                );
                Some(FinalResult {
                    rank: 0,
                    score,
                    doc_id: short_doc_id(doc_num_id, &did.full_hex()),
                    doc_num_id,
                    collection: meta.collection.clone(),
                    path: meta.relative_path.clone(),
                    title: String::new(),
                    best_chunk_doc_id,
                })
            },
        )
        .collect();

    let limit = if all { results.len() } else { count };
    results.truncate(limit);

    for (i, result) in results.iter_mut().enumerate() {
        result.rank = i + 1;
    }

    results
}

/// Run semantic-only search across all indexed documents.
///
/// Unlike [`run`], this skips BM25 entirely and returns
/// results purely from the PLAID index. If the index has not been built
/// yet, the call fails with [`crate::error::Error::PlaidIndexMissing`]; the caller
/// should surface this as a clear "run `docbert sync`" message.
///
/// The ColBERT model is loaded on first use.
pub fn semantic(
    args: &SemanticSearchParams,
    config_db: &ConfigDb,
    data_dir: &DataDir,
    model: &mut ModelManager,
) -> Result<Vec<FinalResult>> {
    let plaid_index = plaid::for_search(data_dir)?;

    let query_embedding = model.encode_query(&args.query)?;

    let oversample = args.count.saturating_mul(8).max(args.count).max(64);
    let raw_results = plaid_index.search(&query_embedding, oversample)?;

    let (metadata, mut ranked) = collapse_chunks_to_documents(
        config_db,
        args.collection.as_deref(),
        &raw_results,
        if args.all { usize::MAX } else { args.count },
    )?;
    rank_semantic(&mut ranked);

    let mut results = semantic_final_results_from_ranked(
        &metadata,
        ranked,
        args.min_score,
        args.count,
        args.all,
    );

    populate_titles(&mut results, config_db);

    Ok(results)
}

pub fn by_mode(
    mode: SearchMode,
    request: &SearchQuery,
    search_index: &SearchIndex,
    config_db: &ConfigDb,
    data_dir: &DataDir,
    model: &mut ModelManager,
) -> Result<Vec<FinalResult>> {
    match mode {
        SearchMode::Semantic => semantic(
            &SemanticSearchParams {
                query: request.query.clone(),
                collection: request.collection.clone(),
                count: request.count,
                min_score: request.min_score,
                all: false,
            },
            config_db,
            data_dir,
            model,
        ),
        SearchMode::Hybrid => run(
            &SearchParams {
                query: request.query.clone(),
                count: request.count,
                collection: request.collection.clone(),
                min_score: request.min_score,
                bm25_only: false,
                no_fuzzy: false,
                all: false,
            },
            search_index,
            config_db,
            data_dir,
            model,
        ),
        SearchMode::Bm25 => run(
            &SearchParams {
                query: request.query.clone(),
                count: request.count,
                collection: request.collection.clone(),
                min_score: request.min_score,
                bm25_only: true,
                no_fuzzy: false,
                all: false,
            },
            search_index,
            config_db,
            data_dir,
            model,
        ),
    }
}

/// Look up a document by its short ID, such as `"a1b2c3"` or `"#a1b2c3"`.
///
/// This walks the known metadata and matches on the short ID or a containing
/// display form. On success it returns `(collection, relative_path)`.
///
/// # Examples
///
/// ```
/// # let tmp = tempfile::tempdir().unwrap();
/// use docbert_core::{ConfigDb, DocumentId};
/// use docbert_core::incremental::DocumentMetadata;
/// use docbert_core::search::resolve_by_doc_id;
///
/// let db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();
/// let id = DocumentId::new("notes", "hello.md");
/// let meta = DocumentMetadata {
///     collection: "notes".to_string(),
///     relative_path: "hello.md".to_string(),
///     mtime: 1000,
/// };
/// db.set_document_metadata_typed(id.numeric, &meta).unwrap();
///
/// let (coll, path) = resolve_by_doc_id(&db, &id.short).unwrap();
/// assert_eq!(coll, "notes");
/// assert_eq!(path, "hello.md");
/// ```
pub fn resolve_by_doc_id(
    config_db: &ConfigDb,
    short_id: &str,
) -> Option<(String, String)> {
    config_db
        .find_document_by_short_id(strip_document_ref_prefix(short_id))
        .ok()
        .flatten()
        .map(|(_doc_id, meta)| (meta.collection, meta.relative_path))
}

/// Look up a document by its relative path across all collections.
///
/// Returns `(collection, relative_path)` or `None` when nothing matches.
///
/// # Examples
///
/// ```
/// # let tmp = tempfile::tempdir().unwrap();
/// use docbert_core::{ConfigDb, DocumentId};
/// use docbert_core::incremental::DocumentMetadata;
/// use docbert_core::search::resolve_by_path;
///
/// let db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();
/// let id = DocumentId::new("notes", "hello.md");
/// let meta = DocumentMetadata {
///     collection: "notes".to_string(),
///     relative_path: "hello.md".to_string(),
///     mtime: 1000,
/// };
/// db.set_document_metadata_typed(id.numeric, &meta).unwrap();
///
/// let (coll, path) = resolve_by_path(&db, "hello.md").unwrap();
/// assert_eq!(coll, "notes");
/// assert!(resolve_by_path(&db, "nonexistent.md").is_none());
/// ```
pub fn resolve_by_path(
    config_db: &ConfigDb,
    path: &str,
) -> Option<(String, String)> {
    config_db
        .find_document_by_path(path)
        .ok()
        .flatten()
        .map(|(_doc_id, meta)| (meta.collection, meta.relative_path))
}

/// Resolve a user-supplied document reference.
///
/// Supports `#short_id`, `collection:path`, and bare relative paths.
pub fn resolve_reference(
    config_db: &ConfigDb,
    reference: &str,
) -> Option<(String, String)> {
    if reference.starts_with('#') {
        return resolve_by_doc_id(config_db, reference);
    }

    if let Some((collection, path)) = reference.split_once(':') {
        // Validate the path component to reject traversal attacks
        if let Ok(sanitized) = crate::path_safety::sanitize_relative_path(path)
        {
            return Some((
                collection.to_string(),
                sanitized.to_string_lossy().to_string(),
            ));
        }
        return None;
    }

    if reference.len() == 6
        && reference.chars().all(|ch| ch.is_ascii_hexdigit())
        && let Some(resolved) = resolve_by_doc_id(config_db, reference)
    {
        return Some(resolved);
    }

    resolve_by_path(config_db, reference)
}

fn bm25_to_final(results: &[SearchResult]) -> Vec<FinalResult> {
    results
        .iter()
        .enumerate()
        .map(|(i, r)| FinalResult {
            rank: i + 1,
            score: r.score,
            doc_id: short_doc_id(r.doc_num_id, &r.doc_id),
            doc_num_id: r.doc_num_id,
            collection: r.collection.clone(),
            path: r.path.clone(),
            title: r.title.clone(),
            // BM25 indexes whole documents — there is no per-chunk
            // score to point at, so leave the chunk offset hint empty.
            best_chunk_doc_id: None,
        })
        .collect()
}

/// Turn a numeric document ID into the short display form, like `"#a1b2c3"`.
///
/// This rebuilds the blake3 hash from the stored numeric ID, then takes
/// the first 6 hex chars. For display only — never use this as a Tantivy
/// key. Use `DocumentId::full_hex()` for storage operations.
///
/// # Examples
///
/// ```
/// use docbert_core::search::short_doc_id;
/// use docbert_core::DocumentId;
///
/// let did = DocumentId::new("notes", "hello.md");
/// let display = short_doc_id(did.numeric, &did.full_hex());
/// assert!(display.starts_with('#'));
/// assert_eq!(display.len(), 7);
/// ```
pub fn short_doc_id(numeric: u64, full_hex: &str) -> String {
    let _ = numeric; // numeric kept in signature for context; the hex carries the data
    if full_hex.len() >= 6 {
        format_document_ref(&full_hex[..6])
    } else {
        format_document_ref(full_hex)
    }
}

/// Fill in titles for results that didn't pick one up from the BM25
/// leg (i.e. semantic-only hits). BM25 entries already carry the
/// stored Tantivy `title` — overwriting them with a content-derived
/// fallback would replace, e.g., `demo::greet` with the file stem
/// `lib`. Skipping non-empty titles keeps the BM25 spelling intact
/// and only synthesises titles where there's nothing to lose.
fn populate_titles(results: &mut [FinalResult], config_db: &ConfigDb) {
    let mut collection_paths: std::collections::HashMap<
        String,
        Option<String>,
    > = std::collections::HashMap::new();

    for r in results {
        if !r.title.is_empty() {
            continue;
        }
        let fallback = ingestion::extract_title("", Path::new(&r.path));
        let collection_path = collection_paths
            .entry(r.collection.clone())
            .or_insert_with(|| {
                config_db.get_collection(&r.collection).ok().flatten()
            });
        let Some(collection_path) = collection_path.as_ref() else {
            r.title = fallback;
            continue;
        };
        if collection_path.is_empty() {
            r.title = fallback;
            continue;
        }

        let relative = Path::new(&r.path);
        let full_path = Path::new(collection_path).join(relative);
        let content =
            crate::preparation::load_preview_content(relative, &full_path)
                .unwrap_or_default();
        let title = if content.is_empty() {
            fallback
        } else {
            ingestion::extract_title(&content, relative)
        };
        r.title = title;
    }
}

/// Replace fixed-length short doc IDs in results with disambiguated ones.
///
/// The default `short_doc_id` always returns a 6-hex prefix, which can collide
/// on larger corpora. This function extends each result's `doc_id` to the
/// shortest unique prefix using the same algorithm as
/// [`ConfigDb::disambiguated_short_id`].
pub fn disambiguate_doc_ids(results: &mut [FinalResult], config_db: &ConfigDb) {
    for r in results {
        let did = crate::DocumentId::new(&r.collection, &r.path);
        if let Ok(disambiguated) = config_db.disambiguated_short_id(&did) {
            r.doc_id = disambiguated;
        }
    }
}

/// Print results in the default terminal format.
///
/// Each result is shown as `rank. [score] collection:path #doc_id`, with the
/// title on the next line when one is available. A total count is printed last.
pub fn format_human(results: &[FinalResult]) {
    if results.is_empty() {
        println!("No results found.");
        return;
    }

    for r in results {
        println!(
            "{:>3}. [{:.3}] {}:{} {}",
            r.rank, r.score, r.collection, r.path, r.doc_id
        );
        if !r.title.is_empty() {
            println!("     {}", r.title);
        }
    }
    println!("\n{} result(s)", results.len());
}

fn search_result_json_string(result: &FinalResult) -> String {
    format!(
        "{{\"rank\":{},\"score\":{:.6},\"doc_id\":{},\"collection\":{},\"path\":{},\"title\":{}}}",
        result.rank,
        result.score,
        json_escape(&result.doc_id),
        json_escape(&result.collection),
        json_escape(&result.path),
        json_escape(&result.title),
    )
}

fn format_json_string(results: &[FinalResult], query: &str) -> String {
    let mut output = format!(
        "{{\"query\":{},\"result_count\":{},\"results\":[",
        json_escape(query),
        results.len()
    );

    for (i, result) in results.iter().enumerate() {
        if i > 0 {
            output.push(',');
        }
        output.push_str(&search_result_json_string(result));
    }

    output.push_str("]}");
    output
}

/// Print results as JSON.
///
/// The output object contains `query`, `result_count`, and a `results` array
/// with `rank`, `score`, `doc_id`, `collection`, `path`, and `title`.
pub fn format_json(results: &[FinalResult], query: &str) {
    println!("{}", format_json_string(results, query));
}

/// Print matching files as absolute paths, one per line.
///
/// Relative paths are resolved against each collection root, which makes the
/// output easy to pipe into other tools.
pub fn format_files(
    results: &[FinalResult],
    config_db: &crate::config_db::ConfigDb,
) {
    let mut collection_paths: std::collections::HashMap<
        String,
        Option<String>,
    > = std::collections::HashMap::new();

    for r in results {
        let collection_path = collection_paths
            .entry(r.collection.clone())
            .or_insert_with(|| {
                config_db.get_collection(&r.collection).ok().flatten()
            });

        if let Some(collection_path) = collection_path {
            let full_path =
                std::path::Path::new(&collection_path).join(&r.path);
            println!("{}", full_path.display());
        }
    }
}

/// Escape a string as a JSON string literal, including the surrounding quotes.
///
/// # Examples
///
/// ```
/// use docbert_core::search::json_escape;
///
/// assert_eq!(json_escape("hello"), "\"hello\"");
/// assert_eq!(json_escape("line\nnewline"), "\"line\\nnewline\"");
/// assert_eq!(json_escape("tab\there"), "\"tab\\there\"");
/// assert_eq!(json_escape(r#"say "hi""#), r#""say \"hi\"""#);
/// ```
pub fn json_escape(s: &str) -> String {
    let mut result = String::with_capacity(s.len() + 2);
    result.push('"');
    for c in s.chars() {
        match c {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            c if c < '\x20' => {
                result.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => result.push(c),
        }
    }
    result.push('"');
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        EmbeddingDb,
        Error,
        config_db::ConfigDb,
        doc_id::DocumentId,
        incremental::DocumentMetadata,
    };

    #[test]
    fn overlapping_retrieval_keeps_semantic_work_on_the_caller() {
        let caller = std::thread::current().id();
        for overlap in [false, true] {
            let (lexical, semantic) = retrieve_both(
                overlap,
                || Ok(std::thread::current().id()),
                || Ok(std::thread::current().id()),
            )
            .unwrap();
            assert_eq!(semantic, caller);
            assert_eq!(lexical != caller, overlap);
        }
    }

    #[test]
    fn retrieval_preserves_error_priority_and_cold_short_circuit() {
        for overlap in [false, true] {
            let mut ran = false;
            let err = retrieve_both::<(), ()>(
                overlap,
                || Err(Error::Config("lexical".into())),
                || {
                    ran = true;
                    Err(Error::PlaidIndexMissing)
                },
            )
            .unwrap_err();
            assert!(
                matches!(err, Error::Config(reason) if reason == "lexical")
            );
            assert_eq!(ran, overlap);
            assert!(matches!(
                retrieve_both::<(), ()>(
                    overlap,
                    || Ok(()),
                    || Err(Error::PlaidIndexMissing)
                ),
                Err(Error::PlaidIndexMissing)
            ));
        }
    }

    fn make_semantic_args(query: &str) -> SemanticSearchParams {
        SemanticSearchParams {
            query: query.to_string(),
            collection: None,
            count: 10,
            all: false,
            min_score: 0.0,
        }
    }

    fn make_search_args(query: &str) -> SearchParams {
        SearchParams {
            query: query.to_string(),
            count: 10,
            collection: None,
            all: false,
            min_score: 0.0,
            bm25_only: true,
            no_fuzzy: false,
        }
    }

    #[test]
    fn resolve_helpers_work_with_typed_document_metadata() {
        let tmp = tempfile::tempdir().unwrap();
        let db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();
        let id = DocumentId::new("notes", "hello.md");
        let meta = DocumentMetadata {
            collection: "notes".to_string(),
            relative_path: "hello.md".to_string(),
            mtime: 1000,
        };

        db.set_document_metadata_typed(id.numeric, &meta).unwrap();

        assert_eq!(
            resolve_by_doc_id(&db, &id.short),
            Some(("notes".to_string(), "hello.md".to_string()))
        );
        assert_eq!(
            resolve_by_path(&db, "hello.md"),
            Some(("notes".to_string(), "hello.md".to_string()))
        );
    }

    #[test]
    fn tied_chunk_owners_have_the_same_rank_in_every_input_order() {
        let mut hits = [9, 4, 7, 3].map(|doc_num_id| RankedDocument {
            doc_num_id,
            best_chunk_doc_id: Some(42),
            score: if doc_num_id == 7 { 2. } else { 1. },
        });
        for i in 1..4 {
            hits.rotate_left(i);
            rank_semantic(&mut hits);
            assert_eq!(hits.each_ref().map(|h| h.doc_num_id), [7, 3, 4, 9]);
        }
    }

    #[test]
    fn limited_owners_match_a_full_scan_across_ties_and_filters() {
        use crate::config_db::DocChunkEntry;
        let tmp = tempfile::tempdir().unwrap();
        let db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();
        let mut documents = Vec::new();
        for id in 1..=41 {
            let meta = DocumentMetadata {
                collection: if id % 3 == 0 { "a" } else { "b" }.into(),
                relative_path: format!("{id}.md"),
                mtime: 1,
            };
            // Both shared and repeated chunks, plus stale owners.
            let chunks = [id % 11, (id * 7) % 31, id + 15, id % 11];
            db.set_doc_chunks(
                id,
                &chunks.map(|chunk_doc_id| DocChunkEntry {
                    chunk_doc_id,
                    start_byte: 0,
                    byte_len: 1,
                }),
            )
            .unwrap();
            if id % 5 != 1 {
                db.set_document_metadata_typed(id, &meta).unwrap();
                documents.push((id, meta, chunks));
            }
        }
        for run in 0..7 {
            let mut raw = (0..67)
                .map(|doc_id| plaid::PlaidResult {
                    doc_id,
                    score: ((doc_id * 47 + run * 71) % 11) as f32 - 7.,
                })
                .collect::<Vec<_>>();
            raw.sort_by(|a, b| b.score.total_cmp(&a.score));
            for filter in [None, Some("a"), Some("b"), Some("absent")] {
                // Independent document-first reference over every chunk.
                let mut reference = Vec::new();
                for (id, meta, chunks) in &documents {
                    if filter.is_some_and(|c| c != meta.collection) {
                        continue;
                    }
                    let best = raw
                        .iter()
                        .find(|hit| chunks.contains(&hit.doc_id))
                        .unwrap();
                    reference.push(RankedDocument {
                        doc_num_id: *id,
                        score: best.score,
                        best_chunk_doc_id: Some(best.doc_id),
                    });
                }
                reference.sort_by(|a, b| {
                    b.score
                        .total_cmp(&a.score)
                        .then(a.doc_num_id.cmp(&b.doc_num_id))
                });
                for limit in [0, 1, 2, 4, 7, 12, 32, usize::MAX] {
                    let (metadata, mut ranked) =
                        collapse_chunks_to_documents(&db, filter, &raw, limit)
                            .unwrap();
                    rank_semantic(&mut ranked);
                    ranked.truncate(limit);
                    assert_eq!(ranked, reference[..limit.min(reference.len())]);
                    for hit in &ranked {
                        assert_eq!(
                            metadata[&hit.doc_num_id].relative_path,
                            format!("{}.md", hit.doc_num_id)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn collapse_point_reads_metadata_filters_collection_and_stale_owners() {
        use crate::config_db::DocChunkEntry;

        let tmp = tempfile::tempdir().unwrap();
        let db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();

        let chunk = |chunk_doc_id: u64| DocChunkEntry {
            chunk_doc_id,
            start_byte: 0,
            byte_len: 10,
        };
        let meta = |collection: &str, path: &str| DocumentMetadata {
            collection: collection.to_string(),
            relative_path: path.to_string(),
            mtime: 1,
        };

        // Docs 1 ("notes") and 2 ("papers") share chunk 100; doc 1
        // also owns chunk 101; doc 3 owns chunk 200 but has no
        // metadata (stale index entry).
        db.set_document_metadata_typed(1, &meta("notes", "a.md"))
            .unwrap();
        db.set_document_metadata_typed(2, &meta("papers", "b.md"))
            .unwrap();
        db.set_doc_chunks(1, &[chunk(100), chunk(101)]).unwrap();
        db.set_doc_chunks(2, &[chunk(100)]).unwrap();
        db.set_doc_chunks(3, &[chunk(200)]).unwrap();

        let raw = vec![
            plaid::PlaidResult {
                doc_id: 200,
                score: 9.0,
            },
            plaid::PlaidResult {
                doc_id: 101,
                score: 7.0,
            },
            plaid::PlaidResult {
                doc_id: 100,
                score: 5.0,
            },
        ];

        // Unfiltered: stale doc 3 is dropped, docs 1 and 2 survive,
        // and doc 1's best chunk is the higher-scoring 101.
        let (metadata, ranked) =
            collapse_chunks_to_documents(&db, None, &raw, 10).unwrap();
        assert_eq!(
            metadata
                .keys()
                .copied()
                .collect::<std::collections::BTreeSet<_>>(),
            [1u64, 2].into_iter().collect()
        );
        let by_doc: HashMap<u64, &RankedDocument> =
            ranked.iter().map(|r| (r.doc_num_id, r)).collect();
        assert_eq!(by_doc.len(), 2);
        assert_eq!(by_doc[&1].score, 7.0);
        assert_eq!(by_doc[&1].best_chunk_doc_id, Some(101));
        assert_eq!(by_doc[&2].score, 5.0);
        assert_eq!(by_doc[&2].best_chunk_doc_id, Some(100));

        // Collection filter: only the "notes" doc survives, and the
        // enrichment map shrinks with it.
        let (metadata, ranked) =
            collapse_chunks_to_documents(&db, Some("notes"), &raw, 10).unwrap();
        assert_eq!(metadata.keys().copied().collect::<Vec<_>>(), vec![1]);
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].doc_num_id, 1);
    }

    #[test]
    fn semantic_final_results_from_ranked_drops_rows_without_base_document_metadata()
     {
        let base_doc_id = DocumentId::new("notes", "hello.md").numeric;
        let unrelated_doc_id = DocumentId::new("notes", "other.md").numeric;
        let mut metadata = HashMap::new();
        metadata.insert(
            base_doc_id,
            DocumentMetadata {
                collection: "notes".to_string(),
                relative_path: "hello.md".to_string(),
                mtime: 1,
            },
        );

        let results = semantic_final_results_from_ranked(
            &metadata,
            vec![RankedDocument {
                doc_num_id: unrelated_doc_id,
                score: 0.9,
                best_chunk_doc_id: None,
            }],
            0.0,
            10,
            false,
        );

        assert!(results.is_empty());
    }

    #[test]
    fn semantic_final_results_from_ranked_attaches_base_document_metadata() {
        let base_doc_id = DocumentId::new("notes", "hello.md").numeric;
        let mut metadata = HashMap::new();
        metadata.insert(
            base_doc_id,
            DocumentMetadata {
                collection: "notes".to_string(),
                relative_path: "nested/hello.md".to_string(),
                mtime: 1,
            },
        );

        let results = semantic_final_results_from_ranked(
            &metadata,
            vec![RankedDocument {
                doc_num_id: base_doc_id,
                score: 0.8,
                best_chunk_doc_id: None,
            }],
            0.0,
            10,
            false,
        );

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].collection, "notes");
        assert_eq!(results[0].path, "nested/hello.md");
        assert_eq!(results[0].title, "");
    }

    #[test]
    fn semantic_final_results_from_ranked_applies_min_score_and_count() {
        let first_doc_id = DocumentId::new("notes", "a.md").numeric;
        let second_doc_id = DocumentId::new("notes", "b.md").numeric;
        let third_doc_id = DocumentId::new("notes", "c.md").numeric;
        let metadata = HashMap::from([
            (
                first_doc_id,
                DocumentMetadata {
                    collection: "notes".to_string(),
                    relative_path: "a.md".to_string(),
                    mtime: 1,
                },
            ),
            (
                second_doc_id,
                DocumentMetadata {
                    collection: "notes".to_string(),
                    relative_path: "b.md".to_string(),
                    mtime: 1,
                },
            ),
            (
                third_doc_id,
                DocumentMetadata {
                    collection: "notes".to_string(),
                    relative_path: "c.md".to_string(),
                    mtime: 1,
                },
            ),
        ]);

        let results = semantic_final_results_from_ranked(
            &metadata,
            vec![
                RankedDocument {
                    doc_num_id: first_doc_id,
                    score: 0.9,
                    best_chunk_doc_id: None,
                },
                RankedDocument {
                    doc_num_id: second_doc_id,
                    score: 0.7,
                    best_chunk_doc_id: None,
                },
                RankedDocument {
                    doc_num_id: third_doc_id,
                    score: 0.4,
                    best_chunk_doc_id: None,
                },
            ],
            0.5,
            1,
            false,
        );

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].doc_num_id, first_doc_id);
        assert_eq!(results[0].rank, 1);
        assert_eq!(results[0].score, 0.9);
    }

    /// Set up a search index with sample documents and commit them.
    fn setup_index_with_docs()
    -> (SearchIndex, DataDir, ConfigDb, tempfile::TempDir) {
        let tmp = tempfile::tempdir().unwrap();
        let idx = SearchIndex::open_in_ram().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let config_db = ConfigDb::open(&data_dir.config_db()).unwrap();

        let mut writer = idx.writer(15_000_000).unwrap();

        let docs = vec![
            (
                "notes",
                "rust-guide.md",
                "The Rust Programming Language",
                "Rust is a systems programming language focused on safety, \
                 concurrency, and performance. It achieves memory safety \
                 without garbage collection.",
            ),
            (
                "notes",
                "python-intro.md",
                "Introduction to Python",
                "Python is a high-level interpreted programming language \
                 known for its readability and simplicity. It supports \
                 multiple programming paradigms.",
            ),
            (
                "docs",
                "cooking-pasta.md",
                "How to Cook Pasta",
                "Boil water in a large pot. Add salt. Cook the pasta \
                 according to package directions. Drain and serve with \
                 your favorite sauce.",
            ),
            (
                "docs",
                "gardening.md",
                "Gardening Tips",
                "Water your plants regularly. Ensure proper sunlight \
                 exposure. Use compost for healthy soil. Prune dead \
                 leaves periodically.",
            ),
            (
                "notes",
                "machine-learning.md",
                "Machine Learning Basics",
                "Machine learning is a subset of artificial intelligence \
                 that enables systems to learn from data. Neural networks \
                 and deep learning are popular approaches.",
            ),
        ];

        for (collection, path, title, body) in &docs {
            let doc_id = DocumentId::new(collection, path);
            idx.add_document(
                &writer,
                &doc_id.full_hex(),
                doc_id.numeric,
                collection,
                path,
                title,
                body,
                1000,
            )
            .unwrap();
        }

        writer.commit().unwrap();
        (idx, data_dir, config_db, tmp)
    }

    #[test]
    fn bm25_only_returns_relevant_results() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let args = make_search_args("rust programming");

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(!results.is_empty(), "search should return results");
        // The Rust guide should be the top result
        assert_eq!(
            results[0].path, "rust-guide.md",
            "Rust guide should rank first for 'rust programming'"
        );
    }

    #[test]
    fn bm25_only_results_have_correct_ranks() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let args = make_search_args("programming");

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(results.len() >= 2, "should find multiple programming docs");
        for (i, r) in results.iter().enumerate() {
            assert_eq!(
                r.rank,
                i + 1,
                "ranks should be 1-indexed and sequential"
            );
        }
    }

    #[test]
    fn bm25_only_respects_count_limit() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let mut args = make_search_args("programming");
        args.count = 1;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert_eq!(results.len(), 1, "should respect count limit");
    }

    #[test]
    fn bm25_only_respects_min_score() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let mut args = make_search_args("programming");
        args.min_score = 999.0; // impossibly high threshold

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(
            results.is_empty(),
            "no results should pass a very high min_score"
        );
    }

    #[test]
    fn bm25_only_collection_filter() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let mut args = make_search_args("programming");
        args.collection = Some("notes".to_string());
        args.no_fuzzy = true;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(!results.is_empty());
        for r in &results {
            assert_eq!(
                r.collection, "notes",
                "all results should be from the 'notes' collection"
            );
        }
    }

    #[test]
    fn bm25_only_no_results_for_unrelated_query() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let args = make_search_args("xyzzy_nonexistent_term_12345");

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(results.is_empty(), "should return no results for gibberish");
    }

    #[test]
    fn bm25_only_all_flag_returns_everything() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let mut args = make_search_args("programming");
        args.all = true;
        args.count = 1; // should be ignored when all=true

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(
            results.len() > 1,
            "all=true should return more than count=1"
        );
    }

    #[test]
    fn bm25_only_scores_are_descending() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let args = make_search_args("programming language");

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        for window in results.windows(2) {
            assert!(
                window[0].score >= window[1].score,
                "scores should be in descending order"
            );
        }
    }

    #[test]
    fn bm25_only_fuzzy_matching_finds_typos() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        // "programing" (one 'm') should fuzzy-match "programming"
        let args = make_search_args("programing");

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(
            !results.is_empty(),
            "fuzzy search should find results despite typo"
        );
    }

    #[test]
    fn bm25_only_no_fuzzy_flag() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let mut args = make_search_args("rust");
        args.no_fuzzy = true;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(!results.is_empty(), "exact search should find 'rust'");
        assert_eq!(results[0].path, "rust-guide.md");
    }

    #[test]
    fn bm25_only_result_fields_populated() {
        let (idx, data_dir, config_db, _tmp) = setup_index_with_docs();
        let mut model = ModelManager::new();
        let mut args = make_search_args("pasta");
        args.no_fuzzy = true;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert_eq!(results.len(), 1);
        let r = &results[0];
        assert_eq!(r.collection, "docs");
        assert_eq!(r.path, "cooking-pasta.md");
        assert_eq!(r.title, "How to Cook Pasta");
        assert!(r.score > 0.0);
        assert!(!r.doc_id.is_empty());
        assert!(r.doc_num_id > 0);
    }

    type E2eFixture = (
        SearchIndex,
        DataDir,
        ConfigDb,
        ModelManager,
        tempfile::TempDir,
    );

    fn setup_e2e() -> E2eFixture {
        setup_search_fixture(5, 4)
    }

    fn setup_search_fixture(count: usize, k_centroids: usize) -> E2eFixture {
        use crate::embedding::embed_and_store;

        let tmp = tempfile::tempdir().unwrap();
        let idx = SearchIndex::open_in_ram().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let embedding_db =
            EmbeddingDb::open(&data_dir.embeddings_db()).unwrap();
        let config_db = ConfigDb::open(&data_dir.config_db()).unwrap();
        let mut model = ModelManager::new();

        let mut writer = idx.writer(15_000_000).unwrap();

        let docs = [
            (
                "notes",
                "rust-guide.md",
                "The Rust Programming Language",
                "Rust is a systems programming language focused on safety, \
                 concurrency, and performance. It achieves memory safety \
                 without garbage collection through its ownership system \
                 and borrow checker.",
            ),
            (
                "notes",
                "python-intro.md",
                "Introduction to Python",
                "Python is a high-level interpreted programming language \
                 known for its readability and simplicity. It supports \
                 multiple programming paradigms including object-oriented \
                 and functional programming.",
            ),
            (
                "docs",
                "cooking-pasta.md",
                "How to Cook Pasta",
                "Boil water in a large pot. Add salt generously. Cook the \
                 pasta according to package directions until al dente. \
                 Drain and serve with your favorite sauce.",
            ),
            (
                "docs",
                "gardening.md",
                "Gardening Tips for Beginners",
                "Water your plants regularly in the morning. Ensure proper \
                 sunlight exposure. Use compost for healthy soil. Prune \
                 dead leaves periodically to promote growth.",
            ),
            (
                "notes",
                "machine-learning.md",
                "Machine Learning Basics",
                "Machine learning is a subset of artificial intelligence \
                 that enables systems to learn from data. Neural networks \
                 and deep learning are popular approaches for tasks like \
                 image recognition and natural language processing.",
            ),
        ];

        let mut embed_docs: Vec<(u64, String)> = Vec::new();
        let mut registered_collections: std::collections::HashSet<&str> =
            std::collections::HashSet::new();

        let chunks = crate::chunking::resolve_config(model.model_id());
        let docs = &docs[..count];
        for (collection, path, title, body) in docs {
            let collection_dir = tmp.path().join(collection);
            if registered_collections.insert(collection) {
                std::fs::create_dir_all(&collection_dir).unwrap();
                config_db
                    .set_collection(
                        collection,
                        collection_dir.to_str().unwrap(),
                    )
                    .unwrap();
            }
            let source = format!("# {title}\n\n{body}");
            std::fs::write(collection_dir.join(path), &source).unwrap();
            let doc = crate::preparation::filesystem(
                collection,
                std::path::Path::new(path),
                &source,
                1000,
            );
            let doc_id = &doc.did;
            idx.add_document(
                &writer,
                &doc_id.full_hex(),
                doc_id.numeric,
                collection,
                path,
                title,
                body,
                1000,
            )
            .unwrap();
            config_db
                .set_document_metadata_typed(
                    doc_id.numeric,
                    &DocumentMetadata {
                        collection: (*collection).to_string(),
                        relative_path: (*path).to_string(),
                        mtime: 1000,
                    },
                )
                .unwrap();
            // PLAID returns content-derived chunk IDs. A document ID
            // here would be silently discarded during owner lookup.
            let plans = crate::preparation::chunk_plan(&doc, &chunks);
            assert_eq!(plans.len(), 1, "expected one chunk per short document");
            config_db
                .set_doc_chunks(doc_id.numeric, &[plans[0].manifest_entry])
                .unwrap();
            embed_docs
                .extend(plans.into_iter().map(|p| (p.chunk_doc_id, p.text)));
        }

        writer.commit().unwrap();

        // Compute and store ColBERT embeddings
        let count =
            embed_and_store(&mut model, &embedding_db, embed_docs).unwrap();
        assert_eq!(count, docs.len(), "all docs should be embedded");

        // Build and persist a PLAID index so the search path can find it.
        let plaid_index = crate::plaid::build_index_from_embedding_db(
            &embedding_db,
            crate::plaid::PlaidBuildParams {
                k_centroids,
                nbits: 2,
                max_kmeans_iters: 20,
            },
        )
        .expect("failed to build PLAID index for e2e fixture");
        crate::plaid::save_index(&plaid_index, &data_dir).unwrap();

        (idx, data_dir, config_db, model, tmp)
    }

    #[test]
    fn semantic_search_without_plaid_index_errors_with_actionable_message() {
        // Before a PLAID index has been built (fresh data dir), any
        // semantic query must fail with PlaidIndexMissing so the caller
        // can prompt the user to run `docbert sync`.
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = DataDir::new(tmp.path());
        let config_db = ConfigDb::open(&data_dir.config_db()).unwrap();
        let mut model = ModelManager::new();
        let args = make_semantic_args("anything");

        let err =
            semantic(&args, &config_db, &data_dir, &mut model).unwrap_err();

        assert!(matches!(err, crate::error::Error::PlaidIndexMissing));
        assert!(err.to_string().contains("docbert sync"));
    }

    #[test]
    #[cfg(feature = "cuda")]
    #[ignore = "requires CUDA and the ColBERT checkpoint"]
    fn warm_hybrid_retrieval_matches_cold_serial_results() {
        let (idx, data_dir, config_db, _, _tmp) = setup_e2e();
        let mut model = ModelManager::new();
        let mut args = make_search_args("rust programming language");
        args.bm25_only = false;
        assert!(!model.loaded_on_cuda());
        assert!(!model.is_loaded());
        let serial =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();
        assert!(!serial.is_empty());
        assert!(model.loaded_on_cuda());
        for _ in 0..4 {
            let warm =
                run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();
            assert_eq!(warm, serial);
        }
    }

    #[test]
    #[ignore = "requires ColBERT model download"]
    fn e2e_search_with_reranking_returns_results() {
        let (idx, data_dir, config_db, mut model, _tmp) = setup_e2e();

        let mut args = make_search_args("rust programming language");
        args.bm25_only = false;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(!results.is_empty(), "reranked search should return results");
        // Rust guide should be the top result for "rust programming language"
        assert_eq!(
            results[0].path, "rust-guide.md",
            "Rust guide should rank first after ColBERT reranking"
        );
    }

    #[test]
    #[ignore = "requires ColBERT model download"]
    fn e2e_semantic_only_search_returns_results() {
        let (_idx, data_dir, config_db, mut model, _tmp) =
            setup_search_fixture(3, 2);
        let args = make_semantic_args("rust programming language");

        let results =
            semantic(&args, &config_db, &data_dir, &mut model).unwrap();

        assert!(!results.is_empty(), "semantic search should return results");
        assert_eq!(
            results[0].path, "rust-guide.md",
            "Rust guide should rank first for rust query"
        );
    }

    #[test]
    #[ignore = "requires ColBERT model download"]
    fn e2e_reranking_improves_relevance() {
        let (idx, data_dir, config_db, mut model, _tmp) = setup_e2e();

        // Query about cooking - should rank pasta doc highest
        let mut args = make_search_args("how to cook food");
        args.bm25_only = false;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(!results.is_empty());
        assert_eq!(
            results[0].path, "cooking-pasta.md",
            "cooking doc should rank first for cooking query after reranking"
        );
    }

    #[test]
    #[ignore = "requires ColBERT model download"]
    fn e2e_reranked_scores_are_descending() {
        let (idx, data_dir, config_db, mut model, _tmp) = setup_e2e();

        let mut args = make_search_args("programming");
        args.bm25_only = false;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(results.len() >= 2);
        for window in results.windows(2) {
            assert!(
                window[0].score >= window[1].score,
                "reranked scores should be in descending order: {} >= {}",
                window[0].score,
                window[1].score,
            );
        }
    }

    #[test]
    #[ignore = "requires ColBERT model download"]
    fn e2e_semantic_search_understands_meaning() {
        let (_idx, data_dir, config_db, mut model, _tmp) = setup_e2e();
        let args = make_semantic_args("memory management");
        let results =
            semantic(&args, &config_db, &data_dir, &mut model).unwrap();
        assert_eq!(
            results.first().map(|r| r.path.as_str()),
            Some("rust-guide.md"),
            "the semantic leg should rank Rust ownership first"
        );
    }

    #[test]
    #[ignore = "requires ColBERT model download"]
    fn e2e_all_result_fields_populated() {
        let (idx, data_dir, config_db, mut model, _tmp) = setup_e2e();

        let mut args = make_search_args("gardening plants");
        args.bm25_only = false;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(!results.is_empty());
        let r = &results[0];
        assert!(!r.doc_id.is_empty(), "doc_id should be populated");
        assert!(r.doc_num_id > 0, "doc_num_id should be non-zero");
        assert!(!r.collection.is_empty(), "collection should be populated");
        assert!(!r.path.is_empty(), "path should be populated");
        assert!(!r.title.is_empty(), "title should be populated");
        assert!(r.score > 0.0, "score should be positive");
        assert_eq!(r.rank, 1, "first result should have rank 1");
    }

    #[test]
    #[ignore = "requires ColBERT model download"]
    fn e2e_reranking_with_collection_filter() {
        let (idx, data_dir, config_db, mut model, _tmp) = setup_e2e();

        let mut args = make_search_args("programming");
        args.bm25_only = false;
        args.collection = Some("notes".to_string());
        args.no_fuzzy = true;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(!results.is_empty());
        for r in &results {
            assert_eq!(
                r.collection, "notes",
                "all reranked results should be from 'notes' collection"
            );
        }
        // "docs" collection results should be excluded
        assert!(
            results.iter().all(|r| r.collection == "notes"),
            "no results from other collections"
        );
    }

    #[test]
    #[ignore = "requires ColBERT model download"]
    fn e2e_reranking_count_and_score_combined() {
        let (idx, data_dir, config_db, mut model, _tmp) = setup_e2e();

        // First get all results
        let mut args = make_search_args("programming language");
        args.bm25_only = false;
        args.all = true;

        let all_results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();
        assert!(
            all_results.len() >= 2,
            "should have multiple results to test filtering"
        );

        // Apply count limit
        args.all = false;
        args.count = 1;
        let limited =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();
        assert_eq!(limited.len(), 1, "count=1 should limit to 1 result");
        assert_eq!(
            limited[0].path, all_results[0].path,
            "limited result should be the top-ranked one"
        );
    }

    #[test]
    #[ignore = "requires ColBERT model download"]
    fn e2e_reranking_ranks_are_sequential() {
        let (idx, data_dir, config_db, mut model, _tmp) = setup_e2e();

        let mut args = make_search_args("programming");
        args.bm25_only = false;

        let results =
            run(&args, &idx, &config_db, &data_dir, &mut model).unwrap();

        assert!(results.len() >= 2);
        for (i, r) in results.iter().enumerate() {
            assert_eq!(
                r.rank,
                i + 1,
                "reranked ranks should be 1-indexed and sequential"
            );
        }
    }

    // -- Unit tests for helper functions --

    #[test]
    fn search_mode_parse_roundtrips_semantic() {
        assert_eq!(SearchMode::parse("semantic"), Some(SearchMode::Semantic));
        assert_eq!(SearchMode::Semantic.as_str(), "semantic");
    }

    #[test]
    fn search_mode_parse_roundtrips_hybrid() {
        assert_eq!(SearchMode::parse("hybrid"), Some(SearchMode::Hybrid));
        assert_eq!(SearchMode::Hybrid.as_str(), "hybrid");
    }

    #[test]
    fn search_mode_parse_roundtrips_bm25() {
        assert_eq!(SearchMode::parse("bm25"), Some(SearchMode::Bm25));
        assert_eq!(SearchMode::Bm25.as_str(), "bm25");
    }

    #[test]
    fn search_mode_parse_rejects_unknown_value() {
        assert_eq!(SearchMode::parse("fuzzy"), None);
    }

    #[test]
    fn rrf_fuse_gives_doc_appearing_in_both_lists_highest_score() {
        // Doc 20 is rank 1 in both lists, so it earns 2/(k+1). Every other
        // doc appears in only one list and earns at most 1/(k+1).
        let a = [20u64, 10, 30];
        let b = [20u64, 40];
        let fused = rrf_fuse(&[&a, &b], RRF_K);

        assert_eq!(fused.first().map(|(id, _)| *id), Some(20));
        // Every doc across both lists appears exactly once in the output.
        let ids: std::collections::BTreeSet<u64> =
            fused.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids.len(), 4);
    }

    #[test]
    fn rrf_fuse_empty_lists_returns_empty() {
        let fused = rrf_fuse(&[&[], &[]], RRF_K);
        assert!(fused.is_empty());
    }

    #[test]
    fn rrf_fuse_single_list_ranks_by_position() {
        let list = [7u64, 3, 11];
        let fused = rrf_fuse(&[&list], RRF_K);

        assert_eq!(
            fused.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![7, 3, 11],
        );
    }

    #[test]
    fn rrf_fuse_scores_are_descending() {
        let a = [1u64, 2, 3, 4, 5];
        let b = [5u64, 4, 3, 2, 1];
        let fused = rrf_fuse(&[&a, &b], RRF_K);

        for window in fused.windows(2) {
            assert!(
                window[0].1 >= window[1].1,
                "fused scores should be descending"
            );
        }
    }

    #[test]
    fn rrf_fuse_tie_breaks_deterministically_by_doc_id() {
        // Doc 42 appears only in list a at rank 1; doc 7 appears only in
        // list b at rank 1. Both earn 1/(60+1) and therefore tie exactly.
        // For determinism the fused order must be stable — we sort by
        // doc_id ascending when scores match.
        let a = [42u64];
        let b = [7u64];
        let fused = rrf_fuse(&[&a, &b], RRF_K);

        assert_eq!(fused.len(), 2);
        assert_eq!(fused[0].0, 7);
        assert_eq!(fused[1].0, 42);
        assert!((fused[0].1 - fused[1].1).abs() < f32::EPSILON);
    }

    #[test]
    fn short_doc_id_format() {
        let did = crate::DocumentId::new("notes", "hello.md");
        let id = short_doc_id(did.numeric, &did.full_hex());
        assert!(id.starts_with('#'));
        assert_eq!(id.len(), 7); // # + 6 hex chars
    }

    #[test]
    fn short_doc_id_is_prefix_of_full_hex() {
        let did = crate::DocumentId::new("notes", "hello.md");
        let display = short_doc_id(did.numeric, &did.full_hex());
        // strip the '#' prefix
        let short_hex = &display[1..];
        assert!(did.full_hex().starts_with(short_hex));
    }

    #[test]
    fn disambiguate_doc_ids_preserves_distinct_short_prefixes() {
        let tmp = tempfile::tempdir().unwrap();
        let config_db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();

        let did_a = DocumentId::new("notes", "a.md");
        let did_b = DocumentId::new("notes", "b.md");
        let meta_a = DocumentMetadata {
            collection: "notes".into(),
            relative_path: "a.md".into(),
            mtime: 1,
        };
        let meta_b = DocumentMetadata {
            collection: "notes".into(),
            relative_path: "b.md".into(),
            mtime: 2,
        };
        config_db
            .set_document_metadata_typed(did_a.numeric, &meta_a)
            .unwrap();
        config_db
            .set_document_metadata_typed(did_b.numeric, &meta_b)
            .unwrap();

        let mut results = vec![
            FinalResult {
                rank: 1,
                score: 1.0,
                doc_id: short_doc_id(did_a.numeric, &did_a.full_hex()),
                doc_num_id: did_a.numeric,
                collection: "notes".into(),
                path: "a.md".into(),
                title: "A".into(),
                best_chunk_doc_id: None,
            },
            FinalResult {
                rank: 2,
                score: 0.5,
                doc_id: short_doc_id(did_b.numeric, &did_b.full_hex()),
                doc_num_id: did_b.numeric,
                collection: "notes".into(),
                path: "b.md".into(),
                title: "B".into(),
                best_chunk_doc_id: None,
            },
        ];

        disambiguate_doc_ids(&mut results, &config_db);

        // Each doc_id must be a valid prefix of its full hex
        let hex_a = &results[0].doc_id[1..]; // strip '#'
        let hex_b = &results[1].doc_id[1..];
        assert!(did_a.full_hex().starts_with(hex_a));
        assert!(did_b.full_hex().starts_with(hex_b));
        assert_eq!(hex_a.len(), 6);
        assert_eq!(hex_b.len(), 6);
        // The two doc_ids must be different
        assert_ne!(results[0].doc_id, results[1].doc_id);
    }

    #[test]
    fn bm25_to_final_empty() {
        let results = bm25_to_final(&[]);
        assert!(results.is_empty());
    }

    #[test]
    fn populate_titles_preserves_non_empty_titles() {
        // Regression: hybrid search ran the bm25 leg → set
        // `r.title = "demo::greet"` from Tantivy's stored value, then
        // `populate_titles` was called (because some entries had
        // empty titles after fusion) and overwrote *every* title with
        // the path-derived fallback. The fallback for
        // `src/lib.rs#L3-L6` is the file stem `lib`, so BM25 hits
        // came back titled `lib` instead of `demo::greet`.
        //
        // The fix: only fill in titles that are still empty.
        let tmp = tempfile::TempDir::new().unwrap();
        let config_db = ConfigDb::open(&tmp.path().join("config.db")).unwrap();

        let mut results = vec![
            FinalResult {
                rank: 1,
                score: 0.0328,
                doc_id: "#abcd12".to_string(),
                doc_num_id: 1,
                collection: "demo".to_string(),
                path: "src/lib.rs#L3-L6".to_string(),
                // BM25 already populated this from Tantivy.
                title: "demo::greet".to_string(),
                best_chunk_doc_id: Some(1),
            },
            FinalResult {
                rank: 2,
                score: 0.016,
                doc_id: "#ef3456".to_string(),
                doc_num_id: 2,
                collection: "demo".to_string(),
                path: "src/nested.rs#L1-L4".to_string(),
                // Semantic-only hit: title is empty until populated.
                title: String::new(),
                best_chunk_doc_id: Some(2),
            },
        ];

        populate_titles(&mut results, &config_db);

        // BM25's stored title survives.
        assert_eq!(results[0].title, "demo::greet");
        // Semantic-only entry gets a path-derived fallback.
        assert_eq!(results[1].title, "nested");
    }

    #[test]
    fn bm25_to_final_preserves_fields() {
        let did = crate::DocumentId::new("notes", "hello.md");
        let input = vec![SearchResult {
            score: 1.5,
            doc_id: did.full_hex(),
            doc_num_id: did.numeric,
            collection: "notes".to_string(),
            path: "hello.md".to_string(),
            title: "Hello".to_string(),
            mtime: 1000,
        }];
        let output = bm25_to_final(&input);
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].rank, 1);
        assert_eq!(output[0].score, 1.5);
        // doc_id is now the short display form (#xxxxxx)
        assert!(output[0].doc_id.starts_with('#'));
        assert_eq!(output[0].doc_id.len(), 7);
        assert_eq!(output[0].doc_num_id, did.numeric);
        assert_eq!(output[0].collection, "notes");
        assert_eq!(output[0].path, "hello.md");
        assert_eq!(output[0].title, "Hello");
    }

    #[test]
    fn bm25_to_final_sets_sequential_ranks() {
        let input = vec![
            SearchResult {
                score: 3.0,
                doc_id: "a".to_string(),
                doc_num_id: 1,
                collection: "c".to_string(),
                path: "a.md".to_string(),
                title: "A".to_string(),
                mtime: 1,
            },
            SearchResult {
                score: 2.0,
                doc_id: "b".to_string(),
                doc_num_id: 2,
                collection: "c".to_string(),
                path: "b.md".to_string(),
                title: "B".to_string(),
                mtime: 2,
            },
            SearchResult {
                score: 1.0,
                doc_id: "c".to_string(),
                doc_num_id: 3,
                collection: "c".to_string(),
                path: "c.md".to_string(),
                title: "C".to_string(),
                mtime: 3,
            },
        ];
        let output = bm25_to_final(&input);
        assert_eq!(output.len(), 3);
        assert_eq!(output[0].rank, 1);
        assert_eq!(output[1].rank, 2);
        assert_eq!(output[2].rank, 3);
    }

    #[test]
    fn search_json_snapshot() {
        let results = vec![FinalResult {
            rank: 1,
            score: 1.2345678,
            doc_id: "#abc123".to_string(),
            doc_num_id: 42,
            collection: "notes".to_string(),
            path: "hello.md".to_string(),
            title: "Hello \"Rust\"".to_string(),
            best_chunk_doc_id: None,
        }];

        let json = format_json_string(&results, "rust\nquery");

        assert_eq!(
            json,
            "{\"query\":\"rust\\nquery\",\"result_count\":1,\"results\":[{\"rank\":1,\"score\":1.234568,\"doc_id\":\"#abc123\",\"collection\":\"notes\",\"path\":\"hello.md\",\"title\":\"Hello \\\"Rust\\\"\"}]}"
        );
    }

    #[test]
    fn search_json_score_precision_is_six_decimals() {
        let results = vec![FinalResult {
            rank: 1,
            score: 1.2,
            doc_id: "#abc123".to_string(),
            doc_num_id: 42,
            collection: "notes".to_string(),
            path: "hello.md".to_string(),
            title: "Hello".to_string(),
            best_chunk_doc_id: None,
        }];

        let json = format_json_string(&results, "rust");
        assert!(json.contains("\"score\":1.200000"));
    }

    #[test]
    fn json_escape_basic() {
        assert_eq!(json_escape("hello"), "\"hello\"");
        assert_eq!(json_escape("he\"llo"), "\"he\\\"llo\"");
        assert_eq!(json_escape("he\\llo"), "\"he\\\\llo\"");
        assert_eq!(json_escape("he\nllo"), "\"he\\nllo\"");
        assert_eq!(json_escape("he\tllo"), "\"he\\tllo\"");
        assert_eq!(json_escape("he\rllo"), "\"he\\rllo\"");
        assert_eq!(json_escape("he\x01llo"), "\"he\\u0001llo\"");
        // Unicode passes through
        assert_eq!(json_escape("caf\u{00e9}"), "\"caf\u{00e9}\"");
    }
}
