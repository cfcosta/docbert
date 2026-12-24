//! Query-time search over a built [`Index`].
//!
//! The flow mirrors PLAID's reference implementation:
//!
//! 1. For every query token, find the `n_probe` top dot-product coarse
//!    centroids (matching `S_c,q = C · Q^T`). This is paper Stage 1.
//! 2. *Optional* centroid pruning: drop probed centroids whose best
//!    score across all query tokens sits below
//!    `centroid_score_threshold`. This is used both here (to shrink the
//!    reachable centroid set before postings are gathered) and below,
//!    at token level, when scoring `D̃`.
//! 3. Union the doc-level IVF postings for the surviving centroids to
//!    get a set of candidate documents.
//! 4. *Optional* centroid interaction. When `n_candidate_docs` is set,
//!    the cascade runs in two refinement passes:
//!    - Stage 2 (paper §4.3): approximate MaxSim with the pruned mask
//!      applied at token level; keep top `n_candidate_docs` (paper's
//!      `ndocs`).
//!    - Stage 3 (paper §4.2): approximate MaxSim without pruning on
//!      the Stage 2 survivors; keep top `n_candidate_docs / 4` (paper's
//!      `ndocs/4` empirical heuristic rounded up). The paper defaults
//!      ensure this limit is at least `top_k`.
//! 5. Decode the survivors' stored residual codes into approximate
//!    embeddings and compute exact MaxSim against the query.
//! 6. Sort by exact MaxSim score and return the top-`top_k`.
//!
//! The pruning and interaction stages share a precomputed
//! `[n_centroids, n_query_tokens]` query-centroid score matrix that
//! step 1 would conceptually compute anyway, and together they
//! drastically shrink the set of candidates reaching the expensive
//! decode in step 5. Callers that want the legacy behaviour (every
//! probed candidate decodes, no pruning) can pass
//! `n_candidate_docs = None` and `centroid_score_threshold = None`.

use candle_core::{DType, Device, Tensor};

#[cfg(feature = "cuda")]
mod centroid;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
mod maxsim;
#[cfg(feature = "cuda")]
mod resident;
#[cfg(feature = "cuda")]
pub use resident::ResidentIndex;

use crate::{
    Result,
    codec::DecodeTable,
    device::default_device,
    distance::dot,
    index::Index,
};

/// Tunable knobs for a single search call.
#[derive(Debug, Clone, Copy)]
pub struct SearchParams {
    /// Number of top-scoring documents to return.
    pub top_k: usize,
    /// Number of top dot-product centroids each query token probes.
    pub n_probe: usize,
    /// Maximum number of candidates surviving PLAID's
    /// centroid-interaction stage that proceed to full decode +
    /// exact MaxSim. `None` disables centroid interaction and sends
    /// every probed candidate straight to decode — correct but
    /// slower for large corpora.
    pub n_candidate_docs: Option<usize>,
    /// Minimum per-centroid score (max dot product against any query
    /// token) required for a centroid to contribute to candidate
    /// generation and centroid interaction. Centroids below this
    /// threshold are treated as unreachable for this query. `None`
    /// disables pruning, matching the legacy probe behaviour.
    pub centroid_score_threshold: Option<f32>,
}

impl SearchParams {
    /// Score every nonempty document against its decoded, normalized
    /// token rows. This bypasses both shortlist stages. Residual
    /// compression and any pooling at index time still apply.
    pub const fn exhaustive(top_k: usize) -> Self {
        Self {
            top_k,
            n_probe: usize::MAX,
            n_candidate_docs: None,
            centroid_score_threshold: None,
        }
    }

    /// Defaults from Table 2 of the PLAID paper (Santhanam et al., 2022),
    /// bucketed by requested `top_k`.
    ///
    /// | top_k bucket | nprobe | t_cs | ndocs |
    /// |---           |---     |---   |---    |
    /// | ≤ 10         | 1      | 0.5  | 256   |
    /// | ≤ 100        | 2      | 0.45 | 1024  |
    /// | > 100        | 4      | 0.4  | 4096  |
    ///
    /// The paper derives these empirically on MS MARCO and LoTTE; they
    /// reduce work at the cost of recall. Check against exhaustive
    /// search on your own collection. `ndocs` is at least `4 * top_k` so
    /// Stage 3's `ndocs/4` shortlist can still return enough candidates
    /// for the caller's requested result count.
    pub const fn paper_defaults(top_k: usize) -> Self {
        let (n_probe, t_cs, ndocs) = if top_k <= 10 {
            (1, 0.5_f32, 256)
        } else if top_k <= 100 {
            (2, 0.45_f32, 1024)
        } else {
            (4, 0.4_f32, 4096)
        };
        let ndocs = if ndocs < top_k.saturating_mul(4) {
            top_k.saturating_mul(4)
        } else {
            ndocs
        };
        Self {
            top_k,
            n_probe,
            n_candidate_docs: Some(ndocs),
            centroid_score_threshold: Some(t_cs),
        }
    }
}

/// One entry in a ranked search result list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchResult {
    pub doc_id: u64,
    pub score: f32,
}

/// Run a PLAID-style search over `index` and return the top-`top_k`
/// documents ranked by ColBERT MaxSim against `query_tokens`.
///
/// `query_tokens` is a flat row-major `n_query_tokens × dim` buffer.
/// Results are sorted by score, highest first. Ties are broken by
/// `doc_id` ascending to keep the output deterministic.
///
/// # Errors
///
/// Returns [`PlaidError::Tensor`] if the batched MaxSim matmul fails
/// (e.g. CUDA OOM on the final decode tensor).
/// Rejects non-finite queries, centroid scores and MaxSim similarities.
///
/// # Panics
///
/// Panics if `query_tokens.len() % index.params.dim != 0`, if
/// `params.top_k == 0`, or if `params.n_probe == 0`.
///
/// [`PlaidError::Tensor`]: crate::PlaidError::Tensor
pub fn search(
    index: &Index,
    query_tokens: &[f32],
    params: SearchParams,
) -> Result<Vec<SearchResult>> {
    let dim = index.params.dim;
    assert!(params.top_k > 0, "search: top_k must be positive");
    assert!(params.n_probe > 0, "search: n_probe must be positive");
    assert!(
        query_tokens.len().is_multiple_of(dim),
        "search: query length {} is not a multiple of dim {}",
        query_tokens.len(),
        dim,
    );

    crate::error::check_finite(query_tokens, "query tokens")?;
    if query_tokens.is_empty() || index.num_documents() == 0 {
        return Ok(Vec::new());
    }

    let n_centroids = index.codec.num_centroids();
    let n_probe = params.n_probe.min(n_centroids);

    // Precompute the per-centroid max dot product against any query
    // token when either pruning or centroid interaction is active.
    // Pruning uses it to build a pruned-centroid bitmask for use in
    // both candidate generation and centroid interaction; centroid
    // interaction uses the full qc_scores matrix for approximate
    // per-doc scoring.
    let n_q = query_tokens.len() / dim;
    let qc_scores: Option<Vec<f32>> = (params
        .centroid_score_threshold
        .is_some()
        || params.n_candidate_docs.is_some())
    .then(|| {
        query_centroid_score_matrix(query_tokens, &index.codec.centroids, dim)
    });
    if let Some(scores) = &qc_scores {
        crate::error::check_finite(scores, "query-centroid similarities")?;
    }
    let pruned_mask: Option<Vec<bool>> =
        match (qc_scores.as_ref(), params.centroid_score_threshold) {
            (Some(scores), Some(threshold)) => Some(
                scores
                    .chunks_exact(n_q)
                    .map(|row| row.iter().all(|&score| score < threshold))
                    .collect(),
            ),
            _ => None,
        };

    // Selecting every center needs no scoring or sorting for probes.
    // Otherwise reuse the same rounded F32 dots as the shortlist. Mark
    // each center once even if multiple query tokens select its list.
    let mut selected = vec![n_probe == n_centroids; n_centroids];
    if n_probe < n_centroids {
        for (qi, token) in query_tokens.chunks_exact(dim).enumerate() {
            let ids = if let Some(scores) = &qc_scores {
                let dots = scores.chunks_exact(n_q).map(|row| row[qi]);
                top_indices(dots.enumerate().collect(), n_probe)
            } else {
                // Keep the one-row memory bound when no later stage
                // needs the score matrix.
                let row = query_centroid_score_matrix(
                    token,
                    &index.codec.centroids,
                    dim,
                );
                crate::error::check_finite(
                    &row,
                    "query-centroid similarities",
                )?;
                top_indices(row.into_iter().enumerate().collect(), n_probe)
            };
            for id in ids {
                selected[id] = true;
            }
        }
    }
    let mut candidate_docs = vec![false; index.num_documents()];
    for (id, take) in selected.into_iter().enumerate() {
        if !take || pruned_mask.as_ref().is_some_and(|mask| mask[id]) {
            continue;
        }
        for &doc_idx in index.ivf.docs_for_centroid(id) {
            candidate_docs[doc_idx as usize] = true;
        }
    }

    let mut candidate_idxs: Vec<usize> = candidate_docs
        .iter()
        .enumerate()
        .filter_map(|(idx, &is_cand)| {
            (is_cand && index.doc_token_count(idx) > 0).then_some(idx)
        })
        .collect();

    // 3. Centroid interaction: when the caller set `n_candidate_docs`,
    //    cheaply rank candidates via the precomputed query-centroid
    //    score matrix and keep only the top survivors before paying
    //    for full decode + exact MaxSim.
    //
    //    The `if let` pattern-matches both fields at once so the
    //    compiler can prove qc_scores is Some under this arm — no
    //    `expect` gymnastics needed.
    if let (Some(n_stage2), Some(qc_scores)) =
        (params.n_candidate_docs, qc_scores.as_ref())
    {
        // With an empty mask the two rankings and their tie-breaks
        // coincide. The smaller prefix can be selected directly.
        if n_stage2 == 0
            || pruned_mask
                .as_ref()
                .is_some_and(|mask| mask.contains(&true))
        {
            candidate_idxs = shortlist_by_approx_score(
                candidate_idxs,
                index,
                qc_scores,
                n_q,
                pruned_mask.as_deref(),
                n_stage2,
            )?;
        }

        // Stage 3 — unpruned centroid interaction. Refines the Stage 2
        // survivors down to `ndocs/4`, matching the paper's empirical
        // heuristic. Callers that want top-`k` results should set
        // `n_candidate_docs >= 4 * top_k` so Stage 3 doesn't undershoot
        // their requested result count. The paper defaults do this.
        let n_stage3 = n_stage2.div_ceil(4).max(1);
        candidate_idxs = shortlist_by_approx_score(
            candidate_idxs,
            index,
            qc_scores,
            n_q,
            None,
            n_stage3,
        )?;
    }

    // 5. Score every surviving candidate with one batched MaxSim matmul
    //    on decoded tokens.
    let scored: Vec<SearchResult> = if candidate_idxs.is_empty() {
        Vec::new()
    } else {
        batch_maxsim(query_tokens, &candidate_idxs, index, dim)?
            .into_iter()
            .map(|(doc_idx, score)| SearchResult {
                doc_id: index.doc_ids[doc_idx],
                score,
            })
            .collect()
    };

    Ok(rank(scored, params.top_k))
}

fn rank(mut scored: Vec<SearchResult>, top_k: usize) -> Vec<SearchResult> {
    let compare = |a: &SearchResult, b: &SearchResult| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    };
    // Selection uses the same tie-break as the final sort. Equal pairs
    // are bit-identical for finite scores except for signed zero when
    // document IDs repeat. Preserve stable order in that case.
    if top_k < scored.len()
        && !scored
            .iter()
            .any(|hit| hit.score.to_bits() == (-0.0f32).to_bits())
    {
        scored.select_nth_unstable_by(top_k, compare);
        scored.truncate(top_k);
        scored.sort_unstable_by(compare);
    } else {
        scored.sort_by(compare);
        scored.truncate(top_k);
    }
    scored
}

/// Indices of the `n` centroids with the highest dot-product against
/// `point`, most relevant first.
///
/// This is the multi-centroid counterpart to
/// [`crate::kmeans::nearest_centroid`]. It implements PLAID's
/// query-centroid scoring `S_c,q = C · Q^T` (one row per query token),
/// which is the ranking the paper uses for candidate generation.
///
/// Dot product is used here instead of squared L2 because the paper and
/// ColBERT's downstream MaxSim both operate on dot-product similarity.
/// For centroids with varying magnitudes the two metrics disagree, and
/// dot product is what keeps probe ordering consistent with the scorer.
/// Ties are broken toward the earlier centroid index for determinism.
///
/// The output vector has length `min(n, num_centroids)`.
///
/// # Panics
///
/// Panics on any shape mismatch between `point`, `centroids`, and `dim`.
pub fn top_n_centroids(
    point: &[f32],
    centroids: &[f32],
    dim: usize,
    n: usize,
) -> Vec<usize> {
    assert_eq!(
        point.len(),
        dim,
        "top_n_centroids: point length {} does not match dim {}",
        point.len(),
        dim,
    );
    assert!(dim > 0, "top_n_centroids: dim must be positive");
    assert!(
        !centroids.is_empty() && centroids.len().is_multiple_of(dim),
        "top_n_centroids: centroids length {} is not a positive multiple of dim {}",
        centroids.len(),
        dim,
    );

    let scores = centroids
        .chunks_exact(dim)
        .enumerate()
        .map(|(i, c)| (i, dot(point, c)))
        .collect();
    top_indices(scores, n)
}

// The original index is part of the comparison, including at the
// partition boundary. Sorting just the winners retains their order.
fn top_indices(mut scored: Vec<(usize, f32)>, n: usize) -> Vec<usize> {
    let rank = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    };
    if n < scored.len() {
        scored.select_nth_unstable_by(n, rank);
        scored.truncate(n);
    }
    scored.sort_unstable_by(rank);
    scored.into_iter().map(|(i, _)| i).collect()
}

/// Compute the row-major `[n_centroids, n_q]` matrix of query-to-centroid
/// dot products used by PLAID's centroid-interaction stage.
///
/// Materialising the whole matrix once amortises the per-centroid work
/// across every candidate document — the same query-centroid entries
/// get hit by every doc that touches each centroid.
fn query_centroid_score_matrix(
    query_tokens: &[f32],
    centroids: &[f32],
    dim: usize,
) -> Vec<f32> {
    let n_q = query_tokens.len() / dim;
    let n_c = centroids.len() / dim;
    let mut out = vec![0.0f32; n_q * n_c];
    if n_q < 8 || n_c < 8 {
        for (ci, c) in centroids.chunks_exact(dim).enumerate() {
            for (qi, q) in query_tokens.chunks_exact(dim).enumerate() {
                out[ci * n_q + qi] = dot(q, c);
            }
        }
        return out;
    }

    // SIMD across independent queries. Each lane visits dimensions in
    // the original order, with the same separate multiply and add as dot.
    // Reuse a single transposed tile for all centers. Inactive lanes in
    // the final tile never enter the score table.
    const WIDTH: usize = 16;
    let mut tile = vec![[0f32; WIDTH]; dim];
    for (block, queries) in query_tokens.chunks(WIDTH * dim).enumerate() {
        let first = block * WIDTH;
        let count = queries.len() / dim;
        for (lane, q) in queries.chunks_exact(dim).enumerate() {
            for (row, &x) in tile.iter_mut().zip(q) {
                row[lane] = x;
            }
        }
        for (scores, center) in
            out.chunks_exact_mut(n_q).zip(centroids.chunks_exact(dim))
        {
            let mut sums = [0f32; WIDTH];
            for (row, &weight) in tile.iter().zip(center) {
                for lane in 0..WIDTH {
                    sums[lane] += row[lane] * weight;
                }
            }
            scores[first..first + count].copy_from_slice(&sums[..count]);
        }
    }
    out
}

/// Rank `candidate_idxs` by approximate centroid-interaction score
/// and keep the top `limit` survivors.
///
/// A no-op when the input is already smaller than `limit`. Used by
/// both Stage 2 (pruned) and Stage 3 (unpruned) of the paper's
/// centroid-interaction cascade; the only difference between the two
/// callers is the `mask` argument.
fn shortlist_by_approx_score(
    candidate_idxs: Vec<usize>,
    index: &Index,
    qc_scores: &[f32],
    n_q: usize,
    mask: Option<&[bool]>,
    limit: usize,
) -> Result<Vec<usize>> {
    if candidate_idxs.len() <= limit {
        return Ok(candidate_idxs);
    }
    #[cfg(feature = "cuda")]
    if let Some(scores) =
        centroid::score_if_large(&candidate_idxs, index, qc_scores, n_q, mask)?
    {
        let approx = candidate_idxs.into_iter().zip(scores).collect();
        return Ok(top_indices(approx, limit));
    }
    let mut best = vec![f32::NEG_INFINITY; n_q];
    let approx: Vec<(usize, f32)> = candidate_idxs
        .into_iter()
        .map(|doc_idx| {
            let score = approx_centroid_interaction_score(
                index.doc_centroid_ids(doc_idx),
                qc_scores,
                &mut best,
                mask,
            );
            (doc_idx, score)
        })
        .collect();
    // Each candidate was reached through an unpruned centroid, so a
    // non-finite score here indicates overflow, even for negative sums.
    if approx.iter().any(|(_, score)| !score.is_finite()) {
        return Err(crate::PlaidError::NonFinite("centroid interaction score"));
    }
    Ok(top_indices(approx, limit))
}

/// Approximate MaxSim for one candidate doc using only the centroids
/// the doc touches. This is PLAID's centroid-interaction score:
///
/// `Σ_q max_{c ∈ unique_centroids(doc)} qc_scores[c, q]`
///
/// Duplicate centroid ids within the doc are filtered implicitly: a
/// centroid that appears twice can't beat itself in the max, so the
/// running-max shortcut is correct without an explicit dedup pass.
///
/// When `pruned_mask` is `Some`, tokens whose centroid is marked
/// pruned are skipped before the max, matching PLAID §4.3's token-level
/// pruning of `D̃`. If every token in the doc is pruned the result is
/// `f32::NEG_INFINITY`, which sorts below every non-pruned doc in the
/// centroid-interaction shortlist.
fn approx_centroid_interaction_score(
    doc_centroid_ids: &[u32],
    qc_scores: &[f32],
    best: &mut [f32],
    pruned_mask: Option<&[bool]>,
) -> f32 {
    if doc_centroid_ids.is_empty() {
        return 0.0;
    }
    // Scan each token and test its mask once. Adjacent query lanes
    // can update their maxima in parallel, keeping document order.
    let n_q = best.len();
    best.fill(f32::NEG_INFINITY);
    for &cid in doc_centroid_ids {
        let c = cid as usize;
        if pruned_mask.is_some_and(|mask| mask[c]) {
            continue;
        }
        let row = &qc_scores[c * n_q..(c + 1) * n_q];
        for (max, &score) in best.iter_mut().zip(row) {
            *max = if score > *max { score } else { *max };
        }
    }
    // Sum in the original query order, including the initial +0. If
    // every token was masked, all terms are still negative infinity.
    best.iter().fold(0f32, |sum, &score| sum + score)
}

/// Score a batch of candidate docs against `query_tokens` with a
/// padding-free packed MaxSim, matching PLAID §4.5.
///
/// Two decode strategies share the downstream MaxSim reduction:
///
/// - On CPU the fastest path is the hand-rolled LUT walk — a byte
///   lookup per packed slot beats candle's generic `index_select`
///   because there's no kernel-launch overhead to amortise.
/// - On CUDA the centroid bank and byte table stay on device across
///   chunks. A kernel reconstructs centroids and packed residuals in
///   one pass, followed by row normalization and the MaxSim GEMM.
///
/// Reduce the unpadded score matrix in query order on the selected
/// device. CUDA transfers just the final per-document scores.
fn batch_maxsim(
    query_tokens: &[f32],
    candidate_idxs: &[usize],
    index: &Index,
    dim: usize,
) -> Result<Vec<(usize, f32)>> {
    batch_maxsim_with_cap(
        query_tokens,
        candidate_idxs,
        index,
        dim,
        decode_chunk_capacity(dim),
    )
}

/// Target resident-tensor budget per chunk during on-device decode.
///
/// Keep the original conservative allowance of five
/// `[chunk_tokens, dim]` F32 matrices even though direct CUDA decode
/// removes two full-sized intermediates. Changing chunk boundaries
/// can change the GEMM algorithm and its last bits. Allow additional
/// space for the `[chunk_tokens, n_q]` scores. Budgeting around
/// **64 MiB** of combined working set keeps the transient footprint
/// small enough that a 12 GiB card still has room left over once
/// the ColBERT model is resident and a query encode has happened.
///
/// 64 MiB is deliberately loose: candle's matmul reserves its own
/// scratch pool, and we want the chunk loop to compose cleanly with
/// that reservation without a second-order sizing calculation. For a
/// 128-dim ColBERT this lands at ~26K tokens per chunk; for a
/// 1536-dim LateOn it drops to ~2K.
const DECODE_CHUNK_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Rough upper bound on how many tokens we can safely decode in one
/// on-device chunk at `dim` embedding width.
///
/// Returns at least 64 so a pathologically wide model still makes
/// progress — a single doc's tokens fall into one chunk even if the
/// strict byte budget would ask for fewer.
fn decode_chunk_capacity(dim: usize) -> usize {
    let per_token = dim.saturating_mul(4 * 5).max(1);
    (DECODE_CHUNK_BUDGET_BYTES / per_token).max(64)
}

/// Preserve the same GEMM shapes whether a chunk is decoded on demand
/// or kept for reuse. Always take an oversized document on its own.
fn document_batches<'a>(
    index: &'a Index,
    mut docs: &'a [usize],
    cap: usize,
) -> impl Iterator<Item = (&'a [usize], usize)> {
    std::iter::from_fn(move || {
        let mut rows = index.doc_token_count(*docs.first()?);
        let mut end = 1;
        while end < docs.len() {
            let next = index.doc_token_count(docs[end]);
            if rows + next > cap {
                break;
            }
            rows += next;
            end += 1;
        }
        let (chunk, rest) = docs.split_at(end);
        docs = rest;
        Some((chunk, rows))
    })
}

/// Chunked implementation of [`batch_maxsim`] that caps how many
/// candidate tokens may be resident on the device at once.
///
/// Splits `candidate_idxs` into contiguous runs whose cumulative
/// token count stays under `max_tokens_per_chunk`, decodes each run
/// in isolation and performs MaxSim reduction before releasing the
/// chunk's tensors. Peak VRAM during search is therefore bounded by
/// the chunk budget rather than by the total candidate set — which
/// previously blew past available memory for 1536-dim models on
/// modest cards when 200+ documents survived PLAID's Stage 3
/// shortlist.
///
/// When `max_tokens_per_chunk` is larger than the full candidate
/// token count, the loop runs exactly once and the behaviour matches
/// the pre-chunked implementation byte-for-byte.
///
/// [`batch_maxsim`]: crate::search::batch_maxsim
/// Exhaustively score every nonempty document in `index` against a 2-D
/// F32 `[n_query_tokens, dim]` query tensor without bouncing the query
/// through host memory when it already lives on [`default_device()`].
///
/// Produces bit-identical scores and rankings to
/// [`search(index, query_slice, SearchParams::exhaustive(top_k))`](search).
pub fn search_exhaustive_tensor(
    index: &Index,
    query: &Tensor,
    top_k: usize,
) -> Result<Vec<SearchResult>> {
    let (n_q, dim) = query.dims2()?;
    if top_k == 0 || dim != index.params.dim || query.dtype() != DType::F32 {
        return Err(crate::PlaidError::InvalidIndex(
            "invalid exhaustive search shape, dtype, or limit".into(),
        ));
    }
    if n_q == 0 {
        return Ok(Vec::new());
    }
    let candidate_idxs: Vec<usize> = (0..index.num_documents())
        .filter(|&idx| index.doc_token_count(idx) > 0)
        .collect();
    if candidate_idxs.is_empty() {
        let flat = query
            .contiguous()?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        crate::error::check_finite(&flat, "query tokens")?;
        return Ok(Vec::new());
    }
    let q_t = query.to_device(default_device())?;
    let scored: Vec<SearchResult> = batch_maxsim_tensor_with_cap(
        &q_t,
        &candidate_idxs,
        index,
        decode_chunk_capacity(dim),
    )?
    .into_iter()
    .map(|(doc_idx, score)| SearchResult {
        doc_id: index.doc_ids[doc_idx],
        score,
    })
    .collect();
    Ok(rank(scored, top_k))
}

fn batch_maxsim_with_cap(
    query_tokens: &[f32],
    candidate_idxs: &[usize],
    index: &Index,
    dim: usize,
    max_tokens_per_chunk: usize,
) -> Result<Vec<(usize, f32)>> {
    let n_q = query_tokens.len() / dim;
    let total_tokens: usize = candidate_idxs
        .iter()
        .map(|&i| index.doc_token_count(i))
        .sum();

    if total_tokens == 0 || n_q == 0 {
        return Ok(candidate_idxs.iter().map(|&i| (i, 0.0)).collect());
    }

    let device = default_device();
    let q_t = Tensor::from_slice(query_tokens, (n_q, dim), device)?;
    batch_maxsim_tensor_with_cap(
        &q_t,
        candidate_idxs,
        index,
        max_tokens_per_chunk,
    )
}

fn batch_maxsim_tensor_with_cap(
    q_t: &Tensor,
    candidate_idxs: &[usize],
    index: &Index,
    max_tokens_per_chunk: usize,
) -> Result<Vec<(usize, f32)>> {
    let (n_q, dim) = q_t.dims2()?;

    let decode_table = DecodeTable::new(&index.codec);
    let total_tokens: usize = candidate_idxs
        .iter()
        .map(|&i| index.doc_token_count(i))
        .sum();

    if total_tokens == 0 || n_q == 0 {
        return Ok(candidate_idxs.iter().map(|&i| (i, 0.0)).collect());
    }

    let device = default_device();
    enum Backend {
        Cpu,
        #[cfg(feature = "cuda")]
        Cuda(cuda::Decoder),
    }
    let backend = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            Backend::Cuda(cuda::Decoder::new(index, &decode_table, device)?)
        }
        _ => Backend::Cpu,
    };
    let q_transposed = q_t.t()?.contiguous()?;

    let mut out = Vec::with_capacity(candidate_idxs.len());
    for (chunk_candidates, chunk_tokens) in
        document_batches(index, candidate_idxs, max_tokens_per_chunk)
    {
        let mut chunk_offsets: Vec<usize> =
            Vec::with_capacity(chunk_candidates.len() + 1);
        chunk_offsets.push(0);

        let chunk_ctx = DecodeCtx {
            index,
            candidate_idxs: chunk_candidates,
            dim,
            total_tokens: chunk_tokens,
            decode_table: &decode_table,
            device,
        };
        // A chunk of empty documents can precede an oversized document.
        if chunk_tokens == 0 {
            out.extend(chunk_candidates.iter().map(|&idx| (idx, 0.)));
            continue;
        }
        let decoded = match &backend {
            Backend::Cpu => decode_on_cpu(&chunk_ctx, &mut chunk_offsets)?,
            #[cfg(feature = "cuda")]
            Backend::Cuda(decoder) => {
                decoder.decode(&chunk_ctx, &mut chunk_offsets)?
            }
        };

        // `[chunk_tokens, dim] × [dim, n_q]` GEMM, same shape rule as
        // the pre-chunk implementation but bounded by the chunk cap.
        let scores = decoded.matmul(&q_transposed)?;
        let totals = match &backend {
            Backend::Cpu => reduce_on_host(&scores, &chunk_offsets)?,
            #[cfg(feature = "cuda")]
            Backend::Cuda(_) => maxsim::reduce(&scores, &chunk_offsets)?,
        };
        out.extend(chunk_candidates.iter().copied().zip(totals));
    }

    Ok(out)
}

/// Scalar reference for CPU and CUDA shapes beyond the device index range.
fn reduce_on_host(scores: &Tensor, offsets: &[usize]) -> Result<Vec<f32>> {
    let n_q = scores.dim(1)?;
    let scores_flat = scores.flatten_all()?.to_vec1::<f32>()?;
    crate::error::check_finite(&scores_flat, "MaxSim similarities")?;
    let mut out = Vec::with_capacity(offsets.len() - 1);
    for range in offsets.windows(2) {
        let mut total = 0.0f32;
        if range[0] != range[1] {
            for q in 0..n_q {
                let mut best = f32::NEG_INFINITY;
                for t in range[0]..range[1] {
                    let s = scores_flat[t * n_q + q];
                    if s > best {
                        best = s;
                    }
                }
                total += best;
            }
            if !total.is_finite() {
                return Err(crate::PlaidError::NonFinite("MaxSim score"));
            }
        }
        out.push(total);
    }
    Ok(out)
}

/// Inputs the two decode strategies share. Grouping them keeps the
/// call-site readable and satisfies clippy's `too_many_arguments`
/// without leaking implementation details into the public API.
struct DecodeCtx<'a> {
    index: &'a Index,
    candidate_idxs: &'a [usize],
    dim: usize,
    total_tokens: usize,
    decode_table: &'a DecodeTable,
    device: &'a Device,
}

/// CPU decode path: walk every candidate token, look up each packed
/// byte in the precomputed LUT, add the centroid dimensions, push
/// into one big row-major buffer, then upload as a single tensor.
///
/// Fast on CPU because the whole loop is contiguous writes plus a
/// 256-entry table of 4 KiB at `nbits=2` that lives in L1 the entire
/// call — measurably faster than routing every token through candle
/// `index_select`, which pays kernel-launch overhead per gather.
fn decode_on_cpu(
    ctx: &DecodeCtx<'_>,
    offsets: &mut Vec<usize>,
) -> Result<Tensor> {
    let codec = &ctx.index.codec;
    let packed_bytes = codec.packed_bytes();
    let mut packed: Vec<f32> = Vec::with_capacity(ctx.total_tokens * ctx.dim);
    let mut ev = crate::codec::EncodedVector {
        centroid_id: 0,
        codes: vec![0u8; packed_bytes],
    };
    for &doc_idx in ctx.candidate_idxs {
        let cids = ctx.index.doc_centroid_ids(doc_idx);
        let bytes = ctx.index.doc_residual_bytes(doc_idx);
        for (i, &cid) in cids.iter().enumerate() {
            ev.centroid_id = cid;
            ev.codes.copy_from_slice(
                &bytes[i * packed_bytes..(i + 1) * packed_bytes],
            );
            let decoded =
                codec.decode_vector_with_table(&ev, ctx.decode_table)?;
            // Row-wise L2 normalise, mirroring decode_with_candle's tail
            // so CPU and GPU paths return comparable scores. See
            // `l2_normalize_rows` for why this matters.
            let norm = decoded
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt()
                .max(1e-12_f32);
            packed.extend(decoded.iter().map(|v| v / norm));
        }
        offsets.push(packed.len() / ctx.dim);
    }
    Ok(Tensor::from_vec(
        packed,
        (ctx.total_tokens, ctx.dim),
        ctx.device,
    )?)
}

/// Original Candle reference. U8 index_select on CUDA interprets 255
/// as a padding sentinel. Widen bytes to U32 here so all slots survive.
#[cfg(test)]
fn decode_with_candle(
    ctx: &DecodeCtx<'_>,
    offsets: &mut Vec<usize>,
) -> Result<Tensor> {
    let packed_bytes_per_vec = ctx.index.codec.packed_bytes();
    let codes_per_byte = ctx.decode_table.codes_per_byte();
    let decoded_row_width = packed_bytes_per_vec * codes_per_byte;
    debug_assert!(decoded_row_width >= ctx.dim);

    // Flat gather buffers — slice directly out of the index's
    // StridedTensor-style storage. For each candidate we contribute
    // its `doc_centroid_ids` slice (`[n_tokens]` u32) and its
    // `doc_residual_bytes` slice (`[n_tokens, packed_bytes_per_vec]`
    // u8), extended into the flat upload buffers.
    let mut centroid_ids: Vec<u32> = Vec::with_capacity(ctx.total_tokens);
    let mut packed_bytes: Vec<u32> =
        Vec::with_capacity(ctx.total_tokens * packed_bytes_per_vec);
    for &doc_idx in ctx.candidate_idxs {
        let doc_cids = ctx.index.doc_centroid_ids(doc_idx);
        let doc_bytes = ctx.index.doc_residual_bytes(doc_idx);
        centroid_ids.extend_from_slice(doc_cids);
        packed_bytes.extend(doc_bytes.iter().map(|&b| b as u32));
        offsets.push(centroid_ids.len());
    }

    let n_centroids = ctx.index.codec.num_centroids();
    let centroids_t = Tensor::from_slice(
        ctx.index.codec.centroids.as_slice(),
        (n_centroids, ctx.dim),
        ctx.device,
    )?;
    let weights_t = Tensor::from_slice(
        ctx.decode_table.weights_flat(),
        (256, codes_per_byte),
        ctx.device,
    )?;
    let cent_idx_t =
        Tensor::from_vec(centroid_ids, (ctx.total_tokens,), ctx.device)?;
    let byte_idx_t = Tensor::from_vec(
        packed_bytes,
        (ctx.total_tokens * packed_bytes_per_vec,),
        ctx.device,
    )?;

    let centroid_emb = centroids_t.index_select(&cent_idx_t, 0)?;
    let residuals_flat = weights_t.index_select(&byte_idx_t, 0)?;
    let residuals_padded =
        residuals_flat.reshape((ctx.total_tokens, decoded_row_width))?;
    let residuals = if decoded_row_width == ctx.dim {
        residuals_padded
    } else {
        residuals_padded.narrow(1, 0, ctx.dim)?
    };
    let decoded = (centroid_emb + residuals)?;
    l2_normalize_rows(&decoded)
}

/// Row-wise L2-normalise an `[n, dim]` tensor. Matches fast-plaid's
/// `decompress_residuals` tail: ColBERT was trained with unit-norm
/// token embeddings, so MaxSim (a dot product) assumes unit rows
/// downstream. Quantise → centroid+residual reconstruction drifts
/// norms a little away from 1; this pulls them back so the matmul
/// that follows stays a proper cosine similarity.
#[cfg(any(test, feature = "cuda"))]
fn l2_normalize_rows(decoded: &Tensor) -> Result<Tensor> {
    let squared = decoded.sqr()?;
    let norm_sq = squared.sum_keepdim(1)?; // [n, 1]
    // Clamp away from zero after sqrt — a stray all-zero row (possible
    // with pathological residuals in tests) would otherwise produce a
    // division by zero below.
    let norm = norm_sq.sqrt()?.clamp(1e-12f32, f32::INFINITY)?;
    Ok(decoded.broadcast_div(&norm)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        distance::dot,
        index::{DocumentTokens, IndexParams, build_index},
    };

    #[test]
    fn ranked_prefix_matches_stable_full_sort_including_score_bits() {
        let bits = |hits: &[SearchResult]| {
            hits.iter()
                .map(|hit| (hit.doc_id, hit.score.to_bits()))
                .collect::<Vec<_>>()
        };
        for len in [0, 1, 19, 80, 81, 801, 5183] {
            for zero in [0.0f32, -0.0f32] {
                let scores = [
                    -9.0,
                    -f32::from_bits(1),
                    0.0,
                    zero,
                    0.0,
                    f32::from_bits(1),
                    1.25,
                    1.25,
                ];
                let mut hits: Vec<_> = (0..len)
                    .map(|i| SearchResult {
                        doc_id: (i * 7 % 37) as u64,
                        score: scores[i % scores.len()],
                    })
                    .collect();
                for _ in 0..2 {
                    let mut reference = hits.clone();
                    reference.sort_by(|a, b| {
                        b.score
                            .partial_cmp(&a.score)
                            .unwrap()
                            .then(a.doc_id.cmp(&b.doc_id))
                    });
                    for k in [0, 1, 10, 80, len / 2, 800, len, usize::MAX] {
                        assert_eq!(
                            bits(&rank(hits.clone(), k)),
                            bits(&reference[..k.min(len)])
                        );
                    }
                    hits.reverse();
                }
            }
        }
    }

    fn params() -> IndexParams {
        IndexParams {
            dim: 2,
            nbits: 2,
            k_centroids: 2,
            max_kmeans_iters: 50,
        }
    }

    /// Two well-separated clusters of **unit-norm** 2-D tokens in three
    /// documents. This mirrors the real-world ColBERT invariant that
    /// token embeddings live on the unit sphere, which is what makes
    /// the dot-product MaxSim meaningful. Doc 1 points east, doc 2
    /// points north, doc 3 has one token in each cluster.
    fn corpus() -> Vec<DocumentTokens> {
        // Unit vectors by construction.
        let east_a = [1.0f32, 0.0];
        let east_b = normalize([0.98, 0.2]);
        let east_c = normalize([0.97, -0.24]);
        let north_a = [0.0f32, 1.0];
        let north_b = normalize([0.2, 0.98]);
        let north_c = normalize([-0.24, 0.97]);

        let mut doc1 = Vec::new();
        doc1.extend_from_slice(&east_a);
        doc1.extend_from_slice(&east_b);
        doc1.extend_from_slice(&east_c);

        let mut doc2 = Vec::new();
        doc2.extend_from_slice(&north_a);
        doc2.extend_from_slice(&north_b);
        doc2.extend_from_slice(&north_c);

        let mut doc3 = Vec::new();
        doc3.extend_from_slice(&east_a);
        doc3.extend_from_slice(&north_a);

        vec![
            DocumentTokens {
                doc_id: 1,
                tokens: doc1,
                n_tokens: 3,
            },
            DocumentTokens {
                doc_id: 2,
                tokens: doc2,
                n_tokens: 3,
            },
            DocumentTokens {
                doc_id: 3,
                tokens: doc3,
                n_tokens: 2,
            },
        ]
    }

    fn normalize(v: [f32; 2]) -> [f32; 2] {
        let norm = (v[0] * v[0] + v[1] * v[1]).sqrt();
        [v[0] / norm, v[1] / norm]
    }

    #[test]
    fn selecting_a_prefix_matches_full_sort_with_boundary_ties() {
        for k in [1, 2, 3, 31, 32, 128, 257, 4097] {
            let mut pairs: Vec<_> = (0..k)
                .rev()
                .map(|i| {
                    (
                        i,
                        match i % 7 {
                            0 => f32::NEG_INFINITY,
                            1 => -0.,
                            2 => 0.,
                            _ => (i % 5) as f32 - 3.,
                        },
                    )
                })
                .collect();
            let original = pairs.clone();
            pairs.sort_by(|a, b| {
                b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0))
            });
            for n in [0, 1, 2, 4, k / 2, k - 1, k, k + 1] {
                let expected: Vec<_> =
                    pairs.iter().take(n).map(|v| v.0).collect();
                assert_eq!(top_indices(original.clone(), n), expected);
            }
        }
    }

    #[test]
    fn top_n_centroids_ranks_by_descending_dot_product() {
        // Three centroids on the +x axis at magnitudes 0, 5, and 12.
        // Query at (4, 0). Dot products are 0, 20, 48; PLAID ranks by
        // descending relevance (`S_c,q = C · Q^T`), so the biggest
        // dot product wins.
        let centroids = [0.0, 0.0, 5.0, 0.0, 12.0, 0.0];
        let out = top_n_centroids(&[4.0, 0.0], &centroids, 2, 3);
        assert_eq!(out, vec![2, 1, 0]);
    }

    #[test]
    fn top_n_centroids_breaks_ties_toward_earlier_index() {
        // Zero query makes every dot product 0. The deterministic
        // tie-break is "earliest index wins".
        let centroids = [1.0, 0.0, 0.0, 1.0, -1.0, 0.0];
        let out = top_n_centroids(&[0.0, 0.0], &centroids, 2, 3);
        assert_eq!(out, vec![0, 1, 2]);
    }

    #[test]
    fn top_n_centroids_on_unit_norm_centroids_picks_most_aligned() {
        // All centroids and the query are unit-norm. Dot product then
        // reduces to cosine similarity, so the best-aligned centroid
        // wins. Here (0.6, 0.8) is the closest direction to (1, 0).
        let centroids = [
            0.6, 0.8, //
            0.0, 1.0, //
            -1.0, 0.0, //
            1.0, 0.0,
        ];
        let out = top_n_centroids(&[1.0, 0.0], &centroids, 2, 2);
        assert_eq!(out, vec![3, 0]);
    }

    #[test]
    fn top_n_centroids_caps_at_num_centroids() {
        let centroids = [0.0, 0.0, 5.0, 0.0];
        let out = top_n_centroids(&[0.0, 0.0], &centroids, 2, 10);
        assert_eq!(out, vec![0, 1]);
    }

    #[test]
    fn reject_nonfinite_query_tokens_before_probing() {
        let index = build_index(&corpus(), params()).unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                search(&index, &[1., bad], SearchParams::paper_defaults(1)),
                Err(crate::PlaidError::NonFinite("query tokens"))
            ));
        }
    }

    #[test]
    fn reject_centroid_overflow_before_selection() {
        let mut index = build_index(&corpus(), params()).unwrap();
        index.codec.centroids.copy_from_slice(&[2., -2., 1., 0.]);
        for params in [
            SearchParams::paper_defaults(1),
            SearchParams {
                top_k: 1,
                n_probe: 1,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        ] {
            for q in [[f32::MAX, 0.], [f32::MAX, f32::MAX]] {
                assert!(matches!(
                    search(&index, &q, params),
                    Err(crate::PlaidError::NonFinite(
                        "query-centroid similarities"
                    ))
                ));
            }
        }
        index.codec.centroids.fill(1.);
        let params = SearchParams {
            top_k: 1,
            n_probe: 2,
            n_candidate_docs: Some(1),
            centroid_score_threshold: None,
        };
        for x in [f32::MAX, -f32::MAX] {
            assert!(matches!(
                search(&index, &[x, 0., x, 0.], params),
                Err(crate::PlaidError::NonFinite("centroid interaction score"))
            ));
        }
    }

    #[test]
    fn search_returns_empty_for_empty_query() {
        let index = build_index(&corpus(), params()).unwrap();
        let out = search(
            &index,
            &[],
            SearchParams {
                top_k: 3,
                n_probe: 2,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn search_ranks_matching_cluster_highest() {
        // Unit-norm query pointing east. Doc 1 has three east tokens,
        // doc 3 has one east and one north token, doc 2 is entirely
        // north. MaxSim should prefer doc 1.
        let index = build_index(&corpus(), params()).unwrap();
        let out = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 3,
                n_probe: 2,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert!(!out.is_empty(), "should surface at least one doc");
        assert_eq!(out[0].doc_id, 1, "closest doc should rank first");
    }

    #[test]
    fn search_respects_top_k() {
        let index = build_index(&corpus(), params()).unwrap();
        let out = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 1,
                n_probe: 2,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn search_scores_are_non_increasing() {
        let index = build_index(&corpus(), params()).unwrap();
        // Two query tokens, one east, one north.
        let out = search(
            &index,
            &[1.0, 0.0, 0.0, 1.0],
            SearchParams {
                top_k: 3,
                n_probe: 2,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        for pair in out.windows(2) {
            assert!(
                pair[0].score >= pair[1].score,
                "scores must be descending: {pair:?}"
            );
        }
    }

    #[test]
    fn search_with_single_probe_still_finds_the_right_cluster() {
        // With n_probe=1, only one centroid is probed per query token.
        // A query firmly inside one cluster should still surface its
        // corresponding document first.
        let index = build_index(&corpus(), params()).unwrap();
        let out = search(
            &index,
            &[0.0, 1.0],
            SearchParams {
                top_k: 1,
                n_probe: 1,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert_eq!(out[0].doc_id, 2);
    }

    #[test]
    fn search_skips_documents_with_no_tokens() {
        let mut docs = corpus();
        docs.push(DocumentTokens {
            doc_id: 42,
            tokens: vec![],
            n_tokens: 0,
        });
        let index = build_index(&docs, params()).unwrap();
        let out = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 10,
                n_probe: 2,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert!(
            out.iter().all(|r| r.doc_id != 42),
            "empty doc should not appear in results"
        );
    }

    #[test]
    fn search_score_equals_sum_of_maxsim_over_decoded_tokens() {
        // Sanity: the score we return should match a ground-truth
        // MaxSim computed with the same decoded tokens, confirming our
        // per-token similarity is dot product (not -squared_l2).
        let index = build_index(&corpus(), params()).unwrap();
        let query = [1.0f32, 0.0];

        let out = search(
            &index,
            &query,
            SearchParams {
                top_k: 1,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert!(!out.is_empty());

        let top = out[0];
        let doc_idx = index.position_of(top.doc_id).expect("doc present");
        // search() normalises each decoded token to unit norm before
        // MaxSim, matching fast-plaid. The reference we compute here
        // must mirror that to be byte-comparable.
        let decoded: Vec<Vec<f32>> = index
            .doc_tokens_vec(doc_idx)
            .iter()
            .map(|ev| {
                let raw = index.codec.decode_vector(ev).unwrap();
                let norm =
                    raw.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                raw.iter().map(|v| v / norm).collect()
            })
            .collect();

        // Standard MaxSim: Σ max_j q_i · d_j.
        let mut expected = 0.0f32;
        for q in query.as_chunks::<2>().0 {
            let best = decoded
                .iter()
                .map(|d| dot(q, d))
                .fold(f32::NEG_INFINITY, f32::max);
            expected += best;
        }
        assert!(
            (expected - top.score).abs() < 1e-5,
            "score {} differs from ground-truth MaxSim {}",
            top.score,
            expected,
        );
    }

    #[test]
    fn search_works_with_four_bit_residuals() {
        // Build an index with 4-bit residual quantization (16 buckets)
        // and confirm the MaxSim-ranked top result is still the
        // matching-cluster doc.
        let params_4bit = IndexParams {
            dim: 2,
            nbits: 4,
            k_centroids: 2,
            max_kmeans_iters: 50,
        };
        let index = build_index(&corpus(), params_4bit).unwrap();
        let out = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 1,
                n_probe: 2,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert_eq!(out[0].doc_id, 1);
    }

    #[test]
    fn search_survives_large_synthetic_corpus_on_both_clusters() {
        // Bigger synthetic corpus with two distinct unit-norm clusters.
        // An east query must top-rank an east document; same for north.
        let mut docs = Vec::new();
        for i in 0..20 {
            let jitter = i as f32 * 0.003;
            let east = normalize([1.0 - jitter, 0.05 + jitter]);
            docs.push(DocumentTokens {
                doc_id: 100 + i,
                tokens: east.to_vec(),
                n_tokens: 1,
            });
            let north = normalize([0.05 + jitter, 1.0 - jitter]);
            docs.push(DocumentTokens {
                doc_id: 200 + i,
                tokens: north.to_vec(),
                n_tokens: 1,
            });
        }
        let index = build_index(&docs, params()).unwrap();

        let east = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 5,
                n_probe: 2,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        for r in &east {
            assert!(
                (100..120).contains(&r.doc_id),
                "east query should only surface east docs: got {}",
                r.doc_id,
            );
        }

        let north = search(
            &index,
            &[0.0, 1.0],
            SearchParams {
                top_k: 5,
                n_probe: 2,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        for r in &north {
            assert!(
                (200..220).contains(&r.doc_id),
                "north query should only surface north docs: got {}",
                r.doc_id,
            );
        }
    }

    #[test]
    #[should_panic(expected = "top_k must be positive")]
    fn search_panics_on_zero_top_k() {
        let index = build_index(&corpus(), params()).unwrap();
        let _ = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 0,
                n_probe: 1,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
    }

    #[test]
    #[should_panic(expected = "n_probe must be positive")]
    fn search_panics_on_zero_n_probe() {
        let index = build_index(&corpus(), params()).unwrap();
        let _ = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 1,
                n_probe: 0,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
    }

    #[test]
    #[should_panic(expected = "query length")]
    fn search_panics_on_ragged_query() {
        let index = build_index(&corpus(), params()).unwrap();
        let _ = search(
            &index,
            &[1.0, 0.0, 0.5],
            SearchParams {
                top_k: 1,
                n_probe: 1,
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
    }

    #[test]
    fn centroid_interaction_shortlist_caps_candidates_surviving_to_decode() {
        // With only one candidate allowed past centroid interaction we
        // should get exactly one doc in the results, and it must be the
        // best-scoring one under the approximate stage.
        let index = build_index(&corpus(), params()).unwrap();
        let out = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 5,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: Some(1),
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert_eq!(out.len(), 1, "shortlist of 1 must cap output at 1");
        assert_eq!(
            out[0].doc_id, 1,
            "east query should surface the east doc as the survivor",
        );
    }

    #[test]
    fn centroid_interaction_with_large_shortlist_matches_no_shortlist() {
        // A shortlist size at least equal to the number of candidates
        // is effectively no shortlisting — the centroid-interaction
        // stage picks everything through, so results must agree with
        // the legacy `None` path byte-for-byte.
        let index = build_index(&corpus(), params()).unwrap();
        let query = [1.0, 0.0, 0.0, 1.0];

        let legacy = search(
            &index,
            &query,
            SearchParams {
                top_k: 3,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        let shortlisted = search(
            &index,
            &query,
            SearchParams {
                top_k: 3,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: Some(1_000),
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert_eq!(legacy, shortlisted);
    }

    #[test]
    fn centroid_pruning_with_low_threshold_matches_no_pruning() {
        // A threshold below every attainable centroid score is a
        // no-op. For unit-norm centroids the dot product ceiling is
        // ~1, so using −1.0 guarantees every centroid survives.
        let index = build_index(&corpus(), params()).unwrap();
        let query = [1.0, 0.0, 0.0, 1.0];
        let unpruned = search(
            &index,
            &query,
            SearchParams {
                top_k: 3,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: None,
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        let pruned = search(
            &index,
            &query,
            SearchParams {
                top_k: 3,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: None,
                centroid_score_threshold: Some(-1.0),
            },
        )
        .unwrap();
        assert_eq!(unpruned, pruned);
    }

    #[test]
    fn two_stage_interaction_caps_survivors_to_ndocs_div_four() {
        // Paper §4.2/§4.3: Stage 2 shortlists to `ndocs`, Stage 3
        // refines to `ndocs/4`. With 20 synthetic east/north docs, a
        // Stage 2 shortlist of 16, and `top_k` well above the Stage 3
        // cap, we should see at most `16/4 = 4` docs in the final
        // result — the Stage 3 bound, not `top_k` nor Stage 2's 16.
        let mut docs = Vec::new();
        for i in 0..20 {
            let jitter = i as f32 * 0.003;
            let east = normalize([1.0 - jitter, 0.05 + jitter]);
            docs.push(DocumentTokens {
                doc_id: 100 + i,
                tokens: east.to_vec(),
                n_tokens: 1,
            });
        }
        let index = build_index(&docs, params()).unwrap();
        let out = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 20,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: Some(16),
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        assert!(
            out.len() <= 4,
            "Stage 3 must cap the decoded set at ndocs/4 = 4; got {}",
            out.len(),
        );
        assert!(
            !out.is_empty(),
            "Stage 3 should still return at least one result"
        );
    }

    #[test]
    fn a_nonempty_mask_must_keep_the_first_shortlist_pass() {
        // All five documents tie after masking the north centroid. Only
        // the last one also has a northern token. It wins if and only
        // if it survives the first pass, whose tie-break is index order.
        let docs: Vec<_> = (0..5)
            .map(|i| {
                let mut tokens = vec![1., 0.];
                if i == 4 {
                    tokens.extend_from_slice(&[0., 1.]);
                }
                DocumentTokens {
                    doc_id: 50 - i,
                    n_tokens: tokens.len() / 2,
                    tokens,
                }
            })
            .collect();
        let mut index = build_index(&docs, params()).unwrap();
        let east = index.doc_centroid_ids(0)[0] as usize;
        let north = index.doc_centroid_ids(4)[1] as usize;
        assert_ne!(east, north);
        index.codec.centroids[2 * east] = 0.9;
        index.codec.centroids[2 * north + 1] = 0.4;
        for (threshold, expected) in
            [(None, 46), (Some(0.4), 46), (Some(0.5), 50)]
        {
            let params = SearchParams {
                top_k: 1,
                n_probe: 2,
                n_candidate_docs: Some(4),
                centroid_score_threshold: threshold,
            };
            let query = [1., 0., 0., 1.];
            let hits = search(&index, &query, params).unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, expected);
            let params = SearchParams {
                n_candidate_docs: Some(0),
                ..params
            };
            assert!(search(&index, &query, params).unwrap().is_empty());
        }
    }

    #[test]
    fn approx_score_skips_tokens_whose_centroid_is_pruned() {
        // Paper §4.3: D̃ must only be comprised of tokens whose centroid
        // passes the t_cs threshold. This directly exercises that
        // behaviour on a controlled qc_scores matrix.
        //
        // 3 centroids, 2 query tokens. Centroid 0 is strong for q0 only,
        // centroid 1 is strong for q1 only, centroid 2 is mediocre for
        // both. A doc with tokens in centroids [0, 2] would normally
        // pull centroid 2 into the q1 max (because centroid 0 is weak
        // for q1 and centroid 2 at least has 0.4). Pruning centroid 2
        // drops that contribution and only centroid 0's qc values
        // remain.
        let mut best = [0.0; 2];
        // qc_scores layout is row-major [n_c, n_q].
        // q0: centroid 0 = 0.9, centroid 1 = 0.0, centroid 2 = 0.4.
        // q1: centroid 0 = 0.0, centroid 1 = 0.9, centroid 2 = 0.4.
        let qc = [0.9, 0.0, 0.0, 0.9, 0.4, 0.4];
        let doc_cids: [u32; 2] = [0, 2];

        let unpruned =
            approx_centroid_interaction_score(&doc_cids, &qc, &mut best, None);
        // q0: max(0.9, 0.4) = 0.9; q1: max(0.0, 0.4) = 0.4. Total 1.3.
        assert!((unpruned - 1.3).abs() < 1e-5, "unpruned was {unpruned}");

        // Prune centroid 2 (per-centroid max 0.4 < t_cs=0.5).
        let pruned_mask = [false, false, true];
        let pruned = approx_centroid_interaction_score(
            &doc_cids,
            &qc,
            &mut best,
            Some(&pruned_mask),
        );
        // q0: max over {centroid 0} = 0.9; q1: max over {centroid 0} =
        // 0.0. Total 0.9.
        assert!((pruned - 0.9).abs() < 1e-5, "pruned was {pruned}");
    }

    #[test]
    fn query_tiles_preserve_every_dot_including_unused_centers_and_tail_lanes()
    {
        let mut state = 1234_u32;
        let mut values = |len| {
            (0..len)
                .map(|i| {
                    state =
                        state.wrapping_mul(1664525).wrapping_add(1013904223);
                    match i % 83 {
                        0 => f32::from_bits(1),
                        1 => -0.0,
                        2 => 1e10,
                        3 => -1e10,
                        _ => (state as i32) as f32 / 1e9,
                    }
                })
                .collect::<Vec<_>>()
        };
        for dim in [1, 7, 128, 129] {
            for centers in [1, 7, 8, 17, 256] {
                let c = values(centers * dim);
                for queries in [1, 7, 8, 15, 16, 17, 31, 32, 33, 39, 48, 65] {
                    let q = values(queries * dim);
                    let scores = query_centroid_score_matrix(&q, &c, dim);
                    assert_eq!(scores.len(), centers * queries);
                    for (row, center) in
                        scores.chunks_exact(queries).zip(c.chunks_exact(dim))
                    {
                        for (&value, query) in
                            row.iter().zip(q.chunks_exact(dim))
                        {
                            assert_eq!(
                                value.to_bits(),
                                dot(query, center).to_bits()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn query_tiles_keep_rounding_before_addition() {
        let x = 1.0 + f32::EPSILON;
        let y = 1.0 - f32::EPSILON;
        assert_ne!(x.mul_add(y, -1.), 0.);
        let q = [-1., x].repeat(17);
        let c = [1., y].repeat(8);
        assert_eq!(query_centroid_score_matrix(&q, &c, 2), vec![0.; 17 * 8]);
    }

    #[test]
    fn centroid_major_scores_match_scalar_query_loop_bit_for_bit() {
        let mut state = 12345_u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        for n_q in [1, 2, 3, 7, 8, 12, 17, 31, 32, 33, 65, 127] {
            let n_c = 37;
            let dim = 9;
            let mut data = |n: usize| {
                (0..n * dim)
                    .map(|_| (next() as i32) as f32 / 1e9)
                    .collect::<Vec<_>>()
            };
            let q = data(n_q);
            let c = data(n_c);
            let qc = query_centroid_score_matrix(&q, &c, dim);
            let mut best = vec![f32::NAN; n_q];
            for i in 0..128 {
                let mask: Vec<_> =
                    (0..n_c).map(|_| i == 1 || next() % 7 < 3).collect();
                let ids: Vec<_> = (0..i).map(|_| next() % n_c as u32).collect();
                for prune in [Some(mask.as_slice()), None] {
                    let mut expected = 0.0f32;
                    if !ids.is_empty() {
                        for query in q.chunks_exact(dim) {
                            let mut max = f32::NEG_INFINITY;
                            for &id in &ids {
                                let cid = id as usize;
                                if !prune.is_some_and(|m| m[cid]) {
                                    let score = dot(
                                        query,
                                        &c[cid * dim..(cid + 1) * dim],
                                    );
                                    if score > max {
                                        max = score;
                                    }
                                }
                            }
                            expected += max;
                        }
                    }
                    let actual = approx_centroid_interaction_score(
                        &ids, &qc, &mut best, prune,
                    );
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "n_q={n_q} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn approx_score_on_all_pruned_doc_is_negative_infinity() {
        // Every centroid in the doc is masked. The scorer must return a
        // score low enough that the doc loses to any non-empty doc in
        // the centroid-interaction sort.
        let qc = [0.5, 0.5];
        let doc_cids: [u32; 1] = [0];
        let mask = [true];
        let score = approx_centroid_interaction_score(
            &doc_cids,
            &qc,
            &mut [0.],
            Some(&mask),
        );
        assert!(
            score == f32::NEG_INFINITY,
            "all-pruned doc should score -inf, got {score}",
        );
    }

    #[test]
    fn centroid_pruning_excludes_docs_whose_only_centroid_is_below_threshold() {
        // Build an index with two clusters. An east-pointing query
        // scores the east centroid near 1.0 and the north centroid
        // near 0.0. A threshold of 0.5 prunes the north centroid,
        // so doc 2 (pure-north) must be filtered out — but doc 3
        // (mixed east + north) still has an east token and survives.
        let index = build_index(&corpus(), params()).unwrap();
        let out = search(
            &index,
            &[1.0f32, 0.0],
            SearchParams {
                top_k: 5,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: None,
                centroid_score_threshold: Some(0.5),
            },
        )
        .unwrap();
        let ids: Vec<u64> = out.iter().map(|r| r.doc_id).collect();
        assert!(
            !ids.contains(&2),
            "pure-north doc must be pruned when only the east centroid survives the threshold: got {ids:?}",
        );
        assert!(
            ids.contains(&1),
            "east-cluster doc must still rank when its centroid survives: got {ids:?}",
        );
    }

    #[test]
    fn centroid_pruning_with_unreachable_threshold_drops_every_candidate() {
        // No centroid can score higher than ~1.0 against a unit-norm
        // query on unit-norm centroids. A threshold of 10.0 prunes
        // everything, so no docs survive.
        let index = build_index(&corpus(), params()).unwrap();
        let out = search(
            &index,
            &[1.0, 0.0],
            SearchParams {
                top_k: 3,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: None,
                centroid_score_threshold: Some(10.0),
            },
        )
        .unwrap();
        assert!(
            out.is_empty(),
            "every centroid below threshold should yield empty results",
        );
    }

    #[test]
    fn centroid_interaction_preserves_exact_maxsim_on_surviving_candidates() {
        // The final ranking stage still runs exact decoded MaxSim.
        // With a shortlist that keeps everyone, the top-1 score must
        // equal the MaxSim over decoded tokens for that doc.
        let index = build_index(&corpus(), params()).unwrap();
        let query = [1.0f32, 0.0];
        let out = search(
            &index,
            &query,
            SearchParams {
                top_k: 1,
                n_probe: index.codec.num_centroids(),
                n_candidate_docs: Some(1_000),
                centroid_score_threshold: None,
            },
        )
        .unwrap();
        let top = out[0];
        let doc_idx = index.position_of(top.doc_id).unwrap();
        // search() L2-normalises each decoded token before MaxSim;
        // the reference has to mirror that.
        let decoded: Vec<Vec<f32>> = index
            .doc_tokens_vec(doc_idx)
            .iter()
            .map(|ev| {
                let raw = index.codec.decode_vector(ev).unwrap();
                let norm =
                    raw.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                raw.iter().map(|v| v / norm).collect()
            })
            .collect();
        let expected: f32 = query
            .as_chunks::<2>()
            .0
            .iter()
            .map(|q| {
                decoded
                    .iter()
                    .map(|d| dot(q, d))
                    .fold(f32::NEG_INFINITY, f32::max)
            })
            .sum();
        assert!((expected - top.score).abs() < 1e-5);
    }

    // -- GPU decode parity --

    /// When run on CPU-backed candle, `decode_with_candle` still lives on
    /// the code path the CUDA build takes. This test forces that path
    /// and compares every decoded row to the byte-walking CPU decoder
    /// at f32 precision. Any drift in the gather/reshape/narrow chain
    /// would show up here without needing a real GPU.
    #[test]
    fn gpu_decode_path_matches_cpu_decode_element_wise() {
        let index = build_index(&corpus(), params()).unwrap();
        let candidate_idxs: Vec<usize> = (0..index.num_documents()).collect();
        let total_tokens: usize = candidate_idxs
            .iter()
            .map(|&i| index.doc_token_count(i))
            .sum();
        let decode_table = DecodeTable::new(&index.codec);
        let device = Device::Cpu;

        let ctx = DecodeCtx {
            index: &index,
            candidate_idxs: &candidate_idxs,
            dim: index.params.dim,
            total_tokens,
            decode_table: &decode_table,
            device: &device,
        };

        let mut offsets_gpu = vec![0usize];
        let decoded_gpu = decode_with_candle(&ctx, &mut offsets_gpu).unwrap();
        let gpu_rows: Vec<f32> = decoded_gpu
            .to_vec2::<f32>()
            .unwrap()
            .into_iter()
            .flatten()
            .collect();

        let mut offsets_cpu = vec![0usize];
        let decoded_cpu = decode_on_cpu(&ctx, &mut offsets_cpu).unwrap();
        let cpu_rows: Vec<f32> = decoded_cpu
            .to_vec2::<f32>()
            .unwrap()
            .into_iter()
            .flatten()
            .collect();

        assert_eq!(offsets_gpu, offsets_cpu);
        assert_eq!(gpu_rows.len(), cpu_rows.len());
        for (g, c) in gpu_rows.iter().zip(cpu_rows.iter()) {
            assert!(
                (g - c).abs() < 1e-6,
                "GPU decode value {g} != CPU decode value {c}",
            );
        }
    }

    // -- Paper Table 2 defaults --

    #[test]
    fn paper_defaults_match_table_2_verbatim() {
        // PLAID paper Table 2: (nprobe, t_cs, ndocs)
        //   k=10   → (1, 0.50, 256)
        //   k=100  → (2, 0.45, 1024)
        //   k=1000 → (4, 0.40, 4096)
        let p10 = SearchParams::paper_defaults(10);
        assert_eq!(p10.n_probe, 1);
        assert_eq!(p10.centroid_score_threshold, Some(0.5));
        assert_eq!(p10.n_candidate_docs, Some(256));

        let p100 = SearchParams::paper_defaults(100);
        assert_eq!(p100.n_probe, 2);
        assert_eq!(p100.centroid_score_threshold, Some(0.45));
        assert_eq!(p100.n_candidate_docs, Some(1024));

        let p1000 = SearchParams::paper_defaults(1000);
        assert_eq!(p1000.n_probe, 4);
        assert_eq!(p1000.centroid_score_threshold, Some(0.4));
        assert_eq!(p1000.n_candidate_docs, Some(4096));
    }

    #[test]
    fn paper_defaults_clamp_ndocs_to_at_least_4x_top_k() {
        // If a caller asks for top_k = 2000, Table 2's 4096 ndocs would
        // leave Stage 3's ndocs/4 shortlist at 1024 — less than the
        // caller's requested 2000. The constructor bumps ndocs to
        // 4 * top_k so Stage 3 can still return enough candidates.
        let p = SearchParams::paper_defaults(2000);
        assert!(p.n_candidate_docs.unwrap() >= 4 * 2000);
    }

    #[test]
    fn paper_defaults_always_enable_pruning() {
        // Stage 2 centroid pruning is the single biggest algorithmic
        // win in Figure 6 of the paper. `paper_defaults` must never
        // leave it off by accident.
        for &k in &[1_usize, 10, 50, 100, 500, 1000, 10_000] {
            assert!(
                SearchParams::paper_defaults(k)
                    .centroid_score_threshold
                    .is_some(),
                "paper_defaults({k}) left pruning disabled"
            );
        }
    }

    /// Splitting `batch_maxsim` across multiple decode chunks must
    /// produce byte-identical results to a single-chunk run. Keeps
    /// the VRAM-bounding loop honest: any divergence between chunk
    /// boundaries would mean the per-doc MaxSim reduction is leaking
    /// state across calls, which would quietly corrupt search scores
    /// on any real corpus big enough to trip the chunk cap.
    #[test]
    fn batch_maxsim_chunked_matches_single_shot() {
        // A slightly bigger corpus than the shared `corpus()` fixture
        // so multiple chunk caps actually force different splits.
        let mut docs = Vec::new();
        for i in 0..8u64 {
            let jitter = i as f32 * 0.015;
            let east = normalize([1.0 - jitter, 0.05 + jitter]);
            let north = normalize([0.05 + jitter, 1.0 - jitter]);
            let mut tokens = Vec::new();
            tokens.extend_from_slice(&east);
            tokens.extend_from_slice(&east);
            tokens.extend_from_slice(&north);
            docs.push(DocumentTokens {
                doc_id: 200 + i,
                tokens,
                n_tokens: 3,
            });
        }
        let index = build_index(&docs, params()).unwrap();

        // Every doc becomes a candidate so the chunk loop has real
        // work to do regardless of the query.
        let candidate_idxs: Vec<usize> = (0..docs.len()).collect();
        let query = [1.0f32, 0.0, 0.0, 1.0];

        let single_shot = batch_maxsim_with_cap(
            &query,
            &candidate_idxs,
            &index,
            index.params.dim,
            usize::MAX,
        )
        .unwrap();

        // A 1-token cap forces one chunk per doc; 2 tokens forces a
        // split mid-doc-group; 5 tokens crosses doc boundaries
        // asymmetrically. All three must agree with the single-shot
        // run byte-for-byte.
        for cap in [1usize, 2, 5] {
            let chunked = batch_maxsim_with_cap(
                &query,
                &candidate_idxs,
                &index,
                index.params.dim,
                cap,
            )
            .unwrap();
            assert_eq!(
                chunked.len(),
                single_shot.len(),
                "chunked result count differs at cap={cap}"
            );
            for (i, (got, want)) in
                chunked.iter().zip(single_shot.iter()).enumerate()
            {
                assert_eq!(
                    got.0, want.0,
                    "doc index order differs at cap={cap}, i={i}"
                );
                assert!(
                    (got.1 - want.1).abs() < 1e-5,
                    "score diverges at cap={cap}, i={i}: got {} expected {}",
                    got.1,
                    want.1,
                );
            }
        }
    }

    #[test]
    fn decode_chunk_capacity_scales_inversely_with_dim() {
        // Bigger models must produce smaller chunks so the resident
        // working set stays inside the 64 MiB budget.
        let small = decode_chunk_capacity(128);
        let large = decode_chunk_capacity(1536);
        assert!(
            large < small,
            "1536-dim cap {large} should be smaller than 128-dim cap {small}"
        );
        // Floor at 64 tokens keeps tiny-dim corpora from picking a
        // uselessly huge cap that defeats the chunking.
        assert!(
            decode_chunk_capacity(1) >= 64,
            "floor must hold for pathologically small dim"
        );
    }
}

#[cfg(test)]
mod backend_tests;
