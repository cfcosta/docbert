//! Reuse the same normalized document rows for repeated exhaustive searches.

use candle_core::{DType, Tensor};

use super::{
    DecodeCtx,
    DecodeTable,
    Index,
    SearchResult,
    cuda::Decoder,
    decode_chunk_capacity,
    default_device,
    document_batches,
    maxsim,
    rank,
};
use crate::{PlaidError, Result, error::check_finite};

struct Chunk {
    rows: Tensor,
    segments: maxsim::Segments,
}

/// An immutable CUDA snapshot of the nonempty documents in an index.
///
/// The same document batches as [`super::search`] with
/// [`super::SearchParams::exhaustive`] keep GEMM shapes and rounding
/// fixed. Rebuild this snapshot when the source index changes.
pub struct ResidentIndex {
    dim: usize,
    doc_ids: Vec<u64>,
    chunks: Vec<Chunk>,
    bytes: usize,
}

impl ResidentIndex {
    /// Prepare an index for repeated searches within a device storage
    /// budget. The budget covers normalized F32 rows and U32 segment
    /// offsets. Decoding and scoring also need temporary workspace.
    ///
    /// Returns `Ok(None)` on CPU, for empty indexes or if the data
    /// exceeds the budget. Invalid inputs or failed tensor operations
    /// return an error.
    pub fn try_new(index: &Index, budget: usize) -> Result<Option<Self>> {
        Self::with_cap(index, budget, decode_chunk_capacity(index.params.dim))
    }

    fn with_cap(
        index: &Index,
        budget: usize,
        cap: usize,
    ) -> Result<Option<Self>> {
        let dim = index.params.dim;
        let rows = index.num_tokens();
        let bytes = rows.checked_mul(dim).and_then(|n| n.checked_mul(4));
        let Some(bytes) = bytes.filter(|&n| n > 0 && n <= budget) else {
            return Ok(None);
        };
        let device = default_device();
        if !device.is_cuda() {
            return Ok(None);
        }
        index.codec.validate()?;
        if index.codec.dim != dim
            || index.doc_offsets.len() != index.num_documents() + 1
            || index.doc_offsets.first() != Some(&0)
            || index.doc_offsets.last() != Some(&rows)
            || !index.doc_offsets.is_sorted()
            || rows.checked_mul(index.codec.packed_bytes())
                != Some(index.doc_residual_bytes.len())
        {
            return Err(PlaidError::InvalidIndex(
                "inconsistent resident index shape".into(),
            ));
        }
        let docs: Vec<_> = (0..index.num_documents())
            .filter(|&i| index.doc_token_count(i) > 0)
            .collect();
        let batches = || document_batches(index, &docs, cap);
        let Some(bytes) = (docs.len() + batches().count())
            .checked_mul(4)
            .and_then(|n| bytes.checked_add(n))
            .filter(|&n| n <= budget)
        else {
            return Ok(None);
        };
        let table = DecodeTable::new(&index.codec);
        let decoder = Decoder::new(index, &table, device)?;
        let mut chunks = Vec::new();
        for (ids, count) in batches() {
            let ctx = DecodeCtx {
                index,
                candidate_idxs: ids,
                dim,
                total_tokens: count,
                decode_table: &table,
                device,
            };
            let mut offsets = vec![0];
            let rows = decoder.decode(&ctx, &mut offsets)?;
            let segments = maxsim::Segments::new(&offsets, count, device)?;
            chunks.push(Chunk { rows, segments });
        }
        let doc_ids = docs.into_iter().map(|i| index.doc_ids[i]).collect();
        Ok(Some(Self {
            dim,
            doc_ids,
            chunks,
            bytes,
        }))
    }

    /// Device bytes retained in rows and offsets, excluding allocator overhead.
    pub fn storage_bytes(&self) -> usize {
        self.bytes
    }

    /// Score every nonempty document in the snapshot. The query is a
    /// flat row-major F32 matrix. A ragged query, zero limit, non-finite
    /// values or a failed tensor operation return an error.
    pub fn search(
        &self,
        query: &[f32],
        top_k: usize,
    ) -> Result<Vec<SearchResult>> {
        if top_k == 0 || !query.len().is_multiple_of(self.dim) {
            return Err(PlaidError::InvalidIndex(
                "invalid resident search shape or limit".into(),
            ));
        }
        if query.is_empty() {
            return Ok(Vec::new());
        }
        check_finite(query, "query tokens")?;
        let q = Tensor::from_slice(
            query,
            (query.len() / self.dim, self.dim),
            default_device(),
        )?
        .t()?
        .contiguous()?;
        self.score_transposed(&q, top_k)
    }

    /// Score every nonempty document in the snapshot using a 2-D F32
    /// `[n_query_tokens, dim]` tensor without bouncing it through host
    /// memory. When `query` already lives on [`default_device()`], no
    /// host↔device transfer occurs; non-finite query entries still fail
    /// inside the MaxSim reduction kernel.
    pub fn search_tensor(
        &self,
        query: &Tensor,
        top_k: usize,
    ) -> Result<Vec<SearchResult>> {
        let (n_q, dim) = query.dims2()?;
        if top_k == 0 || dim != self.dim || query.dtype() != DType::F32 {
            return Err(PlaidError::InvalidIndex(
                "invalid resident search shape, dtype, or limit".into(),
            ));
        }
        if n_q == 0 {
            return Ok(Vec::new());
        }
        let q = query.to_device(default_device())?.t()?.contiguous()?;
        self.score_transposed(&q, top_k)
    }

    fn score_transposed(
        &self,
        q: &Tensor,
        top_k: usize,
    ) -> Result<Vec<SearchResult>> {
        let mut results = Vec::with_capacity(self.chunks.len());
        for chunk in &self.chunks {
            let scores = chunk.rows.matmul(q)?;
            results.push(chunk.segments.totals(&scores)?);
        }
        // A single synchronized transfer for all chunks.
        let scores = maxsim::read(&Tensor::cat(&results, 0)?)?;
        let hits = self
            .doc_ids
            .iter()
            .copied()
            .zip(scores)
            .map(|(doc_id, score)| SearchResult { doc_id, score })
            .collect();
        Ok(rank(hits, top_k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        codec::{EncodedVector, ResidualCodec},
        index::{IndexParams, build_inverted_file_from_flat},
        search::{SearchParams, batch_maxsim_with_cap, search},
    };

    fn fixture(dim: usize, nbits: u32) -> Index {
        let buckets = 1usize << nbits;
        let codec = ResidualCodec {
            dim,
            nbits,
            centroids: [vec![0.5; dim], vec![-0.5; dim]].concat(),
            bucket_weights: (0..buckets)
                .map(|i| (i as f32 - 1.) / 1024.)
                .collect(),
            bucket_cutoffs: (1..buckets)
                .map(|i| (i as f32 - 1.5) / 1024.)
                .collect(),
        };
        let offsets = [0, 0, 4, 4, 5, 6, 6];
        let ids = [1, 0, 1, 1, 0, 0];
        let docs = offsets
            .windows(2)
            .map(|w| {
                (w[0]..w[1])
                    .map(|i| EncodedVector {
                        centroid_id: ids[i],
                        codes: vec![
                            if i < 4 { 13 * i as u8 } else { 255 };
                            codec.packed_bytes()
                        ],
                    })
                    .collect()
            })
            .collect();
        Index::from_encoded_docs(
            IndexParams {
                dim,
                nbits,
                k_centroids: 2,
                max_kmeans_iters: 1,
            },
            codec,
            vec![98, 55, 87, 17, 2, 99],
            docs,
            build_inverted_file_from_flat(&ids, &offsets, 2),
        )
    }

    fn bits(hits: &[SearchResult]) -> Vec<(u64, u32)> {
        hits.iter().map(|h| (h.doc_id, h.score.to_bits())).collect()
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn resident_scoring_preserves_batches_ids_and_score_bits() -> Result<()> {
        for nbits in [1, 2, 4, 8] {
            for dim in [13, 128] {
                let index = fixture(dim, nbits);
                for cap in [1, 4, 5, 6] {
                    let cached =
                        ResidentIndex::with_cap(&index, 1 << 20, cap)?.unwrap();
                    for nq in [1, 19, 33, 65] {
                        let q = (0..nq * dim)
                            .map(|i| (i * 13 % 19) as f32 / 30. - 0.27)
                            .collect::<Vec<_>>();
                        let expected = batch_maxsim_with_cap(
                            &q,
                            &[1, 3, 4],
                            &index,
                            dim,
                            cap,
                        )?
                        .into_iter()
                        .map(|(i, score)| SearchResult {
                            doc_id: index.doc_ids[i],
                            score,
                        })
                        .collect();
                        let expected = rank(expected, 10);
                        assert_eq!(expected.len(), 3);
                        let actual = cached.search(&q, 10)?;
                        assert_eq!(bits(&actual), bits(&expected));
                        assert_eq!(
                            bits(&cached.search(&q, 1)?),
                            bits(&expected[..1])
                        );
                        if cap == 6 {
                            assert_eq!(
                                bits(&actual),
                                bits(&search(
                                    &index,
                                    &q,
                                    SearchParams::exhaustive(10)
                                )?)
                            );
                        }
                    }
                    let hits = cached.search(&vec![0.; dim], 10)?;
                    assert_eq!(bits(&hits), [(2, 0), (17, 0), (55, 0)]);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn budget_includes_offsets_and_the_snapshot_owns_its_rows() -> Result<()> {
        let mut index = fixture(13, 2);
        let bytes = 6 * 13 * 4 + (3 + 1) * 4;
        assert!(ResidentIndex::try_new(&index, bytes - 1)?.is_none());
        let resident = ResidentIndex::try_new(&index, bytes)?.unwrap();
        assert_eq!(resident.storage_bytes(), bytes);
        let q = [1.; 13];
        let before = search(&index, &q, SearchParams::exhaustive(3))?;
        index.doc_ids.fill(0);
        index.doc_centroid_ids[0] = 2;
        assert!(matches!(
            ResidentIndex::try_new(&index, bytes),
            Err(PlaidError::InvalidIndex(_))
        ));
        index.doc_offsets[1] = 42;
        assert!(matches!(
            ResidentIndex::try_new(&index, bytes),
            Err(PlaidError::InvalidIndex(_))
        ));
        drop(index);
        assert_eq!(bits(&resident.search(&q, 3)?), bits(&before));
        assert!(resident.search(&[], 10)?.is_empty());
        assert!(resident.search(&q, 0).is_err());
        assert!(resident.search(&q[..12], 10).is_err());
        assert!(matches!(
            resident.search(&[f32::NAN; 13], 1),
            Err(PlaidError::NonFinite("query tokens"))
        ));
        assert!(matches!(
            resident.search(&[f32::MAX; 13], 1),
            Err(PlaidError::NonFinite(_))
        ));
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn search_tensor_and_exhaustive_tensor_match_slice_bits() -> Result<()> {
        let device = default_device();
        let index = fixture(13, 2);
        let resident = ResidentIndex::try_new(&index, 1 << 20)?.unwrap();
        for nq in [1, 19, 33, 65] {
            let q: Vec<f32> = (0..nq * 13)
                .map(|i| (i * 13 % 19) as f32 / 30. - 0.27)
                .collect();
            let expected = search(&index, &q, SearchParams::exhaustive(10))?;
            let q_tensor = Tensor::from_slice(&q, (nq, 13), device)?;
            assert_eq!(
                bits(&resident.search_tensor(&q_tensor, 10)?),
                bits(&expected),
                "resident search_tensor mismatch for nq={nq}"
            );
            assert_eq!(
                bits(&crate::search::search_exhaustive_tensor(
                    &index, &q_tensor, 10
                )?),
                bits(&expected),
                "streamed search_exhaustive_tensor mismatch for nq={nq}"
            );
        }
        let empty = Tensor::zeros((0, 13), DType::F32, device)?;
        assert!(resident.search_tensor(&empty, 10)?.is_empty());
        assert!(
            crate::search::search_exhaustive_tensor(&index, &empty, 10)?
                .is_empty()
        );
        let bad_dim = Tensor::zeros((1, 12), DType::F32, device)?;
        assert!(resident.search_tensor(&bad_dim, 10).is_err());
        assert!(
            crate::search::search_exhaustive_tensor(&index, &bad_dim, 10)
                .is_err()
        );
        let bad_dtype = Tensor::zeros((1, 13), DType::BF16, device)?;
        assert!(resident.search_tensor(&bad_dtype, 10).is_err());
        assert!(
            crate::search::search_exhaustive_tensor(&index, &bad_dtype, 10)
                .is_err()
        );
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            let bad_q = Tensor::from_slice(&[bad; 13], (1, 13), device)?;
            assert!(matches!(
                resident.search_tensor(&bad_q, 1),
                Err(PlaidError::NonFinite(_))
            ));
            assert!(matches!(
                crate::search::search_exhaustive_tensor(&index, &bad_q, 1),
                Err(PlaidError::NonFinite(_))
            ));
        }
        Ok(())
    }
}
