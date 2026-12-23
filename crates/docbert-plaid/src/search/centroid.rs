//! Approximate MaxSim uses the same ordered reduction as residual scoring.
//! Each token references a row of the precomputed query-centroid matrix.
use std::borrow::Cow;

use candle_core::{Device, Tensor};

use super::{
    Index,
    cuda::candidate_rows,
    default_device,
    document_batches,
    maxsim::Segments,
};
use crate::{PlaidError, Result};

// Bound each of the table, ID and offset transfers to about 16 MiB.
// As with the decoder, keep an oversized document in a batch of its own.
const MAX_ROWS: usize = (16 << 20) / size_of::<u32>();

pub(super) fn score_if_large(
    docs: &[usize],
    index: &Index,
    qc: &[f32],
    queries: usize,
    mask: Option<&[bool]>,
) -> Result<Option<Vec<f32>>> {
    if queries < 8
        || docs.len() < 256
        || qc.len() > MAX_ROWS
        || !default_device().is_cuda()
    {
        return Ok(None);
    }
    let rows = docs
        .iter()
        .map(|&i| index.doc_token_count(i))
        .sum::<usize>();
    if rows < 65536 {
        return Ok(None);
    }
    score(docs, index, qc, queries, mask, MAX_ROWS, default_device()).map(Some)
}

fn score(
    docs: &[usize],
    index: &Index,
    qc: &[f32],
    queries: usize,
    mask: Option<&[bool]>,
    cap: usize,
    device: &Device,
) -> Result<Vec<f32>> {
    let centers = index.codec.num_centroids();
    if queries == 0
        || centers.checked_mul(queries) != Some(qc.len())
        || mask.is_some_and(|m| m.len() != centers)
    {
        return Err(PlaidError::InvalidIndex(
            "invalid centroid score table".into(),
        ));
    }
    crate::error::check_finite(qc, "query-centroid similarities")?;
    let mut table = Cow::Borrowed(qc);
    if let Some(mask) = mask {
        for (i, &pruned) in mask.iter().enumerate() {
            if pruned {
                table.to_mut()[i * queries..(i + 1) * queries]
                    .fill(f32::NEG_INFINITY);
            }
        }
    }
    let scores = Tensor::from_slice(&table, (centers, queries), device)?;
    let mut totals = Vec::with_capacity(docs.len());
    for (chunk, rows) in document_batches(index, docs, cap) {
        let mut offsets = Vec::with_capacity(chunk.len() + 1);
        offsets.push(0);
        let (ids, _) = candidate_rows(index, chunk, rows, &mut offsets, 0);
        let ids = Tensor::from_slice(&ids, rows, device)?;
        let segments = Segments::new(&offsets, rows, device)?;
        let result = segments.centroid_totals(&scores, &ids)?;
        totals.extend_from_slice(&result.to_vec1::<f32>()?);
    }
    // Only invalid IDs can produce NaN here. Every reached candidate has
    // at least one unmasked token. A sum of finite maxima may overflow.
    if totals.iter().any(|s| s.is_nan()) {
        return Err(PlaidError::InvalidIndex(
            "centroid ID out of range".into(),
        ));
    }
    crate::error::check_finite(&totals, "centroid interaction score")?;
    Ok(totals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        codec::ResidualCodec,
        index::{IndexParams, InvertedFile},
        search::{
            approx_centroid_interaction_score,
            shortlist_by_approx_score,
            top_indices,
        },
    };

    fn fixture(count: usize, centers: usize) -> Index {
        let mut index = Index {
            params: IndexParams {
                dim: 1,
                nbits: 1,
                k_centroids: centers,
                max_kmeans_iters: 1,
            },
            codec: ResidualCodec {
                dim: 1,
                nbits: 1,
                centroids: vec![1.; centers],
                bucket_cutoffs: vec![0.],
                bucket_weights: vec![-0.5, 0.5],
            },
            doc_ids: (1..=count as u64).rev().collect(),
            doc_centroid_ids: Vec::new(),
            doc_residual_bytes: Vec::new(),
            doc_offsets: vec![0],
            ivf: InvertedFile {
                lists: vec![vec![]; centers],
            },
        };
        for i in 0..count {
            // Center 0 is always visible. Exercise duplicate IDs and uneven tails.
            index.doc_centroid_ids.push(0);
            for n in 0..(i * 71 % 257) {
                index
                    .doc_centroid_ids
                    .push(((i * 19 + n * 23) % centers) as u32);
            }
            index.doc_offsets.push(index.doc_centroid_ids.len());
        }
        index
            .doc_residual_bytes
            .resize(index.doc_centroid_ids.len(), 0);
        index
    }

    fn reference(
        docs: &[usize],
        index: &Index,
        qc: &[f32],
        nq: usize,
        mask: Option<&[bool]>,
    ) -> Vec<f32> {
        let mut best = vec![0.; nq];
        docs.iter()
            .map(|&doc| {
                approx_centroid_interaction_score(
                    index.doc_centroid_ids(doc),
                    qc,
                    &mut best,
                    mask,
                )
            })
            .collect()
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn matches_host_bits_across_masks_warps_views_and_batches() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let index = fixture(41, 17);
        let skip: Vec<bool> = (0..17).map(|i| i % 3 == 1).collect();
        let contiguous = (3..36).collect::<Vec<_>>();
        let gathered = [22, 14, 0, 34, 12, 14, 13, 36];
        for nq in [1, 2, 7, 8, 17, 31, 32, 33, 48, 63, 64, 65, 127, 257] {
            let mut qc: Vec<f32> = (0..17 * nq)
                .map(|i| (i * 37 % 197) as f32 / 31. - 5.)
                .collect();
            for (q, v) in qc[..nq].iter_mut().enumerate() {
                *v = [1e20, -1e20, 1., -0., 0., f32::from_bits(1), -3.][q % 7];
            }
            for docs in [&contiguous[..], &gathered[..]] {
                for mask in [None, Some(skip.as_slice())] {
                    let expected = reference(docs, &index, &qc, nq, mask);
                    for cap in [256, MAX_ROWS] {
                        let actual =
                            score(docs, &index, &qc, nq, mask, cap, &device)?;
                        assert_eq!(
                            actual
                                .iter()
                                .map(|s| s.to_bits())
                                .collect::<Vec<_>>(),
                            expected
                                .iter()
                                .map(|s| s.to_bits())
                                .collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn production_dispatch_selects_the_same_prefix_on_ties() -> Result<()> {
        assert!(default_device().is_cuda());
        let index = fixture(789, 31);
        let mut docs = (0..789).collect::<Vec<_>>();
        docs.rotate_left(14);
        let skip: Vec<bool> = (0..31).map(|i| i % 2 == 1).collect();
        for nq in [8, 19, 32, 48, 65] {
            let qc: Vec<f32> = (0..31 * nq)
                .map(|i| ((i * 73) % 103) as f32 / 71. - 1.)
                .collect();
            for mask in [None, Some(skip.as_slice())] {
                let expected = reference(&docs, &index, &qc, nq, mask);
                assert!(
                    score_if_large(&docs[..100], &index, &qc, nq, mask)?
                        .is_none()
                );
                let actual =
                    score_if_large(&docs, &index, &qc, nq, mask)?.unwrap();
                assert_eq!(
                    actual.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|s| s.to_bits()).collect::<Vec<_>>()
                );
                let pairs =
                    docs.iter().copied().zip(expected).collect::<Vec<_>>();
                for limit in [0, 1, 64, 256] {
                    assert_eq!(
                        shortlist_by_approx_score(
                            docs.clone(),
                            &index,
                            &qc,
                            nq,
                            mask,
                            limit
                        )?,
                        top_indices(pairs.clone(), limit)
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn rejects_bad_ids_masks_nonfinite_values_and_overflow() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut index = fixture(8, 3);
        for v in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
        ] {
            let mut qc = [v; 6];
            if !v.is_finite() {
                qc[0..2].fill(1.);
            }
            assert!(matches!(
                score(
                    &[0, 1],
                    &index,
                    &qc,
                    2,
                    Some(&[false, true, true]),
                    MAX_ROWS,
                    &device
                ),
                Err(PlaidError::NonFinite(_))
            ));
        }
        for mask in [&[true; 3][..], &[false; 2]] {
            assert!(
                score(
                    &[0, 1],
                    &index,
                    &[1.; 6],
                    2,
                    Some(mask),
                    MAX_ROWS,
                    &device
                )
                .is_err()
            );
        }
        index.doc_centroid_ids[2] = u32::MAX;
        assert!(matches!(
            score(&[0, 1], &index, &[1.; 6], 2, None, MAX_ROWS, &device),
            Err(PlaidError::InvalidIndex(_))
        ));
        Ok(())
    }
}
