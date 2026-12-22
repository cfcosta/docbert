//! Scalar checks for the exact operations on either side of PLAID pruning.
use super::*;
use crate::{
    codec::ResidualCodec,
    index::{IndexParams, build_inverted_file_from_flat},
    kmeans::{assign_as_tensor, update_centroids},
};

#[test]
fn tensor_pipeline_matches_scalar_reference() -> Result<()> {
    check_pipeline(default_device())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_pipeline_matches_scalar_reference() -> Result<()> {
    let device = default_device();
    assert!(device.is_cuda(), "PLAID fell back to the CPU");
    check_pipeline(device)
}

fn check_pipeline(device: &Device) -> Result<()> {
    let points =
        Tensor::from_slice(&[-3f32, 1., -1., 3., 8., 2.], (3, 2), device)?;
    let centers =
        Tensor::from_slice(&[-2f32, 2., 9., 0., 40., 9.], (3, 2), device)?;
    let ids = assign_as_tensor(&points, &centers)?;
    assert_eq!(ids.to_vec1::<u32>()?, [0, 0, 1]);
    let means = update_centroids(&points, &ids, &centers)?;
    // The empty cluster must keep its old center.
    assert_eq!(
        means.flatten_all()?.to_vec1::<f32>()?,
        [-2., 2., 8., 2., 40., 9.]
    );

    for nbits in [1, 2, 4, 8] {
        // Odd widths exercise padding in the final byte. Binary fractions
        // give exact cutoff ties, and the centers have a wide margin.
        for dim in [13, 128] {
            let levels = 1usize << nbits;
            let step = 0.25 / levels as f32;
            let codec = ResidualCodec {
                nbits,
                dim,
                centroids: [vec![0.75; dim], vec![-0.25; dim]].concat(),
                bucket_cutoffs: (1..levels)
                    .map(|i| i as f32 * step - 0.125)
                    .collect(),
                bucket_weights: (0..levels)
                    .map(|i| (i as f32 + 0.5) * step - 0.125)
                    .collect(),
            };
            let mut tokens = Vec::new();
            for row in 0..7 {
                let center = if row < 3 { 0.75 } else { -0.25 };
                for col in 0..dim {
                    tokens.push(
                        center
                            + ((row * dim + col) * 13 % levels) as f32 * step
                            - 0.125,
                    );
                }
            }
            let expected = tokens
                .chunks_exact(dim)
                .map(|v| codec.encode_vector(v))
                .collect::<Result<Vec<_>>>()?;
            let ids: Vec<_> = expected.iter().map(|v| v.centroid_id).collect();
            let bytes: Vec<_> = expected
                .iter()
                .flat_map(|v| v.codes.iter().copied())
                .collect();
            let tensor = Tensor::from_slice(&tokens, (7, dim), device)?;
            for (gpu_ids, gpu_bytes) in [
                codec.batch_encode_tokens_with_chunk_rows(&tokens, 3)?,
                codec.batch_encode_tokens_on_tensor(&tensor, &tokens)?,
            ] {
                assert_eq!(gpu_ids, ids);
                assert_eq!(gpu_bytes, bytes, "{nbits} bits, dim {dim}");
            }
            let offsets = [0, 3, 4, 7];
            let index = Index::from_encoded_docs(
                IndexParams {
                    dim,
                    nbits,
                    k_centroids: 2,
                    max_kmeans_iters: 1,
                },
                codec,
                vec![12, 13, 14],
                offsets
                    .windows(2)
                    .map(|w| expected[w[0]..w[1]].to_vec())
                    .collect(),
                build_inverted_file_from_flat(&ids, &offsets, 2),
            );
            let order = [2, 0, 1];
            let table = DecodeTable::new(&index.codec);
            let ctx = DecodeCtx {
                index: &index,
                candidate_idxs: &order,
                dim,
                total_tokens: 7,
                decode_table: &table,
                device,
            };
            let mut scalar_offsets = vec![0];
            let mut actual_offsets = vec![0];
            let rows =
                decode_on_cpu(&ctx, &mut scalar_offsets)?.to_vec2::<f32>()?;
            let actual = decode_with_candle(&ctx, &mut actual_offsets)?
                .to_vec2::<f32>()?;
            assert_eq!(scalar_offsets, [0, 3, 6, 7]);
            assert_eq!(actual_offsets, scalar_offsets);
            assert_eq!(actual.len(), 7);
            for (x, y) in actual.iter().flatten().zip(rows.iter().flatten()) {
                assert!(
                    (x - y).abs() < 1e-6,
                    "{nbits} bits, dim {dim}, {x} vs {y}"
                );
            }

            // Both query tokens score strictly below zero against docs
            // 1 and 2. Padding those docs before max would change the score.
            let query = [vec![0.125; dim], vec![0.25; dim]].concat();
            for cap in [2, usize::MAX] {
                let scores =
                    batch_maxsim_with_cap(&query, &order, &index, dim, cap)?;
                assert_eq!(scores.len(), order.len());
                for (i, (doc, score)) in scores.into_iter().enumerate() {
                    assert_eq!(order[i], doc);
                    let doc_rows =
                        &rows[scalar_offsets[i]..scalar_offsets[i + 1]];
                    let expected: f32 = query
                        .chunks_exact(dim)
                        .map(|q| {
                            doc_rows
                                .iter()
                                .map(|d| dot(q, d))
                                .fold(f32::NEG_INFINITY, f32::max)
                        })
                        .sum();
                    assert_eq!(expected < 0., doc != 0);
                    assert!(
                        (score - expected).abs() < 1e-5,
                        "{nbits} bits, dim {dim}, {score} vs {expected}"
                    );
                }
            }
        }
    }
    Ok(())
}
