//! Reuse a centroid table and a byte lookup table across search chunks.
use std::borrow::Cow;

use candle_core::{
    CpuStorage,
    CudaStorage,
    CustomOp3,
    Device,
    Layout,
    Result,
    Shape,
    Storage,
    Tensor,
    backend::BackendStorage,
    cuda_backend::{
        CudaStorageSlice,
        WrapErr,
        cudarc::driver::{LaunchConfig, PushKernelArg},
    },
};

use super::{DecodeCtx, DecodeTable, Index, l2_normalize_rows};

#[cfg(test)]
thread_local! {
    static DECODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) struct Decoder {
    centers: Tensor,
    weights: Tensor,
}

impl Decoder {
    pub fn new(
        index: &Index,
        table: &DecodeTable,
        device: &Device,
    ) -> Result<Self> {
        let codec = &index.codec;
        Ok(Self {
            centers: Tensor::from_slice(
                &codec.centroids,
                (codec.num_centroids(), codec.dim),
                device,
            )?,
            weights: Tensor::from_slice(
                table.weights_flat(),
                (256, table.codes_per_byte()),
                device,
            )?,
        })
    }

    pub fn decode(
        &self,
        ctx: &DecodeCtx<'_>,
        offsets: &mut Vec<usize>,
    ) -> crate::Result<Tensor> {
        let index = ctx.index;
        let rows = ctx.total_tokens;
        let stride = index.codec.packed_bytes();
        let docs = ctx.candidate_idxs;
        let (ids, bytes) = candidate_rows(index, docs, rows, offsets, stride);
        if ids
            .iter()
            .any(|&i| i as usize >= index.codec.num_centroids())
        {
            return Err(crate::PlaidError::InvalidIndex(
                "centroid ID out of range".into(),
            ));
        }
        let ids = Tensor::from_slice(&ids, rows, ctx.device)?;
        let bytes = Tensor::from_slice(&bytes, (rows, stride), ctx.device)?;
        let decoded = self.centers.apply_op3_no_bwd(&ids, &bytes, self)?;
        l2_normalize_rows(&decoded)
    }
}

/// A stride of zero requests just the centroid IDs for shortlisting.
pub(super) fn candidate_rows<'a>(
    index: &'a Index,
    docs: &[usize],
    rows: usize,
    offsets: &mut Vec<usize>,
    stride: usize,
) -> (Cow<'a, [u32]>, Cow<'a, [u8]>) {
    // Exhaustive and consecutive candidates already occupy one
    // contiguous run. Only gather scattered IDs in shortlist order.
    if !docs.is_empty() && docs.windows(2).all(|w| w[1] == w[0] + 1) {
        let start = index.doc_offsets[docs[0]];
        let end = index.doc_offsets[docs[docs.len() - 1] + 1];
        offsets.extend(docs.iter().map(|&i| index.doc_offsets[i + 1] - start));
        (
            Cow::Borrowed(&index.doc_centroid_ids[start..end]),
            Cow::Borrowed(
                &index.doc_residual_bytes[start * stride..end * stride],
            ),
        )
    } else {
        let mut ids = Vec::with_capacity(rows);
        let mut bytes = Vec::with_capacity(rows * stride);
        for &i in docs {
            ids.extend_from_slice(index.doc_centroid_ids(i));
            if stride != 0 {
                bytes.extend_from_slice(index.doc_residual_bytes(i));
            }
            offsets.push(ids.len());
        }
        (Cow::Owned(ids), Cow::Owned(bytes))
    }
}

impl CustomOp3 for Decoder {
    fn name(&self) -> &'static str {
        "docbert_decode_residuals"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("CUDA decode requires CUDA storage")
    }

    fn cuda_fwd(
        &self,
        centers: &CudaStorage,
        cl: &Layout,
        ids: &CudaStorage,
        il: &Layout,
        bytes: &CudaStorage,
        bl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (storage, wl) = self.weights.storage_and_layout();
        let Storage::Cuda(weights) = &*storage else {
            candle_core::bail!("expected CUDA weights")
        };
        let device = centers.device();
        let (k, dim) = cl.shape().dims2()?;
        let (rows, stride) = bl.shape().dims2()?;
        let (entries, slots) = wl.shape().dims2()?;
        if k == 0
            || k > u32::MAX as usize
            || dim == 0
            || rows == 0
            || rows > u32::MAX as usize / dim
            || il.dims() != [rows]
            || entries != 256
            || !matches!(slots, 1 | 2 | 4 | 8)
            || stride != dim.div_ceil(slots)
            || [cl, il, bl, wl].iter().any(|l| !l.is_contiguous())
            || [ids, bytes, weights]
                .iter()
                .any(|s| s.device().id() != device.id())
        {
            candle_core::bail!("unsupported CUDA residual decode layout")
        }
        let (
            CudaStorageSlice::F32(centers),
            CudaStorageSlice::U32(ids),
            CudaStorageSlice::U8(bytes),
            CudaStorageSlice::F32(weights),
        ) = (&centers.slice, &ids.slice, &bytes.slice, &weights.slice)
        else {
            candle_core::bail!(
                "expected F32 centers and weights, U32 IDs and U8 codes"
            )
        };
        let func = device.get_or_load_custom_func(
            "decode_residuals_f32",
            "docbert_decode_residuals",
            include_str!(concat!(env!("OUT_DIR"), "/decode.ptx")),
        )?;
        let centers =
            centers.slice(cl.start_offset()..cl.start_offset() + k * dim);
        let ids = ids.slice(il.start_offset()..il.start_offset() + rows);
        let bytes =
            bytes.slice(bl.start_offset()..bl.start_offset() + rows * stride);
        let weights =
            weights.slice(wl.start_offset()..wl.start_offset() + 256 * slots);
        let count = rows * dim;
        // The kernel always writes one value per output channel.
        let mut out = unsafe { device.alloc::<f32>(count)? };
        let (n, d, pitch, slots, k) = (
            count as u32,
            dim as u32,
            stride as u32,
            slots as u32,
            k as u32,
        );
        let mut launch = func.builder();
        launch
            .arg(&centers)
            .arg(&ids)
            .arg(&bytes)
            .arg(&weights)
            .arg(&mut out)
            .arg(&n)
            .arg(&d)
            .arg(&pitch)
            .arg(&slots)
            .arg(&k);
        // Layout checks bound the packed byte and LUT indices. The
        // device verifies the centroid ID before addressing its row.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (n.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        #[cfg(test)]
        DECODES.set(DECODES.get() + 1);
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::F32(out),
                device: device.clone(),
            },
            Shape::from((rows, dim)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        codec::ResidualCodec,
        index::{IndexParams, InvertedFile},
        search::decode_with_candle,
    };

    #[test]
    #[ignore = "requires CUDA"]
    fn decoder_matches_candle_for_every_byte_and_document_order()
    -> crate::Result<()> {
        let device = Device::new_cuda(0)?;
        for nbits in [1, 2, 4, 8] {
            for dim in [1, 7, 13, 64, 128, 129, 1536] {
                let levels = 1usize << nbits;
                let codec = ResidualCodec {
                    dim,
                    nbits,
                    centroids: (0..dim * 3)
                        .map(|i| ((i * 31 % 19) as f32 - 9.) / 17.)
                        .collect(),
                    bucket_cutoffs: (1..levels)
                        .map(|i| i as f32 / levels as f32 - 0.5)
                        .collect(),
                    bucket_weights: (0..levels)
                        .map(|i| (i as f32 + 0.5) / levels as f32 - 0.5)
                        .collect(),
                };
                let count = 267;
                let mut index = Index {
                    params: IndexParams {
                        dim,
                        nbits,
                        k_centroids: 3,
                        max_kmeans_iters: 1,
                    },
                    doc_ids: vec![0, 1, 2, 3],
                    doc_offsets: vec![0, 7, 7, 261, count],
                    doc_centroid_ids: (0..count)
                        .map(|i| (i % 3) as u32)
                        .collect(),
                    // Include every byte (especially 255) and leave the
                    // high unused slots of partial bytes deliberately dirty.
                    doc_residual_bytes: (0..count * codec.packed_bytes())
                        .map(|i| (i * 37 + 255) as u8)
                        .collect(),
                    ivf: InvertedFile::default(),
                    codec,
                };
                let table = DecodeTable::new(&index.codec);
                let decoder = Decoder::new(&index, &table, &device)?;
                for docs in [&[0, 1, 2, 3][..], &[1, 2, 3], &[3, 0, 2, 0]] {
                    let total_tokens =
                        docs.iter().map(|&i| index.doc_token_count(i)).sum();
                    let ctx = DecodeCtx {
                        index: &index,
                        candidate_idxs: docs,
                        dim,
                        total_tokens,
                        decode_table: &table,
                        device: &device,
                    };
                    let mut reference_offsets = vec![0];
                    let reference =
                        decode_with_candle(&ctx, &mut reference_offsets)?;
                    let mut offsets = vec![0];
                    DECODES.set(0);
                    let actual = decoder.decode(&ctx, &mut offsets)?;
                    assert_eq!(DECODES.get(), 1);
                    assert_eq!(offsets, reference_offsets);
                    let bits = |x: Tensor| -> Result<Vec<u32>> {
                        let values = x.flatten_all()?.to_vec1::<f32>()?;
                        assert!(values.iter().all(|v| v.is_finite()));
                        Ok(values.into_iter().map(f32::to_bits).collect())
                    };
                    assert_eq!(
                        bits(actual)?,
                        bits(reference)?,
                        "dim={dim} bits={nbits}"
                    );
                }
                index.doc_centroid_ids[0] = u32::MAX;
                let ctx = DecodeCtx {
                    index: &index,
                    candidate_idxs: &[0],
                    dim,
                    total_tokens: 7,
                    decode_table: &table,
                    device: &device,
                };
                assert!(matches!(
                    decoder.decode(&ctx, &mut vec![0]),
                    Err(crate::PlaidError::InvalidIndex(_))
                ));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn decoder_respects_storage_offsets_and_invalid_ids() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let weights = Tensor::from_vec(
            (0..257).map(|x| x as f32 - 1.).collect::<Vec<_>>(),
            (257, 1),
            &device,
        )?
        .narrow(0, 1, 256)?;
        let centers = Tensor::from_slice(
            &[42f32, 1., 2., 3., -1., -2., -3.],
            7,
            &device,
        )?
        .narrow(0, 1, 6)?
        .reshape((2, 3))?;
        let decoder = Decoder { centers, weights };
        let ids = Tensor::from_slice(&[3u32, 0, 1, 2], 4, &device)?
            .narrow(0, 1, 3)?;
        let bytes = Tensor::from_slice(
            &[0u8, 255, 254, 253, 2, 3, 4, 1, 2, 3],
            10,
            &device,
        )?
        .narrow(0, 1, 9)?
        .reshape((3, 3))?;
        let run =
            |b: &Tensor| decoder.centers.apply_op3_no_bwd(&ids, b, &decoder);
        let rows = run(&bytes)?.to_vec2::<f32>()?;
        assert_eq!(rows[0], [256., 256., 256.]);
        assert_eq!(rows[1], [1., 1., 1.]);
        assert!(rows[2].iter().all(|x| x.is_nan()));
        assert!(run(&bytes.t()?).is_err());
        assert!(run(&bytes.narrow(0, 0, 2)?).is_err());
        Ok(())
    }
}
