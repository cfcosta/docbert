//! Gather centroids and write packed residuals without intermediate matrices.
use candle_core::{
    CpuStorage,
    CudaStorage,
    CustomOp3,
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

#[cfg(test)]
thread_local! {
    static DISPATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) struct Pack {
    pub cutoffs: Tensor,
    pub bits: u32,
}

impl CustomOp3 for Pack {
    fn name(&self) -> &'static str {
        "docbert_pack_residuals"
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
        candle_core::bail!("CUDA packing requires CUDA storage")
    }

    fn cuda_fwd(
        &self,
        tokens: &CudaStorage,
        tl: &Layout,
        centers: &CudaStorage,
        cl: &Layout,
        ids: &CudaStorage,
        il: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (storage, bl) = self.cutoffs.storage_and_layout();
        let Storage::Cuda(bounds) = &*storage else {
            candle_core::bail!("CUDA packing requires device cutoffs")
        };
        let device = tokens.device();
        let (rows, dim) = tl.shape().dims2()?;
        let (k, width) = cl.shape().dims2()?;
        if !matches!(self.bits, 1 | 2 | 4 | 8)
            || rows == 0
            || dim == 0
            || k == 0
            || k > u32::MAX as usize
            || dim != width
            || tl.shape().elem_count() > u32::MAX as usize
            || il.dims() != [rows]
            || bl.dims() != [(1usize << self.bits) - 1]
            || [tl, cl, il, bl].iter().any(|l| !l.is_contiguous())
            || [centers, ids, bounds]
                .iter()
                .any(|s| s.device().id() != device.id())
        {
            candle_core::bail!("unsupported CUDA residual packing layout")
        }
        let (
            CudaStorageSlice::F32(tokens),
            CudaStorageSlice::F32(centers),
            CudaStorageSlice::U32(ids),
            CudaStorageSlice::F32(bounds),
        ) = (&tokens.slice, &centers.slice, &ids.slice, &bounds.slice)
        else {
            candle_core::bail!(
                "CUDA packing requires F32 data and U32 assignments"
            )
        };
        let stride = dim.div_ceil(8 / self.bits as usize);
        let count = rows * stride;
        let func = device.get_or_load_custom_func(
            "pack_residuals_f32",
            "docbert_pack_residuals",
            include_str!(concat!(env!("OUT_DIR"), "/pack.ptx")),
        )?;
        let tokens =
            tokens.slice(tl.start_offset()..tl.start_offset() + rows * dim);
        let centers =
            centers.slice(cl.start_offset()..cl.start_offset() + k * dim);
        let ids = ids.slice(il.start_offset()..il.start_offset() + rows);
        let bounds = bounds.slice(
            bl.start_offset()..bl.start_offset() + bl.shape().elem_count(),
        );
        // All threads with an in-range byte initialize that byte, including
        // partial final bytes. The device checks the centroid ID before use.
        let mut output = unsafe { device.alloc::<u8>(count)? };
        let (n, d, pitch, k) =
            (count as u32, dim as u32, stride as u32, k as u32);
        let mut launch = func.builder();
        launch
            .arg(&tokens)
            .arg(&centers)
            .arg(&ids)
            .arg(&bounds)
            .arg(&mut output)
            .arg(&n)
            .arg(&d)
            .arg(&pitch)
            .arg(&k)
            .arg(&self.bits);
        // Row and byte offsets fit u32. The centroid table uses size_t.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (n.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        #[cfg(test)]
        DISPATCHES.set(DISPATCHES.get() + 1);
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::U8(output),
                device: device.clone(),
            },
            Shape::from((rows, stride)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, WithDType};

    use super::*;
    use crate::codec::{ResidualCodec, bucket_for_value, pack_codes};

    fn shifted<T: WithDType>(values: &[T], device: &Device) -> Result<Tensor> {
        let data = [values[..1].to_vec(), values.to_vec()].concat();
        Tensor::from_slice(&data, data.len(), device)?.narrow(
            0,
            1,
            values.len(),
        )
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn pack_matches_scalar_and_candle_at_every_cutoff() -> crate::Result<()> {
        let device = Device::new_cuda(0)?;
        for nbits in [1, 2, 4, 8] {
            let levels = 1usize << nbits;
            let slots = 8 / nbits as usize;
            let shifts = Tensor::from_vec(
                (0..slots)
                    .map(|i| 1u32 << (i as u32 * nbits))
                    .collect::<Vec<_>>(),
                (1, 1, slots),
                &device,
            )?;
            for dim in [1, 7, 13, 64, 128, 129, 1536] {
                let mut cutoffs = (1..levels)
                    .map(|i| (i as f32 - (levels / 2) as f32) / 256.)
                    .collect::<Vec<_>>();
                if dim % 2 == 1 {
                    for pair in cutoffs.as_chunks_mut::<2>().0 {
                        pair[1] = pair[0];
                    }
                }
                let mut values = vec![
                    0.,
                    -0.,
                    f32::MIN,
                    f32::MAX,
                    0f32.next_up(),
                    0f32.next_down(),
                ];
                for &c in &cutoffs {
                    values.extend([c.next_down(), c, c.next_up()]);
                }
                let rows = values.len().div_ceil(dim) + 5;
                let codec = ResidualCodec {
                    nbits,
                    dim,
                    centroids: [
                        vec![0.; dim],
                        vec![0.25; dim],
                        vec![-0.125; dim],
                    ]
                    .concat(),
                    bucket_cutoffs: cutoffs,
                    bucket_weights: vec![0.; levels],
                };
                codec.validate()?;
                let points = values
                    .iter()
                    .copied()
                    .cycle()
                    .take(rows * dim)
                    .collect::<Vec<_>>();
                // Exercise every boundary with exact zero subtraction,
                // then include both signs of nonzero centroid values.
                let ids = (0..rows)
                    .map(|row| {
                        if row * dim < values.len() {
                            0
                        } else {
                            1 + (row % 2) as u32
                        }
                    })
                    .collect::<Vec<_>>();
                let mut expected = Vec::new();
                for (row, &id) in points.chunks_exact(dim).zip(&ids) {
                    let center = &codec.centroids[id as usize * dim..][..dim];
                    let codes = row
                        .iter()
                        .zip(center)
                        .map(|(&v, &c)| {
                            bucket_for_value(v - c, &codec.bucket_cutoffs)
                        })
                        .collect::<Vec<_>>();
                    expected.extend(pack_codes(&codes, nbits));
                }
                let tokens = shifted(&points, &device)?.reshape((rows, dim))?;
                let centroids =
                    shifted(&codec.centroids, &device)?.reshape((3, dim))?;
                let assignments = shifted(&ids, &device)?;
                let pack = Pack {
                    cutoffs: shifted(&codec.bucket_cutoffs, &device)?,
                    bits: nbits,
                };
                let reference = codec.pack_with_candle(
                    &tokens,
                    &assignments,
                    &centroids,
                    &pack.cutoffs,
                    &shifts,
                )?;
                assert_eq!(
                    reference.flatten_all()?.to_vec1::<u8>()?,
                    expected,
                    "Candle at dim={dim} bits={nbits}"
                );
                DISPATCHES.set(0);
                let result =
                    tokens.apply_op3_no_bwd(&centroids, &assignments, &pack)?;
                assert_eq!(DISPATCHES.get(), 1);
                assert_eq!(result.dims(), [rows, codec.packed_bytes()]);
                assert_eq!(
                    result.flatten_all()?.to_vec1::<u8>()?,
                    expected,
                    "CUDA at dim={dim} bits={nbits}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn pack_checks_layout_and_device_indices() -> crate::Result<()> {
        let device = Device::new_cuda(0)?;
        let codec = ResidualCodec {
            nbits: 2,
            dim: 7,
            centroids: vec![0.; 7],
            bucket_cutoffs: vec![-0.5, 0., 0.5],
            bucket_weights: vec![-0.75, -0.25, 0.25, 0.75],
        };
        let host = (0..35).map(|i| (i as f32 - 17.) / 16.).collect::<Vec<_>>();
        let tokens = Tensor::from_slice(&host, (5, 7), &device)?;
        let strided = tokens.t()?.contiguous()?.t()?;
        assert!(!strided.is_contiguous());
        DISPATCHES.set(0);
        let (ids, packed) =
            codec.batch_encode_tokens_on_tensor(&strided, &host)?;
        assert_eq!(DISPATCHES.get(), 1);
        assert_eq!(ids, [0; 5]);
        let expected = host
            .as_chunks::<7>()
            .0
            .iter()
            .flat_map(|row| codec.encode_vector(row).unwrap().codes)
            .collect::<Vec<_>>();
        assert_eq!(packed, expected);
        let centroids = Tensor::from_slice(&codec.centroids, (1, 7), &device)?;
        let assignments =
            Tensor::from_slice(&[0u32, 1, u32::MAX, 0, 0], 5, &device)?;
        let mut op = Pack {
            cutoffs: shifted(&codec.bucket_cutoffs, &device)?,
            bits: 2,
        };
        assert!(
            strided
                .apply_op3_no_bwd(&centroids, &assignments, &op)
                .is_err()
        );
        assert!(
            tokens
                .apply_op3_no_bwd(
                    &centroids,
                    &assignments.narrow(0, 0, 4)?,
                    &op
                )
                .is_err()
        );
        let mut safe = packed;
        safe[2..6].fill(0);
        let actual = tokens.apply_op3_no_bwd(&centroids, &assignments, &op)?;
        assert_eq!(actual.flatten_all()?.to_vec1::<u8>()?, safe);
        for bits in [0, 1, 3, 8, 32] {
            op.bits = bits;
            assert!(
                tokens
                    .apply_op3_no_bwd(&centroids, &assignments, &op)
                    .is_err()
            );
        }
        Ok(())
    }
}
