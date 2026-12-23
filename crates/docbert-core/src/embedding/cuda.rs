//! Transfer only the vectors and dot products consumed by Ward pooling.
//! The original padded matmul runs first, with unchanged shape and dtype.

use candle_core::{
    DType,
    Storage,
    Tensor,
    cuda_backend::{
        WrapErr,
        cudarc::driver::{DriverError, LaunchConfig, PushKernelArg, sys},
    },
};

use super::PoolInputs;
use crate::error::{Error, Result};

/// Keep the dense transfer for layouts the kernel cannot address or
/// when CUDA cannot reserve a temporary buffer. Never suppress an invalid
/// length, a failed launch, or a non-finite value.
pub(super) fn pack(
    vectors: &Tensor,
    dots: &Tensor,
    lengths: &[u32],
) -> Result<Option<PoolInputs>> {
    let (batch, width, dim) = vectors.dims3()?;
    if dots.dims() != [batch, width, width]
        || lengths.len() != batch
        || lengths.iter().any(|&n| n as usize > width)
    {
        return Err(Error::Config("invalid pooling dimensions".into()));
    }
    if [batch, width, dim]
        .iter()
        .any(|&v| v == 0 || v > u16::MAX as usize)
        || vectors.elem_count() > u32::MAX as usize
        || dots.elem_count() > u32::MAX as usize
        || !vectors.is_contiguous()
        || !dots.is_contiguous()
        || !vectors.device().same_device(dots.device())
        || vectors.dtype() != DType::F32
        || dots.dtype() != DType::F32
    {
        return Ok(None);
    }

    let mut offsets = Vec::with_capacity(batch + 1);
    let mut plan = Vec::with_capacity(batch * 2);
    let mut count = 0usize;
    for &n in lengths {
        offsets.push(count);
        plan.extend([n, count as u32]);
        let n = n as usize;
        let pairs = n * n.saturating_sub(1) / 2;
        let Some(next) = count
            .checked_add(n * dim)
            .and_then(|v| v.checked_add(pairs))
            .filter(|&v| v < u32::MAX as usize)
        else {
            return Ok(None);
        };
        count = next;
    }
    offsets.push(count);

    let (vs, vl) = vectors.storage_and_layout();
    let (ds, dl) = dots.storage_and_layout();
    let (Storage::Cuda(v), Storage::Cuda(d)) = (&*vs, &*ds) else {
        return Ok(None);
    };
    let device = &v.device;
    let vecs = v
        .as_cuda_slice::<f32>()?
        .slice(vl.start_offset()..vl.start_offset() + vectors.elem_count());
    let sims = d
        .as_cuda_slice::<f32>()?
        .slice(dl.start_offset()..dl.start_offset() + dots.elem_count());
    let func = device.get_or_load_custom_func(
        "pack_pool_inputs",
        "docbert_pack_pool_inputs",
        include_str!(concat!(env!("OUT_DIR"), "/pack.ptx")),
    )?;
    let stream = device.cuda_stream();
    let metadata = match stream.clone_htod(&plan) {
        Err(DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)) => {
            return Ok(None);
        }
        result => result.w()?,
    };
    // The final float is a zero-initialized error flag, set atomically
    // by any thread that encounters a NaN or an infinity.
    let mut output = match stream.alloc_zeros::<f32>(count + 1) {
        Err(DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)) => {
            return Ok(None);
        }
        result => result.w()?,
    };
    let (w, d, size) = (width as u32, dim as u32, count as u32);
    let mut launch = func.builder();
    launch
        .arg(&vecs)
        .arg(&sims)
        .arg(&metadata)
        .arg(&mut output)
        .arg(&w)
        .arg(&d)
        .arg(&size);
    // SAFETY: Each block reads one in-range row in the contiguous
    // slices. The checked host plan assigns disjoint output ranges,
    // followed by a single shared flag. All element indices fit u32.
    unsafe {
        launch.launch(LaunchConfig {
            grid_dim: (w, batch as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .w()?;
    let mut values = device.clone_dtoh(&output)?;
    stream.synchronize().w()?;
    if values.pop() != Some(0.) {
        return Err(Error::NonFiniteEmbedding);
    }
    tracing::debug!(
        documents = batch,
        dense = vectors.elem_count() + dots.elem_count(),
        packed = count,
        "CUDA packed pooling inputs"
    );
    Ok(Some(PoolInputs::Packed { values, offsets }))
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;
    use crate::embedding::{EncodedBatch, pool_batch, transfer_pool_inputs};

    fn shifted(
        values: &[f32],
        shape: (usize, usize, usize),
        device: &Device,
    ) -> Tensor {
        // Poison both ends. Inputs can be contiguous views with a nonzero
        // storage offset. Neither guard belongs to the finite-value check.
        let mut data = vec![f32::NAN];
        data.extend_from_slice(values);
        data.push(f32::NEG_INFINITY);
        Tensor::from_vec(data, values.len() + 2, device)
            .unwrap()
            .narrow(0, 1, values.len())
            .unwrap()
            .reshape(shape)
            .unwrap()
    }

    fn pattern(count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| match i % 257 {
                0 => -0.0,
                1 => f32::from_bits(1),
                _ => ((i * 37 % 1009) as f32 - 504.) / 503.,
            })
            .collect()
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA"]
    fn compact_transfer_matches_dense_bits_and_ward_order() -> Result<()> {
        let device = Device::new_cuda(0)?;
        for (width, dim, lengths) in [
            (1, 1, vec![0, 0]),
            (1, 3, vec![1]),
            (7, 131, vec![5, 0, 7, 3, 1, 6, 2, 4]),
            (129, 1, vec![129, 128, 127, 0]),
            (300, 128, vec![300, 209, 0, 29, 193, 5, 1, 2]),
            (513, 257, vec![511, 41, 513]),
        ] {
            let batch = lengths.len();
            let vectors = pattern(batch * width * dim);
            // Deliberately asymmetric. Copying the lower triangle or
            // selecting padded columns must fail even with matching means.
            let dots = pattern(batch * width * width);
            let x = shifted(&vectors, (batch, width, dim), &device);
            let y = shifted(&dots, (batch, width, width), &device);
            let packed = transfer_pool_inputs(&x, &y, &lengths, width)?;
            let PoolInputs::Packed { values, offsets } = &packed else {
                panic!("packing did not run for {width}x{dim}");
            };
            let mut expected = Vec::new();
            for (i, &len) in lengths.iter().enumerate() {
                let n = len as usize;
                let start = i * width * dim;
                assert_eq!(offsets[i], expected.len());
                expected.extend_from_slice(&vectors[start..start + n * dim]);
                for r in 0..n {
                    let row = (i * width + r) * width;
                    expected.extend_from_slice(&dots[row + r + 1..row + n]);
                }
            }
            assert_eq!(offsets[batch], expected.len());
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(values),
                bytemuck::cast_slice::<_, u32>(&expected)
            );

            let pool = |data| {
                pool_batch(EncodedBatch {
                    doc_ids: (0..batch as u64).collect(),
                    lengths: lengths.clone(),
                    dimension: dim,
                    data,
                })
            };
            let want = pool(PoolInputs::Padded {
                embeddings: vectors,
                dots,
                stride: width,
            })?;
            let got = pool(packed)?;
            assert_eq!(got.len(), want.len());
            for (
                (i, rows, d, actual),
                (j, expected_rows, expected_dim, expected),
            ) in got.iter().zip(&want)
            {
                assert_eq!((i, rows, d), (j, expected_rows, expected_dim));
                assert_eq!(
                    bytemuck::cast_slice::<_, u32>(actual),
                    bytemuck::cast_slice::<_, u32>(expected)
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA"]
    fn rejects_nonfinite_values_even_in_discarded_regions() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let shape = (2, 3, 3);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for i in 0..36 {
                let mut values = [0.0f32; 36];
                values[i] = bad;
                let x = shifted(&values[..18], shape, &device);
                let y = shifted(&values[18..], shape, &device);
                assert!(
                    matches!(
                        transfer_pool_inputs(&x, &y, &[0, 2], 3),
                        Err(Error::NonFiniteEmbedding)
                    ),
                    "missed {bad} at {i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA"]
    fn invalid_lengths_fail_and_noncontiguous_inputs_fall_back() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let x = shifted(&pattern(18), (2, 3, 3), &device);
        let y = x.transpose(1, 2)?;
        assert!(pack(&x, &x, &[4, 2]).is_err());
        assert!(pack(&x, &x, &[1]).is_err());
        assert!(pack(&x, &x.narrow(0, 0, 1)?, &[3, 2]).is_err());
        for (a, b) in [(&x, &y), (&y, &x)] {
            let data = transfer_pool_inputs(a, b, &[3, 2], 3)?;
            let PoolInputs::Padded {
                embeddings, dots, ..
            } = data
            else {
                panic!("expected dense transfer");
            };
            assert_eq!(embeddings, a.flatten_all()?.to_vec1::<f32>()?);
            assert_eq!(dots, b.flatten_all()?.to_vec1::<f32>()?);
        }
        Ok(())
    }
}
