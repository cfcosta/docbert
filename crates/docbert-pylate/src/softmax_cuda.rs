//! F32 eager attention over the same additive score mask as Candle.
use candle_core::{
    CpuStorage,
    CudaStorage,
    CustomOp2,
    DType,
    Layout,
    Result,
    Shape,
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

/// Only the exact contiguous `[B,H,Q,K]` and `[B,1,Q,K]` broadcast used by
/// ModernBERT has a specialized path. Keep the general Candle fallback.
fn supports(scores: &Layout, mask: &Layout) -> bool {
    let Ok((batch, _, queries, keys)) = scores.shape().dims4() else {
        return false;
    };
    keys <= 512
        && (1..=i32::MAX as usize).contains(&scores.shape().elem_count())
        && mask.shape().dims() == [batch, 1, queries, keys]
        && scores.is_contiguous()
        && mask.is_contiguous()
}

pub(crate) fn try_softmax(
    scores: &Tensor,
    mask: &Tensor,
    scale: f32,
) -> Result<Option<Tensor>> {
    if scores.device().is_cuda()
        && scores.device().same_device(mask.device())
        && scores.dtype() == DType::F32
        && mask.dtype() == DType::F32
        && supports(scores.layout(), mask.layout())
    {
        return scores.apply_op2_no_bwd(mask, &Softmax(scale)).map(Some);
    }
    Ok(None)
}

struct Softmax(f32);

impl CustomOp2 for Softmax {
    fn name(&self) -> &'static str {
        "docbert_scaled_masked_softmax"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("scaled masked softmax requires CUDA storage")
    }

    fn cuda_fwd(
        &self,
        scores: &CudaStorage,
        sl: &Layout,
        mask: &CudaStorage,
        ml: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let device = scores.device();
        if device.id() != mask.device().id() || !supports(sl, ml) {
            candle_core::bail!("unsupported CUDA attention mask layout")
        }
        let (CudaStorageSlice::F32(scores), CudaStorageSlice::F32(mask)) =
            (&scores.slice, &mask.slice)
        else {
            candle_core::bail!("scaled masked softmax requires F32 inputs")
        };
        let (_, heads, queries, keys) = sl.shape().dims4()?;
        let name = match keys {
            1..=64 => "scaled_softmax_2",
            65..=128 => "scaled_softmax_4",
            129..=256 => "scaled_softmax_8",
            _ => "scaled_softmax_16",
        };
        let function = device.get_or_load_custom_func(
            name,
            "docbert_scaled_masked_softmax",
            include_str!(concat!(env!("OUT_DIR"), "/scaled_softmax.ptx")),
        )?;
        let count = sl.shape().elem_count();
        let scores = scores.slice(sl.start_offset()..sl.start_offset() + count);
        let mask = mask.slice(
            ml.start_offset()..ml.start_offset() + ml.shape().elem_count(),
        );
        let (rows, heads, queries, keys) = (
            (count / keys) as u32,
            heads as u32,
            queries as u32,
            keys as u32,
        );
        // One warp per complete row. All threads of the extra warps in a
        // partial block return before any shuffles or memory accesses.
        let mut output = unsafe { device.alloc::<f32>(count)? };
        let mut launch = function.builder();
        launch
            .arg(&scores)
            .arg(&mask)
            .arg(&mut output)
            .arg(&self.0)
            .arg(&rows)
            .arg(&heads)
            .arg(&queries)
            .arg(&keys);
        // The inputs are bounded by i32::MAX elements. The selected kernel
        // writes all keys of each in-range row, including a ragged tail.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (rows.div_ceil(4), 1, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        #[cfg(test)]
        DISPATCHES.set(DISPATCHES.get() + 1);
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            sl.shape().clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    fn check(scores: &Tensor, mask: &Tensor, scale: f32) -> Result<()> {
        let reference = candle_nn::ops::softmax_last_dim(
            &(scores * f64::from(scale))?.broadcast_add(mask)?,
        )?;
        let before = DISPATCHES.get();
        let actual = try_softmax(scores, mask, scale)?.unwrap();
        assert_eq!(DISPATCHES.get(), before + 1);
        assert_eq!(actual.dims(), scores.dims());
        let expected = reference.flatten_all()?.to_vec1::<f32>()?;
        let found = actual.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(expected.len(), found.len());
        for (i, (a, b)) in expected.iter().zip(&found).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "shape {:?}, index {i}, scale {scale}, expected {a} got {b}",
                scores.dims()
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn every_width_preserves_masked_affine_and_softmax_bits() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut state = 122u32;
        // Three batches, three heads and five rows leave extra warps at
        // the tail. Each view has sentinel elements outside both ends.
        for width in 1..=512 {
            let shape = (3, 3, 5, width);
            let n = 45 * width;
            let mut data = vec![f32::NAN; n + 5];
            for (i, value) in data[2..n + 2].iter_mut().enumerate() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *value = match (i / width) % 5 {
                    0 => (state as i32) as f32 / 3e8,
                    1 => {
                        if i % 9 == 0 {
                            0.
                        } else {
                            -710.
                        }
                    }
                    2 => (state as i32) as f32 / 2e5,
                    3 => [-0., 0., f32::from_bits(1)][i % 3],
                    _ => (state as i32) as f32 / 1e8,
                };
            }
            let scores = Tensor::from_vec(data, n + 5, &device)?
                .narrow(0, 2, n)?
                .reshape(shape)?;
            let mut mask = vec![f32::NAN; width * 15 + 3];
            for (i, val) in mask[1..15 * width + 1].iter_mut().enumerate() {
                *val = match (i / width) % 5 {
                    0 => f32::MIN,
                    1 => -0.,
                    2 if i % width > width / 2 => f32::MIN,
                    3 => 0.,
                    _ => (i % 17) as f32 / -23.,
                };
            }
            let mask = Tensor::from_vec(mask, 15 * width + 3, &device)?
                .narrow(0, 1, width * 15)?
                .reshape((3, 1, 5, width))?;
            check(&scores, &mask, 0.125)?;
            check(&scores, &mask, 80f32.sqrt().recip())?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and cached GTE-ModernColBERT-v1"]
    fn all_layers_use_the_eager_kernel_for_f32_documents_and_queries()
    -> anyhow::Result<()> {
        let mut model: crate::ColBERT =
            crate::ColBERT::from("lightonai/GTE-ModernColBERT-v1")
                .with_device(Device::new_cuda(0)?)
                .with_dtype(DType::F32)
                .try_into()?;
        let docs =
            ["Short input.".to_owned(), "A longer document. ".repeat(72)];
        for query in [false, true] {
            let before = DISPATCHES.get();
            let rows = model.encode(&docs, query)?;
            assert_eq!(DISPATCHES.get() - before, 22);
            assert_eq!(rows.dim(0)?, docs.len());
            assert_eq!(rows.dim(2)?, 128);
            assert!(
                rows.flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .all(|x| x.is_finite())
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn keeps_the_general_path_for_unsupported_attention() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let scores = Tensor::zeros((3, 4, 7, 7), DType::F32, &device)?;
        let mask = Tensor::zeros((3, 1, 7, 7), DType::F32, &device)?;
        check(&scores, &mask, 0.125)?;
        let before = DISPATCHES.get();
        let zeros = |keys| Tensor::zeros((1, 1, 7, keys), DType::F32, &device);
        for (x, m) in [
            (scores.transpose(2, 3)?, mask.clone()),
            (scores.clone(), mask.transpose(2, 3)?),
            (scores.clone(), mask.to_dtype(DType::BF16)?),
            (scores.clone(), scores.clone()),
            (scores.clone(), mask.squeeze(1)?),
            (scores.clone(), zeros(7)?),
            (zeros(513)?, zeros(513)?),
            (zeros(0)?, zeros(0)?),
            (mask.to_device(&Device::Cpu)?, mask.to_device(&Device::Cpu)?),
        ] {
            assert!(try_softmax(&x, &m, 0.125)?.is_none());
        }
        for dtype in [DType::BF16, DType::F16] {
            assert!(
                try_softmax(
                    &scores.to_dtype(dtype)?,
                    &mask.to_dtype(dtype)?,
                    0.125
                )?
                .is_none()
            );
        }
        assert_eq!(DISPATCHES.get(), before);
        Ok(())
    }
}
