//! Segmented MaxSim over an unpadded [token, query] F32 matrix.
use candle_core::{
    CpuStorage,
    CudaStorage,
    CustomOp2,
    CustomOp3,
    Device,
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

pub(super) fn reduce(
    scores: &Tensor,
    offsets: &[usize],
) -> crate::Result<Vec<f32>> {
    let (rows, nq) = scores.dims2()?;
    if rows == 0
        || nq == 0
        || nq > i32::MAX as usize
        || scores.elem_count() > u32::MAX as usize
    {
        check_offsets(offsets, rows)?;
        return super::reduce_on_host(scores, offsets);
    }
    let segments = Segments::new(offsets, rows, scores.device())?;
    read(&segments.totals(scores)?)
}

fn check_offsets(offsets: &[usize], rows: usize) -> crate::Result<()> {
    if offsets.len() < 2
        || offsets.len() > u32::MAX as usize
        || offsets.first() != Some(&0)
        || offsets.last() != Some(&rows)
        || !offsets.is_sorted()
    {
        return Err(crate::PlaidError::InvalidIndex(
            "invalid MaxSim offsets".into(),
        ));
    }
    Ok(())
}

/// Offsets can be kept on device when the same rows serve many queries.
pub(super) struct Segments {
    offsets: Tensor,
    rows: usize,
}

impl Segments {
    pub(super) fn new(
        offsets: &[usize],
        rows: usize,
        device: &Device,
    ) -> crate::Result<Self> {
        check_offsets(offsets, rows)?;
        if rows > u32::MAX as usize {
            return Err(crate::PlaidError::InvalidIndex(
                "too many rows in a CUDA segment".into(),
            ));
        }
        Ok(Self {
            offsets: Tensor::from_vec(
                offsets.iter().map(|&v| v as u32).collect::<Vec<_>>(),
                offsets.len(),
                device,
            )?,
            rows,
        })
    }

    pub(super) fn totals(&self, scores: &Tensor) -> crate::Result<Tensor> {
        if scores.dim(0)? != self.rows {
            return Err(crate::PlaidError::InvalidIndex(
                "MaxSim row count changed".into(),
            ));
        }
        Ok(scores.apply_op2_no_bwd(&self.offsets, &MaxSim)?)
    }

    /// One row of the score matrix per centroid, one ID per token.
    pub(super) fn centroid_totals(
        &self,
        scores: &Tensor,
        ids: &Tensor,
    ) -> crate::Result<Tensor> {
        if ids.dims1()? != self.rows {
            return Err(crate::PlaidError::InvalidIndex(
                "MaxSim centroid ID count changed".into(),
            ));
        }
        Ok(scores.apply_op3_no_bwd(&self.offsets, ids, &CentroidMaxSim)?)
    }
}

pub(super) fn read(totals: &Tensor) -> crate::Result<Vec<f32>> {
    let results = totals.to_vec1::<f32>()?;
    // NaN is the device signal for a nonfinite matrix entry. Summing
    // finite maxima in order can overflow to infinity but never to NaN.
    if results.iter().any(|s| s.is_nan()) {
        return Err(crate::PlaidError::NonFinite("MaxSim similarities"));
    }
    crate::error::check_finite(&results, "MaxSim score")?;
    Ok(results)
}

struct MaxSim;

#[cfg(test)]
thread_local! {
    static DISPATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl CustomOp2 for MaxSim {
    fn name(&self) -> &'static str {
        "docbert_segmented_maxsim"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("CUDA MaxSim requires CUDA storage")
    }

    fn cuda_fwd(
        &self,
        scores: &CudaStorage,
        sl: &Layout,
        offsets: &CudaStorage,
        ol: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        launch(scores, sl, offsets, ol, None)
    }
}

struct CentroidMaxSim;

impl CustomOp3 for CentroidMaxSim {
    fn name(&self) -> &'static str {
        "docbert_centroid_maxsim"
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
        candle_core::bail!("CUDA centroid MaxSim requires CUDA storage")
    }

    fn cuda_fwd(
        &self,
        scores: &CudaStorage,
        sl: &Layout,
        offsets: &CudaStorage,
        ol: &Layout,
        ids: &CudaStorage,
        il: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        launch(scores, sl, offsets, ol, Some((ids, il)))
    }
}

fn launch(
    scores: &CudaStorage,
    sl: &Layout,
    offsets: &CudaStorage,
    ol: &Layout,
    indexed: Option<(&CudaStorage, &Layout)>,
) -> Result<(CudaStorage, Shape)> {
    let (matrix_rows, queries) = sl.shape().dims2()?;
    let count = ol.shape().dims1()?;
    let device = scores.device();
    if count < 2
        || count > u32::MAX as usize
        || matrix_rows == 0
        || queries == 0
        || queries > i32::MAX as usize
        || sl.shape().elem_count() > u32::MAX as usize
        || !sl.is_contiguous()
        || !ol.is_contiguous()
        || device.id() != offsets.device().id()
    {
        candle_core::bail!("unsupported CUDA MaxSim layout")
    }
    let (CudaStorageSlice::F32(scores), CudaStorageSlice::U32(offsets)) =
        (&scores.slice, &offsets.slice)
    else {
        candle_core::bail!("CUDA MaxSim requires F32 scores and U32 offsets")
    };
    let (rows, ids, kernel) = if let Some((ids, il)) = indexed {
        let len = il.shape().dims1()?;
        if len == 0
            || len > u32::MAX as usize
            || !il.is_contiguous()
            || device.id() != ids.device().id()
        {
            candle_core::bail!("unsupported CUDA centroid ID layout")
        }
        let CudaStorageSlice::U32(ids) = &ids.slice else {
            candle_core::bail!("CUDA centroid MaxSim requires U32 IDs")
        };
        let view = ids.slice(il.start_offset()..il.start_offset() + len);
        (len, Some(view), "centroid_maxsim_f32")
    } else {
        (matrix_rows, None, "maxsim_f32")
    };
    let function = device.get_or_load_custom_func(
        kernel,
        "docbert_segmented_maxsim",
        include_str!(concat!(env!("OUT_DIR"), "/maxsim.ptx")),
    )?;
    let scores = scores
        .slice(sl.start_offset()..sl.start_offset() + matrix_rows * queries);
    let offsets = offsets.slice(ol.start_offset()..ol.start_offset() + count);
    // Lane zero of every in-range warp writes exactly one total.
    let mut out = unsafe { device.alloc::<f32>(count - 1)? };
    let (rows, nq, docs) = (rows as u32, queries as u32, (count - 1) as u32);
    let mut launch = function.builder();
    launch
        .arg(&scores)
        .arg(&offsets)
        .arg(&mut out)
        .arg(&rows)
        .arg(&nq)
        .arg(&docs);
    let centers = matrix_rows as u32;
    if let Some(ids) = &ids {
        launch.arg(ids).arg(&centers);
    }
    // Four full warps per block. Row bounds are checked on device.
    // The matrix fits u32, and rounding queries up to 32 cannot wrap.
    unsafe {
        launch.launch(LaunchConfig {
            grid_dim: (docs.div_ceil(4), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .w()?;
    #[cfg(test)]
    DISPATCHES.set(DISPATCHES.get() + 1);
    Ok((
        CudaStorage {
            slice: CudaStorageSlice::F32(out),
            device: device.clone(),
        },
        Shape::from(count - 1),
    ))
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;
    use crate::{PlaidError, search::reduce_on_host};

    #[test]
    #[ignore = "requires CUDA"]
    fn sums_in_query_order_across_warps_and_empty_documents()
    -> crate::Result<()> {
        let device = Device::new_cuda(0)?;
        let offsets = [0, 0, 1, 32, 64, 97, 97, 610, 611, 611];
        for queries in [1, 2, 3, 12, 21, 31, 32, 33, 48, 63, 64, 65, 129, 511] {
            let data = (0..611 * queries)
                .map(|i| {
                    let q = i % queries;
                    match i / queries {
                        // A tree addition would lose the ones in some groups.
                        0 => [1e20f32, -1e20, 1.][q % 3],
                        1..32 => -((i * 37 % 211) as f32 + 1.) / 31.,
                        32..64 => {
                            [0., -0., 0f32.next_up(), 0f32.next_down()][i % 4]
                        }
                        _ => ((i * 43 + 17) % 509) as f32 / 53. - 4.,
                    }
                })
                .collect::<Vec<_>>();
            let scores = Tensor::from_slice(&data, data.len(), &device)?
                .reshape((611, queries))?;
            let expected = reduce_on_host(&scores, &offsets)?;
            DISPATCHES.set(0);
            let actual = reduce(&scores, &offsets)?;
            assert_eq!(DISPATCHES.get(), 1);
            assert_eq!(actual.len(), expected.len());
            for (&a, &b) in actual.iter().zip(&expected) {
                assert_eq!(a.to_bits(), b.to_bits(), "queries={queries}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn rejects_nonwinning_nonfinite_entries_and_overflow() -> crate::Result<()>
    {
        let device = Device::new_cuda(0)?;
        for bad in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
            for i in [0, 1, 31, 32, 65] {
                let mut data = [1f32; 66];
                data[i] = bad;
                let scores = Tensor::from_slice(&data, (2, 33), &device)?;
                assert!(matches!(
                    reduce(&scores, &[0, 2]),
                    Err(PlaidError::NonFinite("MaxSim similarities"))
                ));
            }
        }
        let overflow = Tensor::from_slice(&[f32::MAX; 2], (1, 2), &device)?;
        assert!(matches!(
            reduce(&overflow, &[0, 1]),
            Err(PlaidError::NonFinite("MaxSim score"))
        ));
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn respects_views_and_checks_segment_bounds() -> crate::Result<()> {
        let device = Device::new_cuda(0)?;
        let scores =
            Tensor::from_slice(&[9f32, 1., -9., 2., -8., 3., -7.], 7, &device)?
                .narrow(0, 1, 6)?
                .reshape((3, 2))?;
        for bad in [&[][..], &[0], &[0, 4], &[1, 3], &[0, 2, 1, 3]] {
            assert!(matches!(
                reduce(&scores, bad),
                Err(PlaidError::InvalidIndex(_))
            ));
        }
        let offsets = Tensor::from_slice(&[99u32, 0, 2, 2, 3, 4], 6, &device)?
            .narrow(0, 1, 5)?;
        let result = scores
            .apply_op2_no_bwd(&offsets, &MaxSim)?
            .to_vec1::<f32>()?;
        assert_eq!(&result[..3], &[-6., 0., -4.]);
        assert!(result[3].is_nan());
        assert!(scores.t()?.apply_op2_no_bwd(&offsets, &MaxSim).is_err());

        let ids = Tensor::from_slice(&[99u32, 2, 0, 1, 99], 5, &device)?
            .narrow(0, 1, 3)?;
        let result = scores
            .apply_op3_no_bwd(&offsets, &ids, &CentroidMaxSim)?
            .to_vec1::<f32>()?;
        assert_eq!(&result[..3], &[-4., 0., -6.]);
        assert!(result[3].is_nan());
        assert!(
            scores
                .t()?
                .apply_op3_no_bwd(&offsets, &ids, &CentroidMaxSim)
                .is_err()
        );
        assert!(
            scores
                .apply_op3_no_bwd(
                    &offsets,
                    &ids.to_dtype(candle_core::DType::F32)?,
                    &CentroidMaxSim
                )
                .is_err()
        );
        let segments = Segments::new(&[0, 2], 2, &device)?;
        assert!(segments.centroid_totals(&scores, &ids).is_err());
        Ok(())
    }
}
