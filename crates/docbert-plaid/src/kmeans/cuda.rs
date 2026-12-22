//! Stable squared-distance argmin for the F32 Lloyd and codec paths.
use candle_core::{
    CpuStorage,
    CudaStorage,
    CustomOp2,
    Layout,
    Result,
    Shape,
    backend::BackendStorage,
    cuda_backend::{
        CudaStorageSlice,
        WrapErr,
        cudarc::driver::{LaunchConfig, PushKernelArg},
    },
};

pub(super) struct Assign;

impl CustomOp2 for Assign {
    fn name(&self) -> &'static str {
        "docbert_plaid_assign"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("CUDA centroid assignment requires CUDA storage")
    }

    fn cuda_fwd(
        &self,
        dots: &CudaStorage,
        dl: &Layout,
        norms: &CudaStorage,
        nl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (rows, k) = dl.shape().dims2()?;
        let count = dl.shape().elem_count();
        if rows == 0
            || k == 0
            || k > i32::MAX as usize
            || count > u32::MAX as usize
            || !dl.is_contiguous()
            || !nl.is_contiguous()
            || nl.shape().elem_count() != k
            || dots.device().id() != norms.device().id()
        {
            candle_core::bail!("unsupported CUDA centroid assignment layout")
        }
        let (CudaStorageSlice::F32(values), CudaStorageSlice::F32(offsets)) =
            (&dots.slice, &norms.slice)
        else {
            candle_core::bail!("CUDA centroid assignment requires F32")
        };
        let device = dots.device();
        let func = device.get_or_load_custom_func(
            "assign_l2_f32",
            "docbert_plaid_assign",
            include_str!(concat!(env!("OUT_DIR"), "/assign.ptx")),
        )?;
        let dots = values.slice(dl.start_offset()..dl.start_offset() + count);
        let norms = offsets.slice(nl.start_offset()..nl.start_offset() + k);
        // Every warp with an in-range row initializes exactly one ID.
        let mut ids = unsafe { device.alloc::<u32>(rows)? };
        let (n, k) = (rows as u32, k as u32);
        let mut builder = func.builder();
        builder.arg(&dots).arg(&norms).arg(&mut ids).arg(&n).arg(&k);
        // The inputs are contiguous and their indices fit in u32. Four
        // complete warps participate per block, including the last tile.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (n.div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::U32(ids),
                device: device.clone(),
            },
            Shape::from(rows),
        ))
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Tensor};

    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn cuda_argmin_matches_serial_scores_across_warp_boundaries() -> Result<()>
    {
        let device = Device::new_cuda(0)?;
        for k in [
            1, 2, 3, 4, 31, 32, 33, 63, 64, 65, 127, 255, 256, 257, 1024, 1025,
            4097,
        ] {
            let rows = 11;
            // Offset both views by an odd element. The final warp group
            // contains one unused row. Several pairs tie across lanes.
            let norms: Vec<f32> =
                (0..k + 1).map(|i| (i % 11) as f32 / 8.).collect();
            let mut values: Vec<f32> = (0..rows * k + 3)
                .map(|i| ((i * 43 % 101) as f32 - 50.) / 17.)
                .collect();
            for (r, row) in values[3..].chunks_exact_mut(k).enumerate() {
                if r % 2 == 0 {
                    let a = (r + 1) % k;
                    let b = k - 1;
                    // Both rounded distances are exactly -256.
                    for col in [a, b] {
                        row[col] = 128. + norms[col + 1] / 2.;
                    }
                }
            }
            let dots = Tensor::from_slice(&values, values.len(), &device)?
                .narrow(0, 3, rows * k)?
                .reshape((rows, k))?;
            let norms =
                Tensor::from_slice(&norms, k + 1, &device)?.narrow(0, 1, k)?;
            let scores = dots
                .affine(-2., 0.)?
                .broadcast_add(&norms)?
                .to_vec2::<f32>()?;
            let expected: Vec<_> = scores
                .iter()
                .map(|row| {
                    let mut best = 0;
                    for i in 1..k {
                        if row[i] < row[best] {
                            best = i;
                        }
                    }
                    best as u32
                })
                .collect();
            let actual = dots.apply_op2_no_bwd(&norms, &Assign)?;
            assert_eq!(actual.to_vec1::<u32>()?, expected, "k = {k}");
        }
        Ok(())
    }
}
