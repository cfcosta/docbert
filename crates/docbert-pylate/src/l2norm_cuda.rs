//! Fused CUDA L2 normalization and optional U32 mask broadcast multiply.
//!
//! Preserves Candle 0.11.1's exact F32 reduction and arithmetic bit-for-bit
//! while accepting BF16 or F32 contiguous inputs directly without an
//! intermediate F32 cast buffer.

use candle_core::{
    CpuStorage,
    CudaStorage,
    CustomOp1,
    CustomOp2,
    D,
    DType,
    InplaceOp3,
    Layout,
    Result,
    Shape,
    Tensor,
    backend::BackendStorage,
    cuda_backend::{
        CudaDevice,
        CudaStorageSlice,
        WrapErr,
        cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg},
    },
};

const EPS: f32 = 1e-12;

#[cfg(test)]
thread_local! {
    pub(crate) static DISPATCH_COUNT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

fn launch_l2norm_mask(
    device: &CudaDevice,
    x: &CudaStorageSlice,
    xl: &Layout,
    mask: Option<(&CudaStorageSlice, &Layout)>,
    out: &mut CudaSlice<f32>,
    out_offset: usize,
) -> Result<()> {
    let cols = xl.shape().dim(D::Minus1)?;
    let count = xl.shape().elem_count();
    let rows = count / cols;
    let is_bf16 = matches!(x, CudaStorageSlice::BF16(_));
    let kernel = match (is_bf16, cols) {
        (true, 128) => "l2norm_mask_bf16_128",
        (false, 128) => "l2norm_mask_f32_128",
        (true, 1..=32) => "l2norm_mask_small_bf16",
        (false, 1..=32) => "l2norm_mask_small_f32",
        (true, _) => "l2norm_mask_general_bf16",
        (false, _) => "l2norm_mask_general_f32",
    };
    let function = device.get_or_load_custom_func(
        kernel,
        "docbert_l2norm_mask",
        include_str!(concat!(env!("OUT_DIR"), "/l2norm_mask.ptx")),
    )?;

    let mask_view: Option<CudaView<'_, u32>> = match mask {
        Some((CudaStorageSlice::U32(m), ml)) => {
            Some(m.slice(ml.start_offset()..ml.start_offset() + rows))
        }
        Some(_) => candle_core::bail!("l2norm_mask requires U32 mask"),
        None => None,
    };
    let mut out_view = out.slice_mut(out_offset..out_offset + count);

    let (cfg, pass_cols) = if cols == 128 {
        (
            LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            },
            false,
        )
    } else if cols <= 32 {
        (
            LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            true,
        )
    } else {
        let block_x = cols.next_power_of_two().min(1024) as u32;
        (
            LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (block_x, 1, 1),
                shared_mem_bytes: 0,
            },
            true,
        )
    };

    let rows_u32 = rows as u32;
    let cols_u32 = cols as u32;
    let null_ptr = 0u64;

    macro_rules! launch_with_input {
        ($slice:expr) => {{
            let x_view =
                $slice.slice(xl.start_offset()..xl.start_offset() + count);
            let mut launch = function.builder();
            launch.arg(&x_view);
            match &mask_view {
                Some(m) => {
                    launch.arg(m);
                }
                None => {
                    launch.arg(&null_ptr);
                }
            }
            launch.arg(&mut out_view).arg(&rows_u32);
            if pass_cols {
                launch.arg(&cols_u32);
            }
            launch.arg(&EPS);
            // SAFETY: Caller verified contiguous buffers, bounds, and dtypes.
            // Unmasked calls pass a 64-bit null pointer guarded by `mask != nullptr`.
            unsafe { launch.launch(cfg) }.w()?;
        }};
    }

    match x {
        CudaStorageSlice::BF16(xs) => launch_with_input!(xs),
        CudaStorageSlice::F32(xs) => launch_with_input!(xs),
        _ => candle_core::bail!("l2norm_mask requires BF16 or F32 input"),
    }

    #[cfg(test)]
    DISPATCH_COUNT.set(DISPATCH_COUNT.get() + 1);
    Ok(())
}

fn can_apply_input(input: &Tensor) -> bool {
    if !input.device().is_cuda()
        || !matches!(input.dtype(), DType::BF16 | DType::F32)
        || !input.is_contiguous()
        || input.rank() == 0
    {
        return false;
    }
    let dims = input.dims();
    let cols = dims[dims.len() - 1];
    let count = input.elem_count();
    let rows = count.checked_div(cols).unwrap_or(0);
    cols > 0
        && rows > 0
        && cols <= u32::MAX as usize
        && rows <= i32::MAX as usize
}

fn mask_matches(input: &Tensor, mask: &Tensor) -> bool {
    let dims = input.dims();
    mask.device().same_device(input.device())
        && mask.dtype() == DType::U32
        && mask.is_contiguous()
        && mask.dims() == &dims[..dims.len() - 1]
}

struct L2NormUnmasked;

impl CustomOp1 for L2NormUnmasked {
    fn name(&self) -> &'static str {
        "docbert_l2norm_unmasked"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("l2norm CUDA op received CPU storage")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        xl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let device = x.device();
        let count = xl.shape().elem_count();
        // SAFETY: The kernel writes every element of the output before read.
        let mut output = unsafe { device.alloc::<f32>(count)? };
        launch_l2norm_mask(device, &x.slice, xl, None, &mut output, 0)?;
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            xl.shape().clone(),
        ))
    }
}

struct L2NormMasked;

impl CustomOp2 for L2NormMasked {
    fn name(&self) -> &'static str {
        "docbert_l2norm_masked"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("l2norm_mask CUDA op received CPU storage")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        xl: &Layout,
        mask: &CudaStorage,
        ml: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let device = x.device();
        let count = xl.shape().elem_count();
        // SAFETY: The kernel writes every element of the output before read.
        let mut output = unsafe { device.alloc::<f32>(count)? };
        launch_l2norm_mask(
            device,
            &x.slice,
            xl,
            Some((&mask.slice, ml)),
            &mut output,
            0,
        )?;
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            xl.shape().clone(),
        ))
    }
}

struct L2NormMaskInto;

impl InplaceOp3 for L2NormMaskInto {
    fn name(&self) -> &'static str {
        "docbert_l2norm_mask_into"
    }

    fn cpu_fwd(
        &self,
        _: &mut CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<()> {
        candle_core::bail!("l2norm_mask_into CUDA op received CPU storage")
    }

    fn cuda_fwd(
        &self,
        out: &mut CudaStorage,
        ol: &Layout,
        x: &CudaStorage,
        xl: &Layout,
        mask: &CudaStorage,
        ml: &Layout,
    ) -> Result<()> {
        let device = out.device().clone();
        let CudaStorageSlice::F32(out_slice) = &mut out.slice else {
            candle_core::bail!("l2norm_mask_into requires F32 output")
        };
        launch_l2norm_mask(
            &device,
            &x.slice,
            xl,
            Some((&mask.slice, ml)),
            out_slice,
            ol.start_offset(),
        )
    }
}

/// Fused L2 normalization for CUDA contiguous BF16 or F32 tensors, returning F32.
pub(crate) fn try_l2norm_unmasked(input: &Tensor) -> Result<Option<Tensor>> {
    if can_apply_input(input) {
        Ok(Some(input.apply_op1_no_bwd(&L2NormUnmasked)?))
    } else {
        Ok(None)
    }
}

/// Fused L2 normalization + U32 mask multiply for CUDA contiguous BF16/F32 tensors, returning F32.
pub(crate) fn try_l2norm_masked(
    input: &Tensor,
    mask: &Tensor,
) -> Result<Option<Tensor>> {
    if can_apply_input(input) && mask_matches(input, mask) {
        Ok(Some(input.apply_op2_no_bwd(mask, &L2NormMasked)?))
    } else {
        Ok(None)
    }
}

/// Writes fused L2-normalized + masked F32 embeddings directly into `output`.
pub(crate) fn try_l2norm_mask_into(
    output: &Tensor,
    input: &Tensor,
    mask: &Tensor,
) -> Result<bool> {
    if can_apply_input(input)
        && mask_matches(input, mask)
        && output.device().same_device(input.device())
        && output.dtype() == DType::F32
        && output.is_contiguous()
        && output.dims() == input.dims()
    {
        output.inplace_op3(input, mask, &L2NormMaskInto)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    fn f32_bits(tensor: &Tensor) -> Result<Vec<u32>> {
        Ok(tensor
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn reference_unmasked(x: &Tensor) -> Result<Tensor> {
        let f = x.to_dtype(DType::F32)?;
        let inv = ((f.sqr()?.sum_keepdim(f.rank() - 1)?.sqrt()? + 1e-12f64)?)
            .recip()?;
        f.broadcast_mul(&inv)
    }

    fn reference_masked(x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let norm = reference_unmasked(x)?;
        let m = mask.to_dtype(DType::F32)?.unsqueeze(norm.rank() - 1)?;
        norm.broadcast_mul(&m)
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA"]
    fn l2norm_mask_matches_candle_bits() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 4.0
        };

        for cols in [1usize, 2, 7, 31, 32, 33, 64, 127, 128, 129, 256, 512, 768]
        {
            let batch = 3usize;
            let seq = 17usize;
            let rows = batch * seq;
            let mut vals = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                for _ in 0..cols {
                    let v = match r {
                        0 => 0.0f32,
                        1 => -0.0f32,
                        2 => next() * 1e-18,
                        3 => next() * 1e16,
                        _ => next(),
                    };
                    vals.push(v);
                }
            }
            let mask_vals: Vec<u32> =
                (0..rows).map(|r| u32::from(r % 3 != 0)).collect();

            for offset in [0usize, 1, 3, 4] {
                let mut padded = vec![0.0f32; offset];
                padded.extend_from_slice(&vals);
                let mut padded_mask = vec![0u32; offset];
                padded_mask.extend_from_slice(&mask_vals);

                let mask =
                    Tensor::from_vec(padded_mask, rows + offset, &device)?
                        .narrow(0, offset, rows)?
                        .reshape((batch, seq))?;

                for dtype in [DType::F32, DType::BF16] {
                    let x = Tensor::from_vec(
                        padded.clone(),
                        rows * cols + offset,
                        &device,
                    )?
                    .to_dtype(dtype)?
                    .narrow(0, offset, rows * cols)?
                    .reshape((batch, seq, cols))?;

                    let exp_u = reference_unmasked(&x)?;
                    let before = DISPATCH_COUNT.get();
                    let act_u = try_l2norm_unmasked(&x)?
                        .expect("expected unmasked l2norm dispatch");
                    assert_eq!(DISPATCH_COUNT.get(), before + 1);
                    assert_eq!(
                        f32_bits(&act_u)?,
                        f32_bits(&exp_u)?,
                        "unmasked mismatch cols={cols} dtype={dtype:?} offset={offset}"
                    );

                    let exp_m = reference_masked(&x, &mask)?;
                    let before = DISPATCH_COUNT.get();
                    let act_m = try_l2norm_masked(&x, &mask)?
                        .expect("expected masked l2norm dispatch");
                    assert_eq!(DISPATCH_COUNT.get(), before + 1);
                    assert_eq!(
                        f32_bits(&act_m)?,
                        f32_bits(&exp_m)?,
                        "masked mismatch cols={cols} dtype={dtype:?} offset={offset}"
                    );

                    let dst =
                        Tensor::ones((batch, seq, cols), DType::F32, &device)?;
                    let before = DISPATCH_COUNT.get();
                    assert!(try_l2norm_mask_into(&dst, &x, &mask)?);
                    assert_eq!(DISPATCH_COUNT.get(), before + 1);
                    assert_eq!(
                        f32_bits(&dst)?,
                        f32_bits(&exp_m)?,
                        "inplace mismatch cols={cols} dtype={dtype:?} offset={offset}"
                    );
                }
            }
        }

        // Verify fallbacks on CPU and non-contiguous layouts.
        let cpu = Tensor::ones((1, 4, 128), DType::F32, &Device::Cpu)?;
        let cpu_mask = Tensor::ones((1, 4), DType::U32, &Device::Cpu)?;
        assert!(try_l2norm_unmasked(&cpu)?.is_none());
        assert!(try_l2norm_masked(&cpu, &cpu_mask)?.is_none());
        let non_contig = Tensor::ones((4, 128), DType::F32, &device)?.t()?;
        assert!(try_l2norm_unmasked(&non_contig)?.is_none());
        Ok(())
    }
}
