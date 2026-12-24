//! Bit-exact M=48, K=768 BF16 GEMM and fused GeGLU kernels for singleton GTE queries.
//!
//! Matches cuBLAS `algoId=31` (2-way sliced-K with `K_STEP=64`) on RTX 3080 Ti
//! and fuses `geglu.cu`'s rounded GeGLU epilogue for `mlp.Wi`, while keeping
//! `Wqkv` at the same narrow-tile bandwidth-optimal schedule.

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

const M: usize = 48;
const K: usize = 768;
const N_FULL: usize = 2304;
const N_INTER: usize = 1152;

#[cfg(test)]
thread_local! {
    pub(crate) static GEGLU_DISPATCH_COUNT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    pub(crate) static GEMM_DISPATCH_COUNT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

fn is_m48_k768_shape(dims: &[usize]) -> bool {
    matches!(dims, [M, K] | [1, M, K])
}

fn can_apply_m48_k768(input: &Tensor, weight: &Tensor) -> bool {
    input.device().is_cuda()
        && input.device().same_device(weight.device())
        && input.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && is_m48_k768_shape(input.dims())
        && weight.dims() == [N_FULL, K]
        && input.is_contiguous()
        && weight.is_contiguous()
        && input.layout().start_offset().is_multiple_of(8)
        && weight.layout().start_offset().is_multiple_of(8)
        && !candle_core::cuda_backend::gemm_reduced_precision_bf16()
        && crate::cutlass_geglu::is_supported_device(input)
}

struct GemmM48 {
    fused_geglu: bool,
}

impl CustomOp2 for GemmM48 {
    fn name(&self) -> &'static str {
        if self.fused_geglu {
            "docbert_fused_wi_geglu_bf16_m48_k768"
        } else {
            "docbert_gemm_bf16_m48_k768"
        }
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} received CPU storage", self.name())
    }

    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        input_layout: &Layout,
        weight: &CudaStorage,
        weight_layout: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        if !is_m48_k768_shape(input_layout.dims())
            || weight_layout.dims() != [N_FULL, K]
            || input.device().id() != weight.device().id()
            || !input_layout.is_contiguous()
            || !weight_layout.is_contiguous()
            || !input_layout.start_offset().is_multiple_of(8)
            || !weight_layout.start_offset().is_multiple_of(8)
        {
            candle_core::bail!("unsupported {} layout", self.name())
        }
        let (CudaStorageSlice::BF16(inputs), CudaStorageSlice::BF16(weights)) =
            (&input.slice, &weight.slice)
        else {
            candle_core::bail!("{} requires BF16 input and weight", self.name())
        };
        let out_cols = if self.fused_geglu { N_INTER } else { N_FULL };
        let kernel = if self.fused_geglu {
            "fused_wi_geglu_bf16_m48_k768"
        } else {
            "gemm_bf16_m48_k768"
        };
        let device = input.device();
        let function = device.get_or_load_custom_func(
            kernel,
            "docbert_gemm_m48",
            include_str!(concat!(env!("OUT_DIR"), "/gemm_m48.ptx")),
        )?;
        let inputs = inputs.slice(
            input_layout.start_offset()..input_layout.start_offset() + M * K,
        );
        let weights = weights.slice(
            weight_layout.start_offset()
                ..weight_layout.start_offset() + N_FULL * K,
        );
        // SAFETY: The kernel writes every element of the [48, out_cols] output
        // before the returned tensor is read.
        let mut output = unsafe { device.alloc(M * out_cols)? };
        let out_cols_u32 = out_cols as u32;
        let mut launch = function.builder();
        launch
            .arg(&inputs)
            .arg(&weights)
            .arg(&mut output)
            .arg(&out_cols_u32);
        // SAFETY: Contiguous 16-byte-aligned BF16 matrices match the checked
        // [48, 768] and [2304, 768] shapes; grid = (72, 1, 1) covers all output
        // tiles (72 * 16 = 1152 for GeGLU, 72 * 32 = 2304 for Wqkv).
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (72, 1, 1),
                block_dim: (384, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        #[cfg(test)]
        if self.fused_geglu {
            GEGLU_DISPATCH_COUNT.set(GEGLU_DISPATCH_COUNT.get() + 1);
        } else {
            GEMM_DISPATCH_COUNT.set(GEMM_DISPATCH_COUNT.get() + 1);
        }
        let shape = if input_layout.dims().len() == 3 {
            Shape::from((1, M, out_cols))
        } else {
            Shape::from((M, out_cols))
        };
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(output),
                device: device.clone(),
            },
            shape,
        ))
    }
}

pub(crate) fn try_fused_wi_geglu_m48(
    input: &Tensor,
    projection: &candle_nn::Linear,
) -> Result<Option<Tensor>> {
    if projection.bias().is_none()
        && can_apply_m48_k768(input, projection.weight())
    {
        Ok(Some(input.apply_op2_no_bwd(
            projection.weight(),
            &GemmM48 { fused_geglu: true },
        )?))
    } else {
        Ok(None)
    }
}

pub(crate) fn try_gemm_m48_k768(
    input: &Tensor,
    projection: &candle_nn::Linear,
) -> Result<Option<Tensor>> {
    if projection.bias().is_none()
        && can_apply_m48_k768(input, projection.weight())
    {
        Ok(Some(input.apply_op2_no_bwd(
            projection.weight(),
            &GemmM48 { fused_geglu: false },
        )?))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Storage};

    use super::*;

    fn read_bf16_bits(tensor: &Tensor) -> Result<Vec<u16>> {
        let tensor = tensor.flatten_all()?.to_device(&Device::Cpu)?;
        let (storage, layout) = tensor.storage_and_layout();
        let range =
            layout.start_offset()..layout.start_offset() + tensor.elem_count();
        match &*storage {
            Storage::Cpu(CpuStorage::BF16(values)) => {
                Ok(values[range].iter().map(|v| v.to_bits()).collect())
            }
            _ => panic!("expected BF16 tensor"),
        }
    }

    fn build_tensor(
        rows: usize,
        cols: usize,
        offset: usize,
        seed: &mut u32,
        device: &Device,
    ) -> Result<Tensor> {
        let values: Vec<f32> = (0..rows * cols + offset)
            .map(|i| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((*seed >> 8) as f32 / 16_777_216.0 - 0.5)
                    * [0.001, 0.1, 1.0, 8.0, 60.0][i % 5]
            })
            .collect();
        Tensor::from_vec(values, rows * cols + offset, device)?
            .to_dtype(DType::BF16)?
            .narrow(0, offset, rows * cols)?
            .reshape((rows, cols))
    }

    #[test]
    #[ignore = "requires RTX 3080 Ti CUDA; run alone"]
    fn m48_kernels_match_cublas_and_geglu_bits() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut seed = 0x2026_0048u32;
        let input = build_tensor(M, K, 0, &mut seed, &device)?;
        let weight = build_tensor(N_FULL, K, 0, &mut seed, &device)?;
        let supported = crate::cutlass_geglu::is_supported_device(&input)
            && !candle_core::cuda_backend::gemm_reduced_precision_bf16();

        for (in_offset, w_offset) in [(0, 0), (8, 0), (0, 16), (8, 8)] {
            let x2 = build_tensor(M, K, in_offset, &mut seed, &device)?;
            let x3 = x2.unsqueeze(0)?;
            let w = build_tensor(N_FULL, K, w_offset, &mut seed, &device)?;
            let linear = candle_nn::Linear::new(w, None);

            for x in [&x2, &x3] {
                let expected_gemm = x.apply(&linear)?;
                let expected_geglu =
                    crate::geglu_cuda::apply_geglu(&expected_gemm)?;

                let before_gemm = GEMM_DISPATCH_COUNT.get();
                let actual_gemm = try_gemm_m48_k768(x, &linear)?;
                let before_geglu = GEGLU_DISPATCH_COUNT.get();
                let actual_geglu = try_fused_wi_geglu_m48(x, &linear)?;

                if supported {
                    let actual_gemm =
                        actual_gemm.expect("expected gemm_m48 dispatch");
                    let actual_geglu =
                        actual_geglu.expect("expected fused_wi_geglu dispatch");
                    assert_eq!(GEMM_DISPATCH_COUNT.get(), before_gemm + 1);
                    assert_eq!(GEGLU_DISPATCH_COUNT.get(), before_geglu + 1);
                    assert_eq!(actual_gemm.dims(), expected_gemm.dims());
                    assert_eq!(actual_geglu.dims(), expected_geglu.dims());
                    assert_eq!(
                        read_bf16_bits(&actual_gemm)?,
                        read_bf16_bits(&expected_gemm)?,
                        "gemm mismatch offsets=({in_offset},{w_offset}) dims={:?}",
                        x.dims()
                    );
                    assert_eq!(
                        read_bf16_bits(&actual_geglu)?,
                        read_bf16_bits(&expected_geglu)?,
                        "geglu mismatch offsets=({in_offset},{w_offset}) dims={:?}",
                        x.dims()
                    );
                } else {
                    assert!(actual_gemm.is_none());
                    assert!(actual_geglu.is_none());
                }
            }
        }

        // Verify fallbacks for misaligned offsets, bias, wrong shapes, non-BF16,
        // non-contiguous layouts, and reduced-precision BF16 mode.
        let linear = candle_nn::Linear::new(weight.clone(), None);
        for bad_offset in [1, 7] {
            let x_bad = build_tensor(M, K, bad_offset, &mut seed, &device)?;
            let w_bad =
                build_tensor(N_FULL, K, bad_offset, &mut seed, &device)?;
            let linear_bad = candle_nn::Linear::new(w_bad, None);
            assert!(try_gemm_m48_k768(&x_bad, &linear)?.is_none());
            assert!(try_fused_wi_geglu_m48(&x_bad, &linear)?.is_none());
            assert!(try_gemm_m48_k768(&input, &linear_bad)?.is_none());
            assert!(try_fused_wi_geglu_m48(&input, &linear_bad)?.is_none());
        }
        let biased = candle_nn::Linear::new(
            weight.clone(),
            Some(Tensor::zeros(N_FULL, DType::BF16, &device)?),
        );
        assert!(try_gemm_m48_k768(&input, &biased)?.is_none());
        assert!(try_fused_wi_geglu_m48(&input, &biased)?.is_none());
        let wrong_rows = input.narrow(0, 0, M - 1)?;
        assert!(try_gemm_m48_k768(&wrong_rows, &linear)?.is_none());
        let wo_linear =
            candle_nn::Linear::new(weight.narrow(0, 0, K)?.contiguous()?, None);
        assert!(try_gemm_m48_k768(&input, &wo_linear)?.is_none());
        let non_contig = input.t()?.contiguous()?.t()?;
        assert!(try_gemm_m48_k768(&non_contig, &linear)?.is_none());
        let f32_linear =
            candle_nn::Linear::new(weight.to_dtype(DType::F32)?, None);
        assert!(
            try_gemm_m48_k768(&input.to_dtype(DType::F32)?, &f32_linear)?
                .is_none()
        );
        let prev = candle_core::cuda_backend::gemm_reduced_precision_bf16();
        candle_core::cuda_backend::set_gemm_reduced_precision_bf16(true);
        let suppressed = try_gemm_m48_k768(&input, &linear)?;
        let suppressed_geglu = try_fused_wi_geglu_m48(&input, &linear)?;
        candle_core::cuda_backend::set_gemm_reduced_precision_bf16(prev);
        assert!(suppressed.is_none());
        assert!(suppressed_geglu.is_none());
        Ok(())
    }
}
