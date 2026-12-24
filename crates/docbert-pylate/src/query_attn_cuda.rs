//! Single-tile BF16 attention for singleton GTE queries (Q=48, K<=48, H=12, D=64).
//!
//! Preserves `candle-flash-attn`'s `flash_fwd_hdim64_bf16_sm80` bits while
//! reading `valid_k = seqlens_k[1]` on device for CUDA graph replay and
//! accepting strided V directly from the fused QKV projection.

use candle_core::{
    CpuStorage,
    CudaStorage,
    CustomOp3,
    DType,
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

const WIDTH: usize = 48;
const HEADS: usize = 12;
const HEAD_DIM: usize = 64;
const ROW_ELEMS: usize = HEADS * HEAD_DIM;

#[cfg(test)]
thread_local! {
    pub(crate) static DISPATCH_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct SingletonQueryAttn {
    seqlens_k: Tensor,
    scale_log2: f32,
}

fn valid_row_stride(layout: &Layout) -> Option<usize> {
    if layout.dims() != [WIDTH, HEADS, HEAD_DIM]
        || !layout.start_offset().is_multiple_of(8)
    {
        return None;
    }
    let [row_stride, head_stride, elem_stride] = layout.stride() else {
        return None;
    };
    if *elem_stride == 1
        && *head_stride == HEAD_DIM
        && *row_stride >= ROW_ELEMS
        && row_stride.is_multiple_of(8)
        && u32::try_from(*row_stride).is_ok()
    {
        Some(*row_stride)
    } else {
        None
    }
}

impl CustomOp3 for SingletonQueryAttn {
    fn name(&self) -> &'static str {
        "docbert_singleton_query_attn_bf16"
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
        candle_core::bail!(
            "singleton query attention CUDA op received CPU storage"
        )
    }

    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        k: &CudaStorage,
        kl: &Layout,
        v: &CudaStorage,
        vl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (Some(q_stride), Some(k_stride), Some(v_stride)) = (
            valid_row_stride(ql),
            valid_row_stride(kl),
            valid_row_stride(vl),
        ) else {
            candle_core::bail!("unsupported singleton query attention layout")
        };
        let (seqlens_storage, seqlens_layout) =
            self.seqlens_k.storage_and_layout();
        let Storage::Cuda(seqlens_cuda) = &*seqlens_storage else {
            candle_core::bail!(
                "singleton query attention requires CUDA seqlens"
            )
        };
        let (
            CudaStorageSlice::BF16(q_slice),
            CudaStorageSlice::BF16(k_slice),
            CudaStorageSlice::BF16(v_slice),
            CudaStorageSlice::U32(seqlens_slice),
        ) = (&q.slice, &k.slice, &v.slice, &seqlens_cuda.slice)
        else {
            candle_core::bail!(
                "singleton query attention requires BF16 Q/K/V and U32 seqlens"
            )
        };
        let device = q.device();
        let function = device.get_or_load_custom_func(
            "singleton_query_attn_bf16",
            "docbert_query_attn",
            include_str!(concat!(env!("OUT_DIR"), "/query_attn.ptx")),
        )?;
        let span = |stride: usize| (WIDTH - 1) * stride + ROW_ELEMS;
        let q_view = q_slice
            .slice(ql.start_offset()..ql.start_offset() + span(q_stride));
        let k_view = k_slice
            .slice(kl.start_offset()..kl.start_offset() + span(k_stride));
        let v_view = v_slice
            .slice(vl.start_offset()..vl.start_offset() + span(v_stride));
        let seqlens_view = seqlens_slice.slice(
            seqlens_layout.start_offset()..seqlens_layout.start_offset() + 2,
        );
        let mut output = unsafe { device.alloc(WIDTH * ROW_ELEMS)? };
        let (qs, ks, vs, os) = (
            q_stride as u32,
            k_stride as u32,
            v_stride as u32,
            ROW_ELEMS as u32,
        );
        let mut launch = function.builder();
        launch
            .arg(&q_view)
            .arg(&k_view)
            .arg(&v_view)
            .arg(&mut output)
            .arg(&seqlens_view)
            .arg(&qs)
            .arg(&ks)
            .arg(&vs)
            .arg(&os)
            .arg(&self.scale_log2);
        // SAFETY: All layouts, 16-byte alignments, and row strides are checked
        // above; the kernel clamps valid_k to 48 and writes all 48x12x64 outputs.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (3, HEADS as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        #[cfg(test)]
        DISPATCH_COUNT.set(DISPATCH_COUNT.get() + 1);
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(output),
                device: device.clone(),
            },
            Shape::from((WIDTH, HEADS, HEAD_DIM)),
        ))
    }
}

pub(crate) fn try_singleton_query_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    seqlens_k: &Tensor,
    softmax_scale: f32,
) -> Result<Option<Tensor>> {
    if q.device().is_cuda()
        && q.dtype() == DType::BF16
        && k.dtype() == DType::BF16
        && v.dtype() == DType::BF16
        && seqlens_k.dtype() == DType::U32
        && seqlens_k.is_contiguous()
        && seqlens_k.dims() == [2]
        && [k, v, seqlens_k]
            .iter()
            .all(|t| t.device().same_device(q.device()))
        && valid_row_stride(q.layout()).is_some()
        && valid_row_stride(k.layout()).is_some()
        && valid_row_stride(v.layout()).is_some()
    {
        // Match candle-flash-attn's double-precision M_LOG2E scaling.
        let scale_log2 =
            (f64::from(softmax_scale) * std::f64::consts::LOG2_E) as f32;
        let out = q.apply_op3_no_bwd(
            k,
            v,
            &SingletonQueryAttn {
                seqlens_k: seqlens_k.clone(),
                scale_log2,
            },
        )?;
        Ok(Some(out))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{CpuStorage, Device};

    use super::*;

    fn read_bf16_bits(tensor: &Tensor) -> Result<Vec<u16>> {
        let tensor = tensor.flatten_all()?.to_device(&Device::Cpu)?;
        let (storage, layout) = tensor.storage_and_layout();
        let range =
            layout.start_offset()..layout.start_offset() + tensor.elem_count();
        match &*storage {
            Storage::Cpu(CpuStorage::BF16(vals)) => {
                Ok(vals[range].iter().map(|v| v.to_bits()).collect())
            }
            _ => panic!("expected BF16"),
        }
    }

    #[test]
    #[ignore = "requires Ampere+ CUDA"]
    fn singleton_query_attn_matches_flash_bits() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut seed = 0x51a7_2026u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 3.0
        };
        let qkv_data: Vec<f32> =
            (0..WIDTH * 3 * ROW_ELEMS).map(|_| next()).collect();
        let qkv =
            Tensor::from_vec(qkv_data, (WIDTH, 3, HEADS, HEAD_DIM), &device)?
                .to_dtype(DType::BF16)?;
        let q = qkv.narrow(1, 0, 1)?.squeeze(1)?.contiguous()?;
        let k = qkv.narrow(1, 1, 1)?.squeeze(1)?.contiguous()?;
        let v_strided = qkv.narrow(1, 2, 1)?.squeeze(1)?;
        let v_dense = v_strided.contiguous()?;
        let seqlens_q = Tensor::from_vec(vec![0u32, WIDTH as u32], 2, &device)?;
        let scale = (HEAD_DIM as f64).sqrt().recip() as f32;

        for valid_k in [1u32, 2, 7, 15, 16, 17, 31, 32, 33, 47, 48] {
            let seqlens_k = Tensor::from_vec(vec![0u32, valid_k], 2, &device)?;
            for v in [&v_dense, &v_strided] {
                let expected = candle_flash_attn::flash_attn_varlen(
                    &q, &k, v, &seqlens_q, &seqlens_k, WIDTH, WIDTH, scale,
                    false,
                )?;
                let before = DISPATCH_COUNT.get();
                let actual =
                    try_singleton_query_attn(&q, &k, v, &seqlens_k, scale)?
                        .expect("expected singleton query attention dispatch");
                assert_eq!(DISPATCH_COUNT.get(), before + 1);
                assert_eq!(
                    read_bf16_bits(&actual)?,
                    read_bf16_bits(&expected)?,
                    "mismatch for valid_k={valid_k}, strided={}",
                    !v.is_contiguous()
                );
            }
        }
        // Verify fallbacks for misaligned offset or unsupported shape.
        let unaligned =
            Tensor::zeros(WIDTH * ROW_ELEMS + 1, DType::BF16, &device)?
                .narrow(0, 1, WIDTH * ROW_ELEMS)?
                .reshape((WIDTH, HEADS, HEAD_DIM))?;
        let seqlens_k = Tensor::from_vec(vec![0u32, 16u32], 2, &device)?;
        assert!(
            try_singleton_query_attn(
                &unaligned, &k, &v_dense, &seqlens_k, scale
            )?
            .is_none()
        );
        Ok(())
    }
}
