//! Probe the actual flash operations against a closed-form attention result.
use super::*;

const DIM: usize = 64;
const MAX_WIDTH: usize = 519;

fn uniform_attention(
    device: &Device,
    dtype: DType,
) -> Result<ModernBertAttention> {
    // Zero Q and K give uniform softmax over exactly the allowed keys.
    // Identity V and output projections preserve our key position markers.
    let eye = Tensor::eye(DIM, DType::F32, device)?.to_dtype(dtype)?;
    let zeros = Tensor::zeros((2 * DIM, DIM), dtype, device)?;
    Ok(ModernBertAttention {
        qkv: Linear::new(Tensor::cat(&[&zeros, &eye], 0)?, None),
        proj: Linear::new(eye, None),
        num_attention_heads: 1,
        attention_head_size: DIM,
        rotary_emb: Arc::new(RotaryEmbedding {
            cos: Tensor::ones((MAX_WIDTH, DIM / 2), dtype, device)?,
            sin: Tensor::zeros((MAX_WIDTH, DIM / 2), dtype, device)?,
            packed_cos_sin: Arc::new(LastUsedCache::new()),
        }),
    })
}

fn check_markers(
    output: Tensor,
    lengths: &[usize],
    local: bool,
    expansion: bool,
) -> Result<()> {
    let width = *lengths.iter().max().unwrap();
    assert_eq!(output.dims(), [lengths.len(), width, DIM]);
    let values = output.to_dtype(DType::F32)?.to_vec3::<f32>()?;
    for (rows, &len) in values.iter().zip(lengths) {
        for (q, row) in rows.iter().enumerate() {
            if q >= len && !expansion {
                assert!(row.iter().all(|x| x.to_bits() == 0));
                continue;
            }
            let mut visible = [0usize; DIM];
            for k in 0..len {
                if !local || q.abs_diff(k) <= 64 {
                    visible[k % DIM] += 1;
                }
            }
            let count = visible.iter().sum::<usize>();
            assert_ne!(count, 0);
            for (j, (&got, hits)) in row.iter().zip(visible).enumerate() {
                let want = hits as f32 / count as f32;
                // A BF16 rounding step can cost 1/256 relative. A masked
                // channel must stay exactly zero, even next to a long row.
                assert!(
                    (got - want).abs() <= want * 0.005,
                    "local={local} len={len} query={q} channel={j} got={got} expected={want}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an Ampere or newer CUDA GPU"]
fn flash_attends_exactly_the_allowed_keys() -> Result<()> {
    let device = &Device::new_cuda(0)?;
    for dtype in [DType::BF16, DType::F16] {
        let attention = uniform_attention(device, dtype)?;
        for width in [1usize, 48, 64, 65, 66, 96, 128, 129, 130, 300, MAX_WIDTH]
        {
            let lengths = [width, 1, width.min(65), width.div_ceil(2)];
            let batch = lengths.len();
            let mut hidden = vec![0f32; batch * width * DIM];
            for (i, &len) in lengths.iter().enumerate() {
                for k in 0..width {
                    let offset = (i * width + k) * DIM;
                    if k < len {
                        hidden[offset + k % DIM] = 1.;
                    } else {
                        // A single included padding key will be obvious.
                        hidden[offset..offset + DIM].fill(64.);
                    }
                }
            }
            let hidden = Tensor::from_vec(hidden, (batch, width, DIM), device)?
                .to_dtype(dtype)?;
            let packed = pack_varlen_bsd(&hidden, &lengths)?;
            let (seqlens, max_len) = cumulative_seqlens(&lengths, device)?;
            let positions = packed_position_ids(&lengths, device)?;
            let (all, _) = cumulative_seqlens(&[width; 4], device)?;
            for local in [true, false] {
                let window = flash_window(width, 128).filter(|_| local);
                let single = hidden.narrow(0, 0, 1)?;
                let uniform = attention.forward_unmasked(&single, window)?;
                check_markers(uniform, &[width], local, false)?;
                let output = attention.forward_varlen_fully_packed(
                    &packed, &positions, &lengths, &seqlens, max_len, window,
                )?;
                let restored =
                    unpack_varlen_bsd(&output, &lengths, width, device)?;
                check_markers(restored, &lengths, local, false)?;
                // Long local queries with unequal Q/K use the eager path.
                if window.is_none() {
                    let queries = attention.forward_query_varlen(
                        &hidden, &lengths, &all, &seqlens, max_len, window,
                    )?;
                    check_markers(queries, &lengths, local, true)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an Ampere or newer CUDA GPU"]
fn flash_applies_score_scale_once_on_each_path() -> Result<()> {
    let device = &Device::new_cuda(0)?;
    let (offsets, max) = cumulative_seqlens(&[2], device)?;
    let positions = packed_position_ids(&[2], device)?;
    for dtype in [DType::BF16, DType::F16] {
        let mut attn = uniform_attention(device, dtype)?;
        let eye = Tensor::eye(DIM, DType::F32, device)?.to_dtype(dtype)?;
        attn.qkv = Linear::new(Tensor::cat(&[&eye, &eye, &eye], 0)?, None);
        let hidden = (eye.narrow(0, 0, 2)? * 4.0)?.unsqueeze(0)?;
        let packed = hidden.squeeze(0)?;
        // Orthogonal vectors of length 4 give logits 16/sqrt(64) and 0.
        let expected = 4. / (1. + (-2f32).exp());
        for window in [None, Some(1)] {
            for output in [
                attn.forward_unmasked(&hidden, window)?,
                attn.forward_varlen_fully_packed(
                    &packed,
                    &positions,
                    &[2],
                    &offsets,
                    max,
                    window,
                )?
                .unsqueeze(0)?,
                attn.forward_query_varlen(
                    &hidden,
                    &[2],
                    &offsets,
                    &offsets,
                    max,
                    window,
                )?,
            ] {
                let values = output.to_dtype(DType::F32)?.to_vec3::<f32>()?;
                for (i, row) in values[0].iter().enumerate() {
                    assert!(
                        (row[i] - expected).abs() < 0.01,
                        "{dtype:?} row {i} got {}",
                        row[i]
                    );
                    assert!((row[1 - i] - (4. - expected)).abs() < 0.002);
                    assert!(row[2..].iter().all(|&v| v == 0.));
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an Ampere or newer CUDA GPU"]
fn masked_attention_rounds_only_after_softmax() -> Result<()> {
    let device = &Device::new_cuda(0)?;
    // The subtraction and exponential must also run in F32. A widened
    // sum alone does not recover a rounded intermediate probability.
    for dtype in [DType::BF16, DType::F16] {
        let raw = (0..257)
            .map(|i| -((i * 17 % 97) as f32) / 8.)
            .collect::<Vec<_>>();
        let inputs =
            Tensor::from_vec(raw, (1, 257), device)?.to_dtype(dtype)?;
        let reference =
            softmax_last_dim(&inputs.to_dtype(DType::F32)?)?.to_dtype(dtype)?;
        let actual = attention_softmax(&inputs)?;
        assert_eq!(actual.dtype(), dtype);
        let values =
            |t: Tensor| t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
        let differences = values(reference)?
            .iter()
            .zip(values(actual)?)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differences, 0, "{dtype:?} probabilities changed");
    }
    Ok(())
}
