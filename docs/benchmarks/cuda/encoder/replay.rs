//! Isolated GTE BF16 query experiment. Build only in a disposable copy.
//! See README.md in docs/benchmarks/cuda/encoder.
use std::{env, fs, time::Instant};

use candle_core::{
    DType,
    Device,
    Tensor,
    cuda_backend::cudarc::driver::{CudaGraph, sys},
};

use super::{ModernBert, cumulative_seqlens, flash_window};
use crate::{
    BaseModel,
    ColBERT,
    model::{TokenizedBatch, normalize_mask_and_truncate_right_padded},
};

const WIDTH: usize = 48;
const DIM: usize = 128;

struct Slot {
    graph: CudaGraph,
    batch: TokenizedBatch,
    lengths: Tensor,
    output: Tensor,
}

// Keep all projection and query dimensions unchanged. For one sequence,
// the leading K and V addresses and strides do not depend on length.
// FlashAttention reads the actual end from lengths[1] on the device.
fn run_padded(
    model: &ModernBert,
    ids: &Tensor,
    lengths: &Tensor,
) -> candle_core::Result<Tensor> {
    assert!(model.can_use_flash());
    assert_eq!(ids.dims2()?, (1, WIDTH));
    assert!(flash_window(WIDTH, model.local_attention_size).is_none());
    let mut xs = ids.apply(&model.word_embeddings)?.apply(&model.norm)?;
    let (q, _) = cumulative_seqlens(&[WIDTH], xs.device())?;
    let mut pending = None;
    for layer in &model.layers {
        let (residual, mlp) = layer.forward_query_varlen(
            &xs,
            pending.as_ref(),
            &[WIDTH],
            &q,
            lengths,
            WIDTH,
            None,
        )?;
        xs = residual;
        pending = Some(mlp);
    }
    Ok(crate::residual_norm_cuda::add_and_normalize(
        &xs,
        &pending.unwrap(),
        &model.final_norm,
    )?
    .1)
}

fn replay(
    model: &mut ColBERT,
    slot: &mut Option<Slot>,
    texts: &[String],
) -> candle_core::Result<Tensor> {
    let batch = model.tokenize(texts, true).unwrap();
    let n = batch.max_valid_len;
    assert!((1..=WIDTH).contains(&n));
    let BaseModel::ModernBert(encoder) = &model.model else {
        panic!("GTE only")
    };
    if n == WIDTH {
        let hidden = encoder.forward_unmasked(&batch.token_ids)?;
        return normalize_mask_and_truncate_right_padded(
            &model.project(&hidden)?,
            &batch.attention_mask,
            n,
        );
    }

    let lengths = Tensor::from_vec(vec![0u32, n as u32], 2, &model.device)?;
    let cached = if let Some(existing) = slot.as_ref() {
        existing.batch.token_ids.slice_set(&batch.token_ids, 0, 0)?;
        existing
            .batch
            .attention_mask
            .slice_set(&batch.attention_mask, 0, 0)?;
        existing.lengths.slice_set(&lengths, 0, 0)?;
        existing
    } else {
        let dev = model.device.as_cuda_device()?;
        let stream = dev.cuda_stream();
        let output = Tensor::zeros((1, WIDTH, DIM), DType::F32, &model.device)?;
        let run = || -> candle_core::Result<()> {
            let hidden = run_padded(encoder, &batch.token_ids, &lengths)?;
            let out = normalize_mask_and_truncate_right_padded(
                &model.project(&hidden)?,
                &batch.attention_mask,
                WIDTH,
            )?;
            output.slice_set(&out, 0, 0)
        };
        // Warm constant metadata before capture. Only the three buffers
        // updated above supply query-specific data.
        let _params = dev.enable_cuda_graph_htod_cache();
        run()?;
        stream.synchronize().unwrap();
        stream
            .begin_capture(
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .unwrap();
        let result = run();
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        result?;
        slot.insert(Slot {
            graph: graph.unwrap().unwrap(),
            batch,
            lengths,
            output,
        })
    };
    cached.graph.launch().unwrap();
    // No caller can see its result overwritten by the next replay.
    cached.output.copy()?.narrow(1, 0, n)
}

pub fn run() {
    let args: Vec<_> = env::args().collect();
    let texts: Vec<String> =
        serde_json::from_slice(&fs::read(&args[2]).unwrap()).unwrap();
    let graph = match args[3].as_str() {
        "eager" => false,
        "graph" => true,
        _ => panic!("expected eager or graph"),
    };
    let device = Device::new_cuda(0).unwrap();
    let mut model: ColBERT = ColBERT::from(&args[1])
        .with_device(device.clone())
        .with_batch_size(64)
        .try_into()
        .unwrap();
    assert_eq!(model.dtype, DType::BF16);
    assert_eq!(model.query_length, WIDTH);
    assert!(!model.do_query_expansion && model.query_prompt.is_empty());
    // Both sides warm the stock encoder once. Include capture in pass one.
    drop(model.encode(&texts[..1], true).unwrap());
    device.synchronize().unwrap();
    let mut slot = None;
    let mut samples = Vec::new();
    let mut bytes = Vec::new();
    let mut sizes = Vec::new();
    for _ in 0..2 {
        let mut times = Vec::new();
        let mut rows = Vec::new();
        for text in &texts {
            let t = Instant::now();
            let row = if graph {
                replay(&mut model, &mut slot, std::slice::from_ref(text))
                    .unwrap()
            } else {
                model.encode(std::slice::from_ref(text), true).unwrap()
            };
            device.synchronize().unwrap();
            times.push(t.elapsed().as_nanos() as u64);
            rows.push(row);
        }
        let mut dump = Vec::new();
        sizes.clear();
        for row in rows {
            let (b, n, d) = row.dims3().unwrap();
            assert!(b == 1 && d == DIM && (1..=WIDTH).contains(&n));
            sizes.push(n);
            dump.extend((n as u32).to_le_bytes());
            for x in row.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
                assert!(x.is_finite());
                dump.extend(x.to_le_bytes());
            }
        }
        if samples.is_empty() {
            bytes = dump;
        } else {
            assert!(bytes == dump, "passes differ");
        }
        samples.push(times);
    }
    assert_eq!(graph, slot.is_some());
    fs::write(&args[4], bytes).unwrap();
    println!(
        "{}",
        serde_json::json!({"ns":samples,"lengths":sizes,"graph":slot.is_some()})
    );
}
