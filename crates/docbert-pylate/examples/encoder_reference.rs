//! Export the public encoder's outputs for scripts/check-encoder-reference.py.
//! Use a local snapshot so both implementations read exactly the same files.
use std::{collections::HashMap, env, io, path::Path};

use anyhow::{Result, bail, ensure};
use candle_core::{DType, Device, safetensors};
use docbert_pylate::ColBERT;
use serde::Deserialize;

#[derive(Deserialize)]
struct Batch {
    name: String,
    query: bool,
    texts: Vec<String>,
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [snapshot, mode, output] = args.as_slice() else {
        bail!(
            "usage: encoder_reference SNAPSHOT cpu|cuda-f32|cuda-bf16|cuda-f16 OUTPUT"
        )
    };
    ensure!(Path::new(snapshot).is_dir(), "missing local snapshot");
    let (device, dtype) = match mode.as_str() {
        "cpu" => (Device::Cpu, DType::F32),
        "cuda-f32" => (Device::new_cuda(0)?, DType::F32),
        "cuda-bf16" => (Device::new_cuda(0)?, DType::BF16),
        "cuda-f16" => (Device::new_cuda(0)?, DType::F16),
        _ => bail!("unknown mode {mode}"),
    };
    let mut model: ColBERT = ColBERT::from(snapshot)
        .with_device(device)
        .with_dtype(dtype)
        .with_batch_size(4)
        .try_into()?;
    let batches: Vec<Batch> = serde_json::from_reader(io::stdin().lock())?;
    ensure!(!batches.is_empty(), "no batches");
    let mut outputs = HashMap::new();
    for batch in batches {
        let emb = if batch.query {
            model.encode(&batch.texts, true)?
        } else {
            let (emb, lengths) =
                model.encode_documents_with_lengths(&batch.texts)?;
            let lengths =
                lengths.into_iter().map(i64::from).collect::<Vec<_>>();
            let lengths = candle_core::Tensor::from_vec(
                lengths,
                batch.texts.len(),
                &Device::Cpu,
            )?;
            outputs.insert(format!("{}.lengths", batch.name), lengths);
            emb
        };
        let cpu = emb.to_device(&Device::Cpu)?.contiguous()?;
        ensure!(outputs.insert(batch.name, cpu).is_none(), "duplicate batch");
    }
    safetensors::save(&outputs, output)?;
    Ok(())
}
