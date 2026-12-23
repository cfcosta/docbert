//! Run this as an example in the pinned upstream pylate-rs checkout.
//! It implements the output contract of check-encoder-reference.py using
//! only the original public F32 API. See docs/cuda-audit.md.
use std::{collections::HashMap, env, io, path::Path};

use anyhow::{Result, bail, ensure};
use candle_core::{Device, Tensor, safetensors};
use pylate_rs::ColBERT;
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
        bail!("usage: upstream_reference SNAPSHOT cpu|cuda-f32 OUTPUT")
    };
    ensure!(Path::new(snapshot).is_dir(), "missing local snapshot");
    let device = match mode.as_str() {
        "cpu" => Device::Cpu,
        "cuda-f32" => Device::new_cuda(0)?,
        _ => bail!("upstream requires F32"),
    };
    let mut builder = ColBERT::from(snapshot)
        .with_device(device)
        .with_batch_size(4);
    // Upstream supports prefix overrides but ignores the optional
    // SentenceTransformers prompts. Keep its native behavior by default.
    if env::var("UPSTREAM_WITH_PROMPTS").as_deref() == Ok("1") {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(
                Path::new(snapshot).join("config_sentence_transformers.json"),
            )?)?;
        let prefix = |kind: &str| -> Result<String> {
            let marker = config[format!("{kind}_prefix")]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("missing {kind} prefix"))?;
            let prompt = config["prompts"][kind].as_str().unwrap_or_default();
            Ok(format!("{marker}{prompt}"))
        };
        builder = builder
            .with_query_prefix(prefix("query")?)
            .with_document_prefix(prefix("document")?);
    }
    let mut model: ColBERT = builder.try_into()?;
    let batches: Vec<Batch> = serde_json::from_reader(io::stdin().lock())?;
    ensure!(!batches.is_empty(), "no batches");
    let mut outputs = HashMap::new();
    for batch in batches {
        // Upstream concatenates the outputs of each internal batch along
        // axis 0 even when the widths differ. Call the original method on
        // at most four texts at once and pad only the returned tensors.
        let parts = batch
            .texts
            .chunks(4)
            .map(|chunk| -> Result<Tensor> {
                Ok(model.encode(chunk, batch.query)?.to_device(&Device::Cpu)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let width = parts.iter().map(|p| p.dims()[1]).max().unwrap_or(0);
        ensure!(width > 0, "empty batch");
        let mut padded = Vec::new();
        let mut lengths = Vec::new();
        for part in parts {
            let (n, w, dim) = part.dims3()?;
            if !batch.query {
                // The original API exposes no lengths. Infer them from
                // exact zero padding, then check against the tokenizer
                // lengths and row norms in the independent Python driver.
                let values = part.flatten_all()?.to_vec1::<f32>()?;
                for doc in values.chunks_exact(w * dim) {
                    let len = doc
                        .chunks_exact(dim)
                        .take_while(|row| row.iter().any(|&v| v != 0.0))
                        .count();
                    ensure!(doc[len * dim..].iter().all(|&v| v == 0.0));
                    lengths.push(len as i64);
                }
            }
            padded.push(if w < width {
                let pad = Tensor::zeros(
                    (n, width - w, dim),
                    part.dtype(),
                    &Device::Cpu,
                )?;
                Tensor::cat(&[part, pad], 1)?
            } else {
                part
            });
        }
        if !batch.query {
            let lens =
                Tensor::from_vec(lengths, batch.texts.len(), &Device::Cpu)?;
            outputs.insert(format!("{}.lengths", batch.name), lens);
        }
        let data = Tensor::cat(&padded, 0)?.contiguous()?;
        ensure!(
            outputs.insert(batch.name, data).is_none(),
            "duplicate batch"
        );
    }
    safetensors::save(&outputs, output)?;
    Ok(())
}
