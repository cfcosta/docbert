//! Analyze the encoder shapes of a fresh index. No forward pass is timed.
use std::{
    collections::{BTreeMap, HashSet},
    env,
    fs,
    path::Path,
};

use candle_core::Device;
use docbert_core::{
    chunking,
    embedding::EMBEDDING_SUBMISSION_BATCH_SIZE as SUBMISSION,
    model_manager::DEFAULT_ACCELERATED_EMBEDDING_BATCH_SIZE as BATCH,
    preparation,
};
use docbert_pylate::ColBERT;
use serde_json::json;

fn main() {
    let args: Vec<_> = env::args().collect();
    let mut config = chunking::resolve_config(&args[1]);
    config.model_id = "lightonai/GTE-ModernColBERT-v1".to_string();
    assert_eq!(config.document_length, Some(300));
    let mut model: ColBERT = ColBERT::from(&args[1])
        .with_device(Device::Cpu)
        .with_batch_size(BATCH)
        .try_into()
        .unwrap();
    // Walk the same relative Markdown paths as a fresh sync.
    let files: BTreeMap<String, String> =
        serde_json::from_slice(&fs::read(&args[2]).unwrap()).unwrap();
    let mut seen = HashSet::new();
    let mut chunks = Vec::new();
    for (path, text) in &files {
        let doc = preparation::filesystem("fixture", Path::new(path), text, 0);
        for plan in preparation::chunk_plan(&doc, &config) {
            if seen.insert(plan.chunk_doc_id) {
                chunks.push(plan.text);
            }
        }
    }
    let mut shapes = Vec::new();
    let mut groups = HashSet::new();
    let mut packed = 0usize;
    let mut dense = 0usize;
    let mut tokens = 0usize;
    let mut pooled = 0usize;
    for part in chunks.chunks(SUBMISSION) {
        let mut sizes: Vec<_> = model
            .document_token_lengths(part)
            .unwrap()
            .into_iter()
            .map(|n| n as usize)
            .collect();
        assert_eq!(sizes.len(), part.len());
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        let width = sizes[0];
        dense += sizes.len() * width * (128 + width);
        for &n in &sizes {
            assert!((1..=300).contains(&n));
            tokens += n;
            pooled += (n.div_ceil(2) + 1).min(n);
            packed += n * 128 + n * (n - 1) / 2;
        }
        let mut left = sizes.as_slice();
        while !left.is_empty() {
            // Same greedy token budget as ColBERT::encode_with_lengths.
            let count = left.len().min(BATCH * 300 / left[0]);
            let (batch, rest) = left.split_at(count);
            shapes.push((
                count,
                batch[0],
                batch.iter().sum::<usize>(),
                batch[0] == batch[count - 1],
            ));
            groups.insert(batch.to_vec());
            left = rest;
        }
    }
    let unique = shapes.iter().collect::<HashSet<_>>().len();
    let repeats = shapes.windows(2).filter(|p| p[0] == p[1]).count();
    println!(
        "{}",
        json!({
            "papers":files.len(), "chunks":chunks.len(), "tokens":tokens,
            "pooled_rows":pooled, "submission":SUBMISSION, "batch_size":BATCH,
            "batches":shapes.len(), "distinct_shapes":unique, "distinct_length_lists":groups.len(),
            "adjacent_repeats":repeats, "dense_bytes":dense*4, "packed_bytes":packed*4,
        })
    );
}
