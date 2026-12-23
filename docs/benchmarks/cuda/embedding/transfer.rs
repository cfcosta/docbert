//! Isolated transfer probe for a disposable copy of docbert-core.
//! Compare against the original dense readback and an independent row-major walk.
use std::{
    collections::{BTreeMap, HashSet},
    env,
    fs,
    path::Path,
    time::Instant,
};

use candle_core::{Storage, Tensor};
use serde_json::json;

use super::{
    EMBEDDING_SUBMISSION_BATCH_SIZE,
    ModelManager,
    PoolInputs,
    cuda,
    tensor_to_flat_f32,
};
use crate::{chunking, preparation};

// A third arm isolates the benefit of keeping the first host allocation
// from the benefit of skipping unused elements and validating on device.
fn direct(t: &Tensor) -> Vec<f32> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(s) = &*storage else {
        panic!("CUDA only")
    };
    let (a, b) = layout.contiguous_offsets().unwrap();
    let slice = s.as_cuda_slice::<f32>().unwrap().slice(a..b);
    let out = s.device.clone_dtoh(&slice).unwrap();
    assert!(out.iter().all(|x| x.is_finite()));
    out
}

#[test]
#[ignore = "full corpus, Ampere+ CUDA and pinned GTE weights"]
fn measure_ward_transfer() {
    let path = env::var("DOCBERT_MODEL").unwrap();
    let mut config = chunking::resolve_config(&path);
    config.model_id = "lightonai/GTE-ModernColBERT-v1".into();
    assert_eq!(config.document_length, Some(300));
    let mut model =
        ModelManager::with_model_id(path).with_embedding_batch_size(64);
    let info = model.runtime_config().unwrap();
    assert_eq!(info.embedding_dtype, "bf16");
    assert_eq!(info.device, "cuda");
    assert_eq!(info.document_length, 300);

    let files: BTreeMap<String, String> = serde_json::from_slice(
        &fs::read(env::var("DOCBERT_BENCH_PAPERS").unwrap()).unwrap(),
    )
    .unwrap();
    let mut chunks = Vec::new();
    let mut seen = HashSet::new();
    for (name, text) in &files {
        let doc = preparation::filesystem("fixture", Path::new(name), text, 0);
        for chunk in preparation::chunk_plan(&doc, &config) {
            if seen.insert(chunk.chunk_doc_id) {
                chunks.push(chunk.text);
            }
        }
    }

    let compare_direct = env::var("DOCBERT_BENCH_DIRECT").as_deref() == Ok("1");
    let mut rows = Vec::new();
    for (number, part) in
        chunks.chunks(EMBEDDING_SUBMISSION_BATCH_SIZE).enumerate()
    {
        let (x, lengths) = model.encode_documents_with_lengths(part).unwrap();
        let (batch, width, dim) = x.dims3().unwrap();
        assert_eq!((batch, dim), (lengths.len(), 128));
        let y = x
            .matmul(&x.transpose(1, 2).unwrap().contiguous().unwrap())
            .unwrap();
        x.device().synchronize().unwrap();
        let run = |compact, skip_clone| {
            let start = Instant::now();
            let data = if compact {
                cuda::pack(&x, &y, &lengths)
                    .unwrap()
                    .expect("packing did not run")
            } else if skip_clone {
                PoolInputs::Padded {
                    embeddings: direct(&x),
                    dots: direct(&y),
                    stride: width,
                }
            } else {
                PoolInputs::Padded {
                    embeddings: tensor_to_flat_f32(&x).unwrap(),
                    dots: tensor_to_flat_f32(&y).unwrap(),
                    stride: width,
                }
            };
            x.device().synchronize().unwrap();
            (start.elapsed().as_nanos() as u64, data)
        };
        if number == 0 {
            drop(run(false, false));
            drop(run(true, false));
            if compare_direct {
                drop(run(false, true));
            }
        }
        // Two orders per submission. Alternate whether the identical-code
        // control or the actual candidate goes first.
        let mut expected = None;
        let mut record = json!({"lengths":lengths, "padded":width});
        let mut comparisons = if number % 2 == 0 {
            vec!["control_ns", "packed_ns"]
        } else {
            vec!["packed_ns", "control_ns"]
        };
        if compare_direct {
            comparisons.push("direct_ns");
            comparisons.rotate_left(number % 3);
        }
        for comparison in comparisons {
            let mut times = Vec::new();
            for side in if number % 2 == 0 { b"abba" } else { b"baab" } {
                let (elapsed, data) = run(
                    comparison != "control_ns" && *side == b'b',
                    comparison == "direct_ns",
                );
                times.push(elapsed);
                // No verification or deallocation is timed. Include document
                // lengths, all vector bits and the ordered upper triangle.
                let mut hash = blake3::Hasher::new();
                hash.update(bytemuck::cast_slice(&lengths));
                match data {
                    PoolInputs::Padded {
                        embeddings, dots, ..
                    } => {
                        for (i, &len) in lengths.iter().enumerate() {
                            let n = len as usize;
                            let start = i * width * dim;
                            hash.update(bytemuck::cast_slice(
                                &embeddings[start..start + n * dim],
                            ));
                            for r in 0..n {
                                let offset = (i * width + r) * width;
                                hash.update(bytemuck::cast_slice(
                                    &dots[offset + r + 1..offset + n],
                                ));
                            }
                        }
                    }
                    PoolInputs::Packed { values, offsets } => {
                        let mut start = 0;
                        for (i, &len) in lengths.iter().enumerate() {
                            assert_eq!(offsets[i], start);
                            let n = len as usize;
                            start += n * dim + n * n.saturating_sub(1) / 2;
                        }
                        assert_eq!(offsets[batch], start);
                        assert_eq!(values.len(), start);
                        hash.update(bytemuck::cast_slice(&values));
                    }
                }
                let value = hash.finalize();
                assert_eq!(*expected.get_or_insert(value), value);
            }
            record[comparison] = json!(times);
        }
        record["blake3"] = json!(expected.unwrap().to_hex().to_string());
        rows.push(record);
    }
    fs::write(
        env::var("DOCBERT_BENCH_OUT").unwrap(),
        serde_json::to_vec(&rows).unwrap(),
    )
    .unwrap();
}
