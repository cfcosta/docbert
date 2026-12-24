//! Encoding speed + parity harness for optimization experiments.
//!
//! Measures `ColBERT::encode` document throughput on the production
//! model (`lightonai/GTE-ModernColBERT-v1`) with a deterministic
//! corpus of varied-length documents (the production indexing path is
//! varied-length, so this exercises the varlen/packed code paths, not
//! just the uniform fast path). Also supports dumping embeddings to a
//! file and comparing a later run against that dump, so optimization
//! experiments can prove numerical parity.
//! With `--queries`, dumps and comparisons use query embeddings instead.
//!
//! Usage:
//!   encode_speed [--batch-size N] [--docs N] [--repeats N]
//!                [--dtype f32|f16|bf16] [--uniform] [--queries]
//!                [--cpu] [--model SNAPSHOT_DIR]
//!                [--timed-corpus] [--dump PATH | --compare PATH [--exact]]
//!
//! With --timed-corpus, compare every measured document repetition
//! or capture all individual queries after stopping their timers. --exact requires matching shapes,
//! lengths and every output bit (including padding and signed zeros).
//!
//! Prints raw samples in measurement order and their latency percentiles.
//! The unit is one corpus for wall_ms and one request for query_ms.
//!
//! The parity corpus is 64 fixed documents. On CUDA, ModernBERT
//! half-precision documents exercise the sorted varlen/flash path and
//! `--batch-size` still controls how the corpus splits into token
//! budget batches (64 = one batch, 16 = four), so compare at several
//! sizes. Dump a ground-truth reference with `--cpu --dtype f32
//! --dump`, then compare GPU runs against it.

use std::{env, fs, time::Instant};

use candle_core::{DType, Device, Tensor};
use docbert_pylate::ColBERT;

const QUERY_COUNT: usize = 32;
const MODEL_ID: &str = "lightonai/GTE-ModernColBERT-v1";

fn add_timings(result: &mut serde_json::Value, name: &str, samples: &[f64]) {
    let n = samples.len();
    assert!(n > 0);
    result[name] = serde_json::json!(samples);
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[(n - 1) / 2].midpoint(sorted[n / 2]);
    result[format!("{name}_min")] = sorted[0].into();
    result[format!("{name}_p50")] = median.into();
    result[format!("{name}_p95")] = sorted[n * 95 / 100].into();
    // Nearest-rank p99 and the actual maximum, even for small samples.
    result[format!("{name}_p99")] = sorted[n - 1 - n / 100].into();
    result[format!("{name}_p100")] = sorted[n - 1].into();
}

/// Deterministic xorshift so corpora are identical across runs/builds.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() as usize) % (hi - lo).max(1)
    }
}

const WORDS: &[&str] = &[
    "retrieval",
    "embedding",
    "tensor",
    "kernel",
    "attention",
    "gradient",
    "index",
    "query",
    "document",
    "cluster",
    "residual",
    "quantization",
    "throughput",
    "latency",
    "pipeline",
    "batch",
    "token",
    "vector",
    "similarity",
    "pooling",
];

/// Build `count` documents. Varied mode samples target token lengths
/// in [24, 320] (production chunks vary widely and often exceed the
/// model's 300-token document_length, exercising truncation); uniform
/// mode fixes ~300 tokens like the criterion bench.
fn build_corpus(count: usize, uniform: bool) -> Vec<String> {
    let mut rng = Rng(0x00C0FFEE);
    (0..count)
        .map(|i| {
            let target_tokens = if uniform { 300 } else { rng.range(24, 320) };
            // ~1.3 words per token for this vocab; overshoot slightly,
            // truncation trims the rest.
            let n_words = target_tokens * 3 / 4 + 4;
            let mut s = format!("Document {i}.");
            for _ in 0..n_words {
                s.push(' ');
                s.push_str(WORDS[rng.range(0, WORDS.len())]);
            }
            s
        })
        .collect()
}

fn build_queries(count: usize) -> Vec<String> {
    let mut rng = Rng(0xBADC0DE5);
    (0..count)
        .map(|i| {
            let mut s = format!("query {i}");
            for _ in 0..rng.range(3, 9) {
                s.push(' ');
                s.push_str(WORDS[rng.range(0, WORDS.len())]);
            }
            s
        })
        .collect()
}

struct Dump {
    dims: (usize, usize, usize),
    lengths: Vec<u32>,
    data: Vec<f32>,
}

fn validate(dims: (usize, usize, usize), lengths: &[u32], data: &[f32]) {
    let (b, t, d) = dims;
    assert!(b > 0 && t > 0 && d > 0);
    assert_eq!(lengths.len(), b);
    assert_eq!(data.len(), b * t * d);
    assert!(data.iter().all(|x| x.is_finite()), "non-finite embedding");
    for (i, &len) in lengths.iter().enumerate() {
        assert!(
            (1..=t).contains(&(len as usize)),
            "invalid length for row {i}"
        );
        let padding = &data[(i * t + len as usize) * d..(i + 1) * t * d];
        assert!(
            padding.iter().all(|&x| x == 0.),
            "nonzero padding in row {i}"
        );
    }
}

impl Dump {
    fn capture(emb: &Tensor, lengths: Vec<u32>) -> Self {
        let dims = emb.dims3().expect("3d embeddings");
        let data = emb
            .to_dtype(DType::F32)
            .expect("dtype")
            .flatten_all()
            .expect("flatten")
            .to_vec1()
            .expect("to_vec1");
        validate(dims, &lengths, &data);
        Self {
            dims,
            lengths,
            data,
        }
    }

    fn same_bits(&self, other: &Self) -> bool {
        self.dims == other.dims
            && self.lengths == other.lengths
            && self.data.len() == other.data.len()
            && self
                .data
                .iter()
                .zip(&other.data)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

fn write_dump(path: &str, output: &Dump) {
    let (b, t, d) = output.dims;
    let lengths = &output.lengths;
    let data = &output.data;
    let mut bytes = Vec::with_capacity(24 + lengths.len() * 4 + data.len() * 4);
    for v in [b as u64, t as u64, d as u64] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for l in lengths {
        bytes.extend_from_slice(&l.to_le_bytes());
    }
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).expect("write dump");
}

fn read_dump(path: &str) -> Dump {
    let bytes = fs::read(path).expect("read dump");
    let u64_at = |o: usize| {
        u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()) as usize
    };
    let (b, t, d) = (u64_at(0), u64_at(8), u64_at(16));
    let expected_size = b
        .checked_mul(t)
        .and_then(|v| v.checked_mul(d))
        .and_then(|v| v.checked_add(b))
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(24));
    assert_eq!(
        expected_size,
        Some(bytes.len()),
        "dump payload size mismatch"
    );
    let mut off = 24;
    let mut lengths = Vec::with_capacity(b);
    for _ in 0..b {
        lengths
            .push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        off += 4;
    }
    let mut data = Vec::with_capacity(b * t * d);
    while off < bytes.len() {
        data.push(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        off += 4;
    }
    validate((b, t, d), &lengths, &data);
    Dump {
        dims: (b, t, d),
        lengths,
        data,
    }
}

/// Per-valid-token cosine similarity between current embeddings and a
/// reference dump, plus MaxSim score deltas for synthetic queries.
fn compare_with_dump(
    reference: &Dump,
    current: &Dump,
    model: &ColBERT,
    queries: Option<&Tensor>,
    exact: bool,
) -> serde_json::Value {
    let (b, t, d) = current.dims;
    let (rb, rt, rd) = reference.dims;
    assert_eq!((b, d), (rb, rd), "batch/dim mismatch vs reference");
    assert_eq!(current.lengths, reference.lengths, "token length mismatch");
    let lengths = &current.lengths;
    let cur = &current.data;
    let identical = current.same_bits(reference);
    if exact {
        assert!(identical, "output differs from reference dump");
    }
    let mut min_cos = 1f64;
    let mut sum_cos = 0f64;
    let mut max_abs = 0f32;
    let mut n_tokens = 0usize;
    for (i, &len) in lengths.iter().enumerate() {
        for j in 0..len as usize {
            let cur_row = &cur[(i * t + j) * d..(i * t + j + 1) * d];
            let ref_row =
                &reference.data[(i * rt + j) * d..(i * rt + j + 1) * d];
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (&a, &r) in cur_row.iter().zip(ref_row) {
                max_abs = max_abs.max((a - r).abs());
                let (a, r) = (f64::from(a), f64::from(r));
                dot += a * r;
                na += a * a;
                nb += r * r;
            }
            // The query batch API returns no lengths. Right padding in
            // non-expanding models is zero in both runs and has no angle.
            if queries.is_none() && na == 0. && nb == 0. {
                continue;
            }
            assert!(na > 0. && nb > 0., "zero embedding at {i}/{j}");
            let cos = dot / (na.sqrt() * nb.sqrt());
            min_cos = min_cos.min(cos);
            sum_cos += cos;
            n_tokens += 1;
        }
    }
    assert!(n_tokens > 0);
    let mut comparison = serde_json::json!({
        "bit_identical": identical,
        "compared_tokens": n_tokens,
        "min_token_cosine": min_cos,
        "mean_token_cosine": sum_cos / n_tokens as f64,
        "max_abs_diff": max_abs,
    });
    let Some(queries) = queries else {
        return comparison;
    };

    // MaxSim deltas: score every query against every doc with both
    // embedding sets; report the largest absolute score difference and
    // whether any per-query ranking of the top document changed.
    let device = Device::Cpu;
    let ref_emb =
        Tensor::from_vec(reference.data.clone(), (rb, rt, rd), &device)
            .expect("ref tensor");
    let cur_emb =
        Tensor::from_slice(cur, (b, t, d), &device).expect("cur tensor");
    let queries = queries
        .to_dtype(candle_core::DType::F32)
        .expect("dtype")
        .to_device(&device)
        .expect("to cpu");
    // Exclude document padding before max. Zero is greater than a
    // negative dot product and would otherwise change the winner.
    let scores = |docs: &Tensor| -> anyhow::Result<Vec<Vec<f32>>> {
        let (_, width, _) = docs.dims3()?;
        let mask = lengths
            .iter()
            .flat_map(|&len| {
                (0..width).map(move |t| {
                    if t < len as usize {
                        0f32
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect::<Vec<_>>();
        let mask = Tensor::from_vec(mask, (1, b, 1, width), &device)?;
        Ok(model
            .raw_similarity(&queries, docs)?
            .broadcast_add(&mask)?
            .max(3)?
            .sum(2)?
            .to_vec2()?)
    };
    let ref_scores = scores(&ref_emb).expect("ref maxsim");
    let cur_scores = scores(&cur_emb).expect("cur maxsim");
    let mut max_score_delta = 0f32;
    let mut top1_changes = 0usize;
    // For every flipped query, how far apart the two contenders were in
    // the *reference* scores. Flips with margins below max_maxsim_delta
    // are ties the reference itself can't rank reliably.
    let mut top1_flip_margins = Vec::new();
    for (rq, cq) in ref_scores.iter().zip(&cur_scores) {
        for (r, c) in rq.iter().zip(cq) {
            assert!(r.is_finite() && c.is_finite(), "non-finite MaxSim");
            max_score_delta = max_score_delta.max((r - c).abs());
        }
        let top = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap()
        };
        let (ref_top, cur_top) = (top(rq), top(cq));
        if ref_top != cur_top {
            top1_changes += 1;
            top1_flip_margins.push(rq[ref_top] - rq[cur_top]);
        }
    }

    let scores = serde_json::json!({
        "max_maxsim_delta": max_score_delta,
        "top1_changes": top1_changes,
        "top1_flip_margins": top1_flip_margins,
        "n_queries": ref_scores.len(),
    });
    comparison
        .as_object_mut()
        .unwrap()
        .extend(scores.as_object().unwrap().clone());
    comparison
}

fn main() {
    let args: Vec<String> = env::args().collect();
    for arg in args.iter().skip(1).filter(|arg| arg.starts_with("--")) {
        match arg.as_str() {
            "--batch-size" | "--docs" | "--repeats" | "--dtype"
            | "--uniform" | "--queries" | "--cpu" | "--model"
            | "--timed-corpus" | "--dump" | "--compare" | "--exact" => (),
            _ => panic!("unknown argument {arg}"),
        }
    }
    let flag = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).map(|i| {
            args.get(i + 1)
                .unwrap_or_else(|| panic!("missing value for {name}"))
                .clone()
        })
    };
    let has = |name: &str| args.iter().any(|a| a == name);

    let batch_size: usize = flag("--batch-size")
        .map(|v| v.parse().unwrap())
        .unwrap_or(64);
    let n_docs: usize =
        flag("--docs").map(|v| v.parse().unwrap()).unwrap_or(256);
    let repeats: usize =
        flag("--repeats").map(|v| v.parse().unwrap()).unwrap_or(5);
    let uniform = has("--uniform");
    let bench_queries = has("--queries");
    let dump_path = flag("--dump");
    let compare_path = flag("--compare");
    let dtype = flag("--dtype").map(|v| match v.as_str() {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        other => panic!("--dtype must be f32, f16, or bf16 (got {other})"),
    });

    let exact = has("--exact");
    let timed = has("--timed-corpus");
    assert!(batch_size > 0 && repeats > 0 && n_docs > 0);
    assert!(
        !exact || compare_path.is_some(),
        "--exact needs --compare PATH"
    );
    assert!(
        compare_path.is_none() || dump_path.is_none(),
        "choose --dump or --compare"
    );
    let model_id = flag("--model").unwrap_or_else(|| MODEL_ID.to_string());
    let device = if has("--cpu") {
        Device::Cpu
    } else {
        Device::new_cuda(0).expect("CUDA device 0 required")
    };
    let mut builder = ColBERT::from(&model_id)
        .with_device(device)
        .with_batch_size(batch_size);
    if let Some(dtype) = dtype {
        builder = builder.with_dtype(dtype);
    }
    let mut model: ColBERT = builder
        .try_into()
        .expect("load model (needs GTE-ModernColBERT-v1 in HF cache)");

    let device = model.device.clone();
    let corpus = build_corpus(n_docs, uniform);
    let lengths = model
        .document_token_lengths(&corpus)
        .expect("token lengths");
    let total_tokens: u64 = lengths.iter().map(|&l| l as u64).sum();

    // Warmup (also builds cached masks/positions).
    let _ = model
        .encode(&corpus[..n_docs.min(64)], false)
        .expect("warmup");
    device.synchronize().expect("sync");

    #[cfg(feature = "cuda")]
    let before = model.cuda_document_pairs();
    let capture = timed && (dump_path.is_some() || compare_path.is_some());
    let mut measured_docs: Option<Dump> = None;
    let mut measured_queries = vec![];
    let mut wall_ms = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        let (out, valid) = model
            .encode_documents_with_lengths(&corpus)
            .expect("encode");
        device.synchronize().expect("sync");
        wall_ms.push(start.elapsed().as_secs_f64() * 1e3);
        if capture && !bench_queries {
            // Copy after stopping the clock. Keep just one reference on
            // the host, and reject any divergent measured iteration.
            assert_eq!(valid, lengths);
            let sample = Dump::capture(&out, valid);
            if let Some(previous) = measured_docs.as_ref() {
                assert!(previous.same_bits(&sample), "document repeats differ");
            } else {
                measured_docs = Some(sample);
            }
        }
    }
    let best = wall_ms.iter().cloned().fold(f64::INFINITY, f64::min);
    let mean = wall_ms.iter().sum::<f64>() / wall_ms.len() as f64;

    let mut result = serde_json::json!({
        "model": model_id,
        "device": format!("{:?}", device.location()),
        "dtype": format!("{:?}", model.dtype).to_ascii_lowercase(),
        "batch_size": batch_size,
        "docs": n_docs,
        "uniform": uniform,
        "checked_samples": if capture {
            if bench_queries { QUERY_COUNT } else { repeats }
        } else { 0 },
        "total_valid_tokens": total_tokens,
        "repeats": repeats,
        "wall_ms_best": best,
        "wall_ms_mean": mean,
        "docs_per_sec_best": n_docs as f64 / (best / 1e3),
        "tokens_per_sec_best": total_tokens as f64 / (best / 1e3),
    });
    add_timings(&mut result, "wall_ms", &wall_ms);
    #[cfg(feature = "cuda")]
    {
        result["cuda_document_pairs"] =
            (model.cuda_document_pairs() - before).into();
    }

    if bench_queries {
        let queries = build_queries(QUERY_COUNT);
        // One-at-a-time, like interactive search.
        let _ = model.encode(&queries[..1], true).expect("warmup q");
        device.synchronize().expect("sync");
        let mut q_ms = Vec::with_capacity(queries.len());
        for q in &queries {
            let start = Instant::now();
            let out = model.encode(std::slice::from_ref(q), true).expect("q");
            device.synchronize().expect("sync");
            q_ms.push(start.elapsed().as_secs_f64() * 1e3);
            if capture {
                measured_queries.push(out);
            }
        }
        add_timings(&mut result, "query_ms", &q_ms);
    }

    if dump_path.is_some() || compare_path.is_some() {
        // Fixed parity corpora, independent of --docs. Query expansion rows
        // participate in MaxSim, so query dumps include every padded row.
        let output = if bench_queries && timed {
            let rows = measured_queries;
            let lengths: Vec<u32> =
                rows.iter().map(|q| q.dim(1).unwrap() as u32).collect();
            let width = *lengths.iter().max().unwrap();
            let padded: Vec<_> = rows
                .iter()
                .zip(&lengths)
                .map(|(q, &len)| {
                    q.pad_with_zeros(1, 0, (width - len) as usize).unwrap()
                })
                .collect();
            Dump::capture(&Tensor::cat(&padded, 0).unwrap(), lengths)
        } else if bench_queries {
            let emb = model
                .encode(&build_queries(QUERY_COUNT), true)
                .expect("parity queries");
            let (batch, tokens, _) = emb.dims3().expect("3d query embeddings");
            Dump::capture(&emb, vec![tokens as u32; batch])
        } else if timed {
            measured_docs.expect("missing timed documents")
        } else {
            let (emb, lengths) = model
                .encode_documents_with_lengths(&build_corpus(64, false))
                .expect("parity encode");
            Dump::capture(&emb, lengths)
        };
        if let Some(path) = dump_path {
            write_dump(&path, &output);
            result["dumped"] = path.into();
        } else if let Some(path) = compare_path {
            let queries = if bench_queries {
                None
            } else {
                Some(
                    model
                        .encode(&build_queries(16), true)
                        .expect("parity queries"),
                )
            };
            let reference = read_dump(&path);
            result["parity"] = compare_with_dump(
                &reference,
                &output,
                &model,
                queries.as_ref(),
                exact,
            );
        }
    }

    println!("{}", serde_json::to_string_pretty(&result).expect("json"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_preserve_order_and_include_the_slowest_call() {
        let mut result = serde_json::json!({});
        let samples: Vec<_> = (1..=100).rev().map(f64::from).collect();
        add_timings(&mut result, "query_ms", &samples);
        assert_eq!(result["query_ms"], serde_json::json!(samples));
        assert_eq!(result["query_ms_p50"], 50.5);
        assert_eq!(result["query_ms_p99"], 99.);
        assert_eq!(result["query_ms_p100"], 100.);
        add_timings(&mut result, "wall_ms", &[1.5]);
        assert_eq!(result["wall_ms_p50"], 1.5);
        assert_eq!(result["wall_ms_p99"], 1.5);
        assert_eq!(result["wall_ms_p100"], 1.5);
    }

    #[test]
    fn exact_comparison_includes_padding_and_lengths() {
        let mut sample = Dump {
            dims: (1, 2, 1),
            lengths: vec![1],
            data: vec![1., 0.],
        };
        let expected = Dump::capture(
            &Tensor::from_slice(&sample.data, sample.dims, &Device::Cpu)
                .unwrap(),
            sample.lengths.clone(),
        );
        assert!(expected.same_bits(&sample));
        sample.data[1] = -0.;
        assert!(!expected.same_bits(&sample));
        sample.data[1] = 0.;
        sample.lengths[0] = 2;
        assert!(!expected.same_bits(&sample));
    }
}
