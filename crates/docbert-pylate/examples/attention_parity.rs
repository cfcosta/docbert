//! Path-isolation parity gate for the ModernBERT attention paths.
//!
//! Feeds identical random token ids through the eager masked
//! reference (`forward`) and each CUDA fast path (`forward_unmasked`,
//! `forward_varlen_padded`) and reports per-case deltas over the
//! valid tokens. Cases cover the uniform/ragged × short/long (sliding
//! window inactive/active) matrix.
//!
//! The F32 semantic gate compares CUDA to an eager CPU model on the
//! same IDs. The F32 path must never silently use F16 attention.
//! BF16 uses the eager BF16 CUDA trunk as a diagnostic. Layer rounding
//! accumulates on random IDs, so the flash window also has an analytic
//! single-layer test, independent of the full encoder.
//!
//! Usage: attention_parity [--dtype f32|bf16] [--model SNAPSHOT_DIR]
//!        (requires CUDA and the HF model cache)

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use docbert_pylate::modernbert::{Config, ModernBert};

const MODEL_ID: &str = "lightonai/GTE-ModernColBERT-v1";

/// Deterministic xorshift so inputs are identical across runs/builds.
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

fn token_batch(
    rng: &mut Rng,
    lens: &[usize],
    device: &Device,
) -> (Tensor, Tensor) {
    let batch = lens.len();
    let seq_len = lens.iter().copied().max().unwrap_or(1);
    let mut ids = Vec::with_capacity(batch * seq_len);
    let mut mask = Vec::with_capacity(batch * seq_len);
    for &len in lens {
        for pos in 0..seq_len {
            // Stay inside the vocab, away from special tokens.
            ids.push(if pos < len {
                rng.range(1000, 20000) as u32
            } else {
                0
            });
            mask.push(u32::from(pos < len));
        }
    }
    (
        Tensor::from_vec(ids, (batch, seq_len), device).expect("ids"),
        Tensor::from_vec(mask, (batch, seq_len), device).expect("mask"),
    )
}

/// Max abs diff plus overall and per-row min token cosine over each
/// row's valid prefix. Per-row values pinpoint which sequence in a
/// ragged batch diverges when something is wrong.
fn compare(a: &Tensor, b: &Tensor, lens: &[usize]) -> (f32, f64, Vec<f64>) {
    assert_eq!(a.dims(), b.dims(), "output shape mismatch");
    let (batch, width, _) = a.dims3().expect("3d output");
    assert_eq!(batch, lens.len());
    assert!(lens.iter().all(|&len| (1..=width).contains(&len)));
    let mut max_abs = 0f32;
    let mut row_min_cos = Vec::with_capacity(lens.len());
    for (row, &len) in lens.iter().enumerate() {
        let take = |t: &Tensor| -> Vec<Vec<f32>> {
            t.i(row)
                .expect("row")
                .narrow(0, 0, len)
                .expect("prefix")
                .to_dtype(DType::F32)
                .expect("f32")
                .to_vec2()
                .expect("vec2")
        };
        let mut min_cos = 1f64;
        for (ta, tb) in take(a).iter().zip(&take(b)) {
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (&x, &y) in ta.iter().zip(tb) {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "non-finite value in row {row}"
                );
                max_abs = max_abs.max((x - y).abs());
                dot += f64::from(x) * f64::from(y);
                na += f64::from(x) * f64::from(x);
                nb += f64::from(y) * f64::from(y);
            }
            assert!(na > 0. && nb > 0., "zero vector in valid row {row}");
            min_cos = min_cos.min(dot / (na.sqrt() * nb.sqrt()));
        }
        row_min_cos.push(min_cos);
    }
    let min_cos = row_min_cos.iter().copied().fold(1f64, f64::min);
    (max_abs, min_cos, row_min_cos)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dtype = match args.iter().position(|a| a == "--dtype") {
        Some(i) => match args.get(i + 1).map(String::as_str) {
            Some("f32") => DType::F32,
            Some("bf16") => DType::BF16,
            other => panic!("--dtype must be f32 or bf16 (got {other:?})"),
        },
        None => DType::F32,
    };
    let device = Device::new_cuda(0).expect("CUDA device 0 required");
    let (config_path, weights) =
        if let Some(i) = args.iter().position(|a| a == "--model") {
            let path = std::path::Path::new(
                args.get(i + 1).expect("--model needs a directory"),
            );
            (path.join("config.json"), path.join("model.safetensors"))
        } else {
            let (owner, name) = MODEL_ID.split_once('/').unwrap();
            let repo = hf_hub::HFClientSync::new()
                .expect("hf hub client")
                .model(owner, name);
            let get = |file: &str| {
                repo.download_file()
                    .filename(file)
                    .send()
                    .expect("download")
            };
            (get("config.json"), get("model.safetensors"))
        };
    let config_bytes = std::fs::read(config_path).expect("read config");
    let config = Config::from_checkpoint(
        serde_json::from_slice(&config_bytes).expect("parse config"),
    )
    .expect("supported config");
    let load = |device: &Device| {
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&weights),
                dtype,
                device,
            )
            .expect("varbuilder")
        };
        ModernBert::load(vb, &config).expect("load model")
    };
    let model = load(&device);
    let reference_device = if dtype == DType::F32 {
        Device::Cpu
    } else {
        device.clone()
    };
    let eager = if dtype == DType::F32 {
        load(&reference_device)
    } else {
        model.clone()
    };
    let reference_forward = |ids: &Tensor, mask: &Tensor| {
        let ids = ids.to_device(&reference_device).expect("reference ids");
        let mask = mask.to_device(&reference_device).expect("reference mask");
        eager.forward(&ids, &mask).expect("eager")
    };

    // A token at position 0 can see positions 0..=64 in the local
    // layers. The first excluded token is at 65, at sequence length 66.
    // Cover the boundary in isolation, including packed batches whose
    // *longest* sequence used to fit under a spurious 129-token cutoff.
    let cases: Vec<(&str, Vec<usize>)> = vec![
        ("uniform_short", vec![64; 8]),
        ("uniform_long", vec![299; 8]),
        ("ragged_short", vec![64, 61, 57, 52, 48, 44, 41, 40]),
        ("ragged_long", vec![299, 288, 270, 244, 210, 190, 165, 150]),
        (
            "ragged_cross_window",
            vec![299, 250, 170, 129, 96, 64, 40, 24],
        ),
        (
            "ragged_production_batch",
            vec![
                300, 297, 291, 284, 277, 271, 264, 250, 236, 229, 215, 201,
                188, 174, 161, 150,
            ],
        ),
        ("edge_65", vec![65; 2]),
        ("edge_66", vec![66; 2]),
        ("edge_128", vec![128; 2]),
        ("edge_129", vec![129; 2]),
        ("edge_130", vec![130; 2]),
        ("packed_65", vec![65, 64, 1]),
        ("packed_66", vec![66, 65, 1]),
        ("packed_96", vec![96, 79, 65, 17]),
        ("packed_129", vec![129, 96, 65, 1]),
        ("packed_130", vec![130, 129, 66, 1]),
    ];

    let mut rng = Rng(0xDEC0DE);
    let mut results = serde_json::Map::new();
    let mut worst = 1f64;
    for (name, lens) in cases {
        let (ids, mask) = token_batch(&mut rng, &lens, &device);
        let reference = reference_forward(&ids, &mask);
        let uniform = lens.iter().all(|&l| l == lens[0]);
        let fast = if uniform {
            model.forward_unmasked(&ids).expect("unmasked")
        } else {
            model.forward_varlen_padded(&ids, &lens).expect("varlen")
        };
        let (max_abs, min_cos, row_min_cos) = compare(&reference, &fast, &lens);
        worst = worst.min(min_cos);
        results.insert(
            name.to_string(),
            serde_json::json!({
                "path": if uniform { "unmasked" } else { "varlen_padded" },
                "max_abs_diff": max_abs,
                "min_token_cosine": min_cos,
                "row_min_cosine": row_min_cos,
            }),
        );
    }

    // Expansion rows still produce outputs. Compare all output rows,
    // including those with no valid key in the local band.
    for (name, query_seq_len, query_valid_lens) in [
        ("query_expansion", 48, vec![9, 14, 21, 30, 39, 48, 5, 17]),
        ("query_65", 65, vec![1, 61, 65]),
        ("query_66", 66, vec![1, 61, 66]),
        ("query_96", 96, vec![9, 14, 21]),
        ("query_full_96", 96, vec![96, 96]),
        ("query_130", 130, vec![9, 14, 21]),
    ] {
        let all_rows = vec![query_seq_len; query_valid_lens.len()];
        let (ids, _) = token_batch(&mut rng, &all_rows, &device);
        let mask: Vec<_> = query_valid_lens
            .iter()
            .flat_map(|&length| {
                (0..query_seq_len).map(move |col| u32::from(col < length))
            })
            .collect();
        let mask = Tensor::from_vec(
            mask,
            (query_valid_lens.len(), query_seq_len),
            &device,
        )
        .expect("query mask");
        let reference = reference_forward(&ids, &mask);
        let fast = model
            .forward_query_varlen(&ids, &query_valid_lens)
            .expect("query varlen");
        let (max_abs, min_cos, row_min_cos) =
            compare(&reference, &fast, &all_rows);
        worst = worst.min(min_cos);
        results.insert(
            name.to_string(),
            serde_json::json!({
                "path": "query_varlen",
                "max_abs_diff": max_abs,
                "min_token_cosine": min_cos,
                "row_min_cosine": row_min_cos,
            }),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::Value::Object(results))
            .expect("json")
    );
    if dtype == DType::F32 {
        assert!(
            worst >= 0.999,
            "F32 attention parity failed, worst cosine {worst}"
        );
    }
}
