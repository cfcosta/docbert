//! Exercise replay before document overlap, then move the same encoder
//! between threads and between token budgets while retaining old outputs.
use std::{env, thread};

use candle_core::{DType, Device, Tensor};
use docbert_pylate::ColBERT;

fn bits(x: &Tensor) -> anyhow::Result<Vec<u32>> {
    let data = x.flatten_all()?.to_vec1::<f32>()?;
    assert!(data.iter().all(|x| x.is_finite()));
    Ok(data.into_iter().map(f32::to_bits).collect())
}

fn main() -> anyhow::Result<()> {
    let dir = env::args().nth(1).expect("interleave MODEL");
    let load = |device| {
        ColBERT::try_from(
            ColBERT::from(&dir)
                .with_device(device)
                .with_dtype(DType::BF16)
                .with_batch_size(32),
        )
    };
    let docs: Vec<String> = (0..129)
        .map(|i| {
            let prefix = ["cognition", "research", "health", "paper"][i % 4];
            format!("{prefix} {i}. {}", "a ".repeat((i * 193) % 375))
        })
        .collect();
    let queries = [
        "mitotic cells".to_owned(),
        "noise ".repeat(100),
        "東京".into(),
    ];
    // Changing the public document_length changes both token and batch limits.
    // A 32 x 650 token budget exceeds the overlap limit. All other
    // inputs require one or two pairs, including a partially filled tail.
    let shapes = [
        (300, 129),
        (301, 73),
        (650, 129),
        (75, 73),
        (128, 128),
        (300, 64),
    ];
    let mut reference = load(Device::new_cuda_with_stream(0)?)?;
    let mut expected = Vec::new();
    for &(length, count) in &shapes {
        reference.document_length = length;
        let (rows, lens) =
            reference.encode_documents_with_lengths(&docs[..count])?;
        expected.push((bits(&rows)?, lens));
    }
    let q = queries
        .iter()
        .map(|text| bits(&reference.encode(std::slice::from_ref(text), true)?))
        .collect::<anyhow::Result<Vec<_>>>()?;
    assert_eq!(reference.cuda_document_pairs(), 0);
    assert_eq!(reference.cuda_query_graph_replays(), None);
    drop(reference);
    let mut model = load(Device::new_cuda(0)?)?;
    let held = model.encode(&queries[..1], true)?;
    assert_eq!(bits(&held)?, q[0]);
    assert_eq!(model.cuda_query_graph_replays(), Some(1));
    let mut counts = Vec::new();
    for step in 0..(4 * shapes.len()) {
        let i = step % shapes.len();
        let (length, count) = shapes[i];
        let mut work = || -> anyhow::Result<usize> {
            let before = model.cuda_document_pairs();
            model.document_length = length;
            let (out, lens) =
                model.encode_documents_with_lengths(&docs[..count])?;
            assert_eq!(lens, expected[i].1);
            anyhow::ensure!(
                bits(&out)? == expected[i].0,
                "changed documents in pass {step}"
            );
            let pairs = model.cuda_document_pairs() - before;
            if length > 600 {
                assert_eq!(pairs, 0);
            } else {
                assert!(pairs > 0);
            }
            let qi = (step + 1) % queries.len();
            let out = model.encode(&queries[qi..qi + 1], true)?;
            assert_eq!(bits(&out)?, q[qi]);
            assert_eq!(model.cuda_query_graph_replays(), Some(step + 2));
            Ok(pairs)
        };
        let count = match (step + step / shapes.len()) % 3 {
            0 => work()?,
            1 => thread::scope(|scope| scope.spawn(work).join().unwrap())?,
            _ => rayon::scope(|_| work())?,
        };
        counts.push(count);
    }
    assert!(
        counts
            .chunks_exact(shapes.len())
            .all(|x| x == [2, 1, 0, 1, 2, 1])
    );
    println!(
        "{}",
        serde_json::json!({
            "launches":model.cuda_query_graph_replays(),
            "document_pairs":model.cuda_document_pairs(),
            "documents":4*shapes.iter().map(|x|x.1).sum::<usize>(),
            "per_shape": &counts[..shapes.len()],
            "threads":rayon::current_num_threads()
        })
    );
    drop(model);
    assert_eq!(bits(&held)?, q[0]);
    Ok(())
}
