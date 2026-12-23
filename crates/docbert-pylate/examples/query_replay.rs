//! Measure two passes through the public singleton encoder, including
//! capture on the first eligible query. See docs/benchmarks/cuda/encoder/measure.py.
use std::{env, fs, time::Instant};

use candle_core::{DType, Device};
use docbert_pylate::ColBERT;

const WIDTH: usize = 48;
const DIM: usize = 128;

fn main() {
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
    // Both sides warm the stock encoder once. Include capture in pass one.
    drop(model.encode(&texts[..1], true).unwrap());
    device.synchronize().unwrap();
    let mut replays = 0;
    let mut samples = Vec::new();
    let mut bytes = Vec::new();
    let mut sizes = Vec::new();
    for _ in 0..2 {
        let mut times = Vec::new();
        let mut rows = Vec::new();
        for text in &texts {
            let t = Instant::now();
            if graph && samples.is_empty() && times.is_empty() {
                assert!(model.enable_cuda_query_graph().unwrap());
            }
            let row = model.encode(std::slice::from_ref(text), true).unwrap();
            device.synchronize().unwrap();
            times.push(t.elapsed().as_nanos() as u64);
            if graph && row.dim(1).unwrap() < WIDTH {
                replays += 1;
            }
            assert_eq!(
                model.cuda_query_graph_replays(),
                graph.then_some(replays)
            );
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
    assert_eq!(graph, replays > 0);
    fs::write(&args[4], bytes).unwrap();
    println!(
        "{}",
        serde_json::json!({"ns":samples,"lengths":sizes,"graph":graph})
    );
}
