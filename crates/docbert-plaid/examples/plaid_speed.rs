//! Synchronized CUDA measurements with a byte-comparable result file.
//! Usage: plaid_speed DUMP [ROWS] [CENTROIDS] [BITS]
//! Compare dumps only at identical shapes on the same host.
#[path = "../benches/shared.rs"]
mod shared;

use std::{env, fs, hint::black_box, time::Instant};

use candle_core::Tensor;
use docbert_plaid::{
    Result,
    codec::ResidualCodec,
    device::default_device,
    index::{Index, IndexParams, InvertedFile},
    kmeans::assign_as_tensor,
    search::{SearchParams, search},
};

const DIM: usize = 128;
const DOC_LEN: usize = 128;

const SAMPLES: usize = 21;

fn measure<T, U: PartialEq>(
    mut f: impl FnMut() -> Result<T>,
    mut capture: impl FnMut(T) -> Result<U>,
) -> Result<(U, Vec<f64>)> {
    let device = default_device();
    for _ in 0..5 {
        black_box(f()?);
    }
    device.synchronize()?;
    let mut samples = vec![];
    let mut reference = None;
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let result = f()?;
        device.synchronize()?;
        samples.push(start.elapsed().as_secs_f64() * 1e3);
        // Include only the operation and synchronization in the timer.
        // Every measured result must match the first one exactly.
        let sample = capture(result)?;
        if let Some(expected) = &reference {
            assert!(*expected == sample, "PLAID repeats differ");
        } else {
            reference = Some(sample);
        }
    }
    Ok((reference.expect("no samples"), samples))
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let dump = args.next().expect("missing dump path");
    let n = args
        .next()
        .map(|x| x.parse())
        .transpose()?
        .unwrap_or(65536usize);
    let k = args
        .next()
        .map(|x| x.parse())
        .transpose()?
        .unwrap_or(256usize);
    let nbits = args.next().map(|x| x.parse()).transpose()?.unwrap_or(2u32);
    assert!(
        args.next().is_none() && n > 0 && n.is_multiple_of(DOC_LEN) && k > 0
    );
    assert!(matches!(nbits, 1 | 2 | 4 | 8));
    let device = default_device();
    assert!(device.is_cuda(), "PLAID CUDA required");
    let points = shared::random_unit_vectors(0xDA7A, n, DIM);
    let centers = shared::random_unit_vectors(0xC047, k, DIM);
    let p = Tensor::from_slice(&points, (n, DIM), device)?;
    let c = Tensor::from_slice(&centers, (k, DIM), device)?;
    let (assigned, assignment_ms) =
        measure(|| assign_as_tensor(&p, &c), |x| Ok(x.to_vec1::<u32>()?))?;

    let levels = 1usize << nbits;
    let step = 0.5 / levels as f32;
    let codec = ResidualCodec {
        nbits,
        dim: DIM,
        centroids: centers,
        bucket_cutoffs: (1..levels).map(|i| i as f32 * step - 0.25).collect(),
        bucket_weights: (0..levels)
            .map(|i| (i as f32 + 0.5) * step - 0.25)
            .collect(),
    };
    let ((ids, bytes), encoding_ms) =
        measure(|| codec.batch_encode_tokens_on_tensor(&p, &points), Ok)?;
    assert_eq!(assigned, ids);
    assert_eq!(ids.len(), n);
    assert_eq!(bytes.len(), n * codec.packed_bytes());
    let mut lists = vec![vec![]; k];
    for (row, &id) in ids.iter().enumerate() {
        let doc = (row / DOC_LEN) as u32;
        let list = &mut lists[id as usize];
        if list.last() != Some(&doc) {
            list.push(doc);
        }
    }
    let ndocs = n / DOC_LEN;
    let index = Index {
        params: IndexParams {
            dim: DIM,
            nbits,
            k_centroids: k,
            max_kmeans_iters: 1,
        },
        codec,
        doc_ids: (0..ndocs as u64).collect(),
        doc_centroid_ids: ids,
        doc_residual_bytes: bytes,
        doc_offsets: (0..=n).step_by(DOC_LEN).collect(),
        ivf: InvertedFile { lists },
    };
    // Probe every centroid and keep every score. Candidate pruning could
    // otherwise hide differences in the low-ranked part of the corpus.
    let params = SearchParams {
        top_k: ndocs,
        n_probe: k,
        n_candidate_docs: None,
        centroid_score_threshold: None,
    };
    let query = shared::random_unit_vectors(0xBEEF, 12, DIM);
    let (hits, search_ms) = measure(
        || search(&index, &query, params),
        |hits| {
            Ok(hits
                .into_iter()
                .map(|hit| {
                    assert!(hit.score.is_finite());
                    (hit.doc_id, hit.score.to_bits())
                })
                .collect::<Vec<_>>())
        },
    )?;
    assert_eq!(hits.len(), ndocs);
    let mut data =
        bytemuck::cast_slice::<_, u8>(&index.doc_centroid_ids).to_vec();
    data.extend_from_slice(&index.doc_residual_bytes);
    for (id, bits) in hits {
        data.extend(id.to_le_bytes());
        data.extend(bits.to_le_bytes());
    }
    fs::write(dump, data)?;
    println!(
        r#"{{"rows":{n},"centroids":{k},"bits":{nbits},"checked_samples":{SAMPLES},"assignment_ms":{assignment_ms:?},"encoding_ms":{encoding_ms:?},"search_ms":{search_ms:?}}}"#
    );
    Ok(())
}
