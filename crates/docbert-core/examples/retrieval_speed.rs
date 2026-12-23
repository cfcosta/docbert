//! Replay the same queries and persisted index through PLAID.
//!
//!   retrieval_speed prepare MODEL INPUTS.json NEW_DIRECTORY
//!   retrieval_speed replay DUMP.json DIRECTORY TOP_K|all|resident|resident-80|resident-800
//!   retrieval_speed replay-cpu DUMP.json DIRECTORY TOP_K|all
//!
//! INPUTS.json comes from scripts/check-encoder-reference.py. Each
//! document is one input chunk. IDs are its zero-based corpus position.
//! Prepare uses ordinary indexing, pooling and storage. Replay uses
//! precomputed query tokens to isolate the retrieval cost.

use std::{env, fs, path::Path, time::Instant};

use docbert_core::{DataDir, EmbeddingDb, ModelManager, embedding, plaid};
use docbert_plaid::{
    device::default_device,
    search::{SearchParams, search},
};
use serde::Deserialize;
use serde_json::json;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Batch {
    query: bool,
    texts: Vec<String>,
}

fn prepare(model: &str, inputs: &str, output: &Path) -> Result<()> {
    let batches: Vec<Batch> = serde_json::from_slice(&fs::read(inputs)?)?;
    let mut docs = Vec::new();
    let mut questions = Vec::new();
    for batch in batches {
        if batch.query {
            questions.extend(batch.texts);
        } else {
            docs.extend(batch.texts);
        }
    }
    assert!(!docs.is_empty() && !questions.is_empty());
    fs::create_dir(output)?;
    let mut model =
        ModelManager::with_model_id(model.into()).with_embedding_batch_size(64);
    let config = model.runtime_config()?;
    assert_eq!(config.device, "cuda", "encoder fell back to CPU");
    let tmp = tempfile::tempdir()?;
    let db = EmbeddingDb::open(&tmp.path().join("replay.db"))?;
    let count = docs.len();
    let docs = docs
        .into_iter()
        .enumerate()
        .map(|(i, text)| (i as u64, text))
        .collect();
    let stored = embedding::embed_and_store_in_batches(
        &mut model,
        &db,
        docs,
        embedding::EMBEDDING_SUBMISSION_BATCH_SIZE,
        |_| {},
    )?;
    assert_eq!(stored, count);
    let index = plaid::build_index_from_embedding_db(&db, Default::default())?;
    assert_eq!(index.num_documents(), count);
    assert!(index.doc_ids.iter().copied().eq(0..count as u64));
    plaid::save_index(&index, &DataDir::new(output))?;

    // Keep exact F32 bits, including expansion rows. Replay starts at
    // the flat host buffer passed by docbert_core::plaid::search.
    let mut queries = Vec::new();
    for text in questions {
        let query = model.encode_query(&text)?;
        assert_eq!(query.dim(1)?, index.params.dim);
        let data = query
            .contiguous()?
            .to_device(&candle_core::Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(!data.is_empty() && data.iter().all(|x| x.is_finite()));
        queries.push(data.into_iter().map(f32::to_bits).collect::<Vec<_>>());
    }
    fs::write(output.join("queries.json"), serde_json::to_vec(&queries)?)?;
    println!(
        "{}",
        json!({
            "dtype":config.embedding_dtype, "batch_size":config.embedding_batch_size,
            "docs":count, "rows":index.num_tokens(), "dim":index.params.dim,
            "centroids":index.params.k_centroids, "bits":index.params.nbits,
            "queries":queries.len(),
        })
    );
    Ok(())
}

fn replay(dump: &str, directory: &Path, k: &str) -> Result<()> {
    let index =
        plaid::load_index(&DataDir::new(directory))?.ok_or("no index")?;
    let dim = index.params.dim;
    let raw: Vec<Vec<u32>> =
        serde_json::from_slice(&fs::read(directory.join("queries.json"))?)?;
    let queries: Vec<_> = raw
        .into_iter()
        .map(|bits| {
            assert!(!bits.is_empty() && bits.len().is_multiple_of(dim));
            bits.into_iter().map(f32::from_bits).collect::<Vec<_>>()
        })
        .collect();
    assert!(!queries.is_empty());
    let params = match k {
        "all" | "resident" => SearchParams::exhaustive(index.num_documents()),
        "resident-80" => SearchParams::exhaustive(80),
        "resident-800" => SearchParams::exhaustive(800),
        _ => SearchParams::paper_defaults(k.parse()?),
    };
    let device = default_device();
    device.synchronize()?;
    let start = Instant::now();
    #[cfg(feature = "cuda")]
    let resident = if k.starts_with("resident") {
        Some(
            docbert_plaid::search::ResidentIndex::try_new(&index, 512 << 20)?
                .ok_or("CUDA snapshot exceeds the 512 MiB replay budget")?,
        )
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let bytes = resident.as_ref().map_or(0, |index| index.storage_bytes());
    #[cfg(not(feature = "cuda"))]
    let bytes = 0;
    device.synchronize()?;
    let prepare_ms = start.elapsed().as_secs_f64() * 1e3;
    let run = |query: &[f32]| {
        #[cfg(feature = "cuda")]
        if let Some(snapshot) = &resident {
            return snapshot.search(query, params.top_k);
        }
        search(&index, query, params)
    };
    let first = Instant::now();
    run(&queries[0])?;
    device.synchronize()?;
    let first_ms = first.elapsed().as_secs_f64() * 1e3;
    for query in queries.iter().skip(1).take(4) {
        run(query)?;
    }
    device.synchronize()?;
    let mut times = Vec::with_capacity(queries.len());
    let mut results = Vec::with_capacity(queries.len());
    let mut n_hits = 0;
    for query in &queries {
        let start = Instant::now();
        let hits = run(query)?;
        device.synchronize()?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
        if k == "all" || k.starts_with("resident") {
            assert_eq!(hits.len(), params.top_k.min(index.num_documents()));
        }
        n_hits += hits.len();
        results.push(
            hits.into_iter()
                .map(|hit| {
                    assert!(
                        hit.score.is_finite()
                            && hit.doc_id < index.num_documents() as u64
                    );
                    (hit.doc_id, hit.score.to_bits())
                })
                .collect::<Vec<_>>(),
        );
    }
    assert!(n_hits > 0, "no results for any query");
    fs::write(dump, serde_json::to_vec(&results)?)?;
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    println!(
        "{}",
        json!({
            "device":if device.is_cuda() { "cuda" } else { "cpu" },
            "rows":index.num_tokens(), "docs":index.num_documents(), "centroids":index.params.k_centroids,
            "bits":index.params.nbits, "checked_samples":queries.len(),
            "prepare_ms":prepare_ms, "first_ms":first_ms, "resident_bytes":bytes,
            "hits":n_hits, "query_ms":times,
            "query_ms_p50":sorted[(n-1)/2].midpoint(sorted[n/2]),
            "query_ms_p95":sorted[n*95/100],
            "query_ms_p99":sorted[n-1-n/100], "query_ms_p100":sorted[n-1],
            "search_ms":sorted.iter().sum::<f64>(),
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if let [action, dump, directory, k] = args.as_slice()
        && action == "replay-cpu"
    {
        if !default_device().is_cpu() || k.starts_with("resident") {
            return Err(
                "replay-cpu requires CPU scoring without a CUDA cache".into()
            );
        }
        return replay(dump, Path::new(directory), k);
    }
    assert!(default_device().is_cuda(), "PLAID CUDA required");
    match args.as_slice() {
        [action, model, inputs, output] if action == "prepare" => prepare(model, inputs, Path::new(output)),
        [action, dump, directory,k] if action == "replay" => replay(dump, Path::new(directory), k),
        _ => Err("expected prepare MODEL INPUTS NEW_DIRECTORY, replay DUMP DIRECTORY TOP_K|all|resident|resident-80|resident-800 or replay-cpu DUMP DIRECTORY TOP_K|all".into()),
    }
}
