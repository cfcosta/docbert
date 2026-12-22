//! End-to-end indexing pipeline speed harness.
//!
//! Times `embed_and_store_in_batches` — GPU encode, the batched
//! dot-product matmul, host copies, Ward pooling, and LMDB writes —
//! over a deterministic varied-length corpus, the same workload the
//! `docbert sync` embedding phase runs. Complements
//! docbert-pylate's `encode_speed`, which measures the encode stage
//! alone: deltas that only show up here live in the pooling/store
//! tail or in how it overlaps with encoding.
//!
//! Usage:
//!   index_speed [--docs N] [--repeats N] [--batch N] [--batch-size N]
//!               [--model SNAPSHOT] [--plaid] [--dump PATH]
//!
//! Each repeat writes into a fresh database inside a temp dir so LMDB
//! page reuse can't skew later repeats. With --plaid, include training,
//! encoding and saving the index in total_ms. Compare the stored values,
//! persisted index and search results outside the timed region.

use std::{fs, path::Path, time::Instant};

use docbert_core::{
    DataDir,
    EmbeddingDb,
    ModelManager,
    Result,
    embedding,
    plaid,
};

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
    "token",
    "index",
    "search",
    "ranking",
    "colbert",
    "attention",
    "kernel",
    "tensor",
    "batch",
    "layer",
    "vector",
    "corpus",
    "query",
    "document",
];

fn build_corpus(n_docs: usize) -> Vec<(u64, String)> {
    let mut rng = Rng(0xC0FFEE);
    (0..n_docs)
        .map(|i| {
            // 30–420 words: spans short chunks up to truncation-bound
            // documents, mirroring real chunked-markdown indexing.
            let n_words = rng.range(30, 420);
            let text: Vec<&str> = (0..n_words)
                .map(|_| WORDS[rng.range(0, WORDS.len())])
                .collect();
            (i as u64, text.join(" "))
        })
        .collect()
}

fn build_plaid(db: &EmbeddingDb, root: &Path) -> Result<()> {
    let index = plaid::build_index_from_embedding_db(db, Default::default())?;
    plaid::save_index(&index, &DataDir::new(root))
}

fn snapshot(
    db: &EmbeddingDb,
    root: &Path,
    model: &mut ModelManager,
    n_docs: usize,
    include_plaid: bool,
) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let ids = db.list_ids()?;
    assert_eq!(ids.len(), n_docs);
    for (position, id) in ids.into_iter().enumerate() {
        assert_eq!(id, position as u64);
        let row = db.load(id)?.expect("missing embedding");
        assert!(row.num_tokens > 0 && row.dimension > 0);
        bytes.extend(id.to_le_bytes());
        bytes.extend(row.num_tokens.to_le_bytes());
        bytes.extend(row.dimension.to_le_bytes());
        for x in row.data {
            assert!(x.is_finite());
            bytes.extend(half::bf16::from_f32(x).to_bits().to_le_bytes());
        }
    }
    if include_plaid {
        let data_dir = DataDir::new(root);
        let saved = fs::read(data_dir.plaid_index())?;
        bytes.extend((saved.len() as u64).to_le_bytes());
        bytes.extend(saved);
        let index = plaid::load_index(&data_dir)?.expect("missing index");
        assert_eq!(index.num_documents(), n_docs);
        let mut matches = 0;
        for text in ["search index", "document retrieval", "kernel performance"]
        {
            let query = model.encode_query(text)?;
            let hits = plaid::search(&index, &query, 10)?;
            matches += hits.len();
            bytes.extend((hits.len() as u64).to_le_bytes());
            for hit in hits {
                assert!(hit.score.is_finite() && hit.doc_id < n_docs as u64);
                bytes.extend(hit.doc_id.to_le_bytes());
                bytes.extend(hit.score.to_le_bytes());
            }
        }
        assert!(matches > 0, "benchmark queries returned no results");
    }
    Ok(bytes)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let n_docs: usize =
        flag("--docs").map(|v| v.parse().unwrap()).unwrap_or(512);
    let repeats: usize =
        flag("--repeats").map(|v| v.parse().unwrap()).unwrap_or(3);
    let submission_batch: usize = flag("--batch")
        .map(|v| v.parse().unwrap())
        .unwrap_or(embedding::EMBEDDING_SUBMISSION_BATCH_SIZE);

    let include_plaid = args.iter().any(|s| s == "--plaid");
    let dump = flag("--dump");
    assert!(n_docs > 0 && submission_batch > 0 && repeats > 0);
    let corpus = build_corpus(n_docs);
    let mut model = flag("--model")
        .map(ModelManager::with_model_id)
        .unwrap_or_default();
    if let Some(size) = flag("--batch-size") {
        model = model.with_embedding_batch_size(size.parse().unwrap());
    }
    let config = model.runtime_config()?;
    if include_plaid && config.device == "cuda" {
        assert!(
            docbert_plaid::device::default_device().is_cuda(),
            "PLAID fell back to CPU"
        );
    }

    let tmp = tempfile::tempdir().expect("temp dir");

    // Warmup: loads the model and compiles/caches kernels.
    {
        let db = EmbeddingDb::open(&tmp.path().join("warmup.db"))
            .expect("warmup db");
        embedding::embed_and_store_in_batches(
            &mut model,
            &db,
            corpus[..n_docs.min(64)].to_vec(),
            submission_batch,
            |_| {},
        )
        .expect("warmup");
        if include_plaid {
            build_plaid(&db, tmp.path())?;
        }
    }

    let mut wall_ms = Vec::with_capacity(repeats);
    let mut plaid_ms = Vec::with_capacity(repeats);
    let mut total_ms = Vec::with_capacity(repeats);
    let mut first_digest = None;
    for repeat in 0..repeats {
        let root = tmp.path().join(format!("r{repeat}"));
        fs::create_dir(&root)?;
        let db = EmbeddingDb::open(&root.join("embeddings.db"))?;
        let docs = corpus.clone();
        let start = Instant::now();
        let stored = embedding::embed_and_store_in_batches(
            &mut model,
            &db,
            docs,
            submission_batch,
            |_| {},
        )
        .expect("embed and store");
        let encoded = Instant::now();
        wall_ms.push((encoded - start).as_secs_f64() * 1e3);
        assert_eq!(stored, n_docs);
        if include_plaid {
            build_plaid(&db, &root)?;
            let done = Instant::now();
            plaid_ms.push((done - encoded).as_secs_f64() * 1e3);
            total_ms.push((done - start).as_secs_f64() * 1e3);
        }
        if let Some(path) = &dump {
            let bytes =
                snapshot(&db, &root, &mut model, n_docs, include_plaid)?;
            let digest = blake3::hash(&bytes);
            assert_eq!(
                *first_digest.get_or_insert(digest),
                digest,
                "output changed at repeat {repeat}"
            );
            if repeat == 0 {
                fs::write(path, bytes)?;
            }
        }
    }

    let best = wall_ms.iter().cloned().fold(f64::INFINITY, f64::min);
    let mean = wall_ms.iter().sum::<f64>() / wall_ms.len() as f64;
    println!(
        "{}",
        serde_json::json!({
            "docs": n_docs,
            "submission_batch": submission_batch,
            "batch_size": config.embedding_batch_size,
            "device": config.device,
            "dtype": config.embedding_dtype,
            "repeats": repeats,
            "wall_ms": wall_ms,
            "plaid_ms": plaid_ms,
            "total_ms": total_ms,
            "docs_per_sec_best": n_docs as f64 / (best / 1e3),
            "docs_per_sec_mean": n_docs as f64 / (mean / 1e3),
        })
    );
    Ok(())
}
