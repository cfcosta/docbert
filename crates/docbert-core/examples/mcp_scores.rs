//! Input for scripts/check-mcp-scores.py. Run in a bench-mcp fixture.
//! Export the production query vectors, chunk owners and raw CUDA scores.
//! The verifier reads the packed index directly and ranks owners on CPU.

use std::{
    collections::{BTreeMap, HashMap},
    io::{self, Write},
};

use docbert_core::{ConfigDb, DataDir, ModelManager, plaid};
use docbert_plaid::{
    device::default_device,
    search::{SearchParams, search},
};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let queries: BTreeMap<String, String> =
        serde_json::from_reader(io::stdin().lock())?;
    let data = DataDir::new("data");
    let mut model = ModelManager::new();
    let config = model.runtime_config()?;
    assert_eq!(config.device, "cuda");
    assert!(default_device().is_cuda());
    let index = plaid::load_index(&data)?.ok_or("missing index")?;
    let count = index.num_documents();
    let positions: HashMap<_, _> = index
        .doc_ids
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    assert_eq!(positions.len(), count);
    let db = ConfigDb::open(&data.config_db())?;
    let documents: Vec<_> = db
        .list_all_document_metadata_typed()?
        .into_iter()
        .map(|(id, meta)| (id, meta.collection, meta.relative_path))
        .collect();
    let owners = index
        .doc_ids
        .iter()
        .map(|id| db.get_chunk_owners(*id))
        .collect::<docbert_core::Result<Vec<_>>>()?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(
        &mut out,
        &json!({
            "dtype": config.embedding_dtype, "chunk_ids": index.doc_ids,
            "documents": documents, "owners": owners,
        }),
    )?;
    writeln!(out)?;

    for (key, text) in queries {
        let query = model.encode_query(&text)?;
        assert_eq!(query.dim(1)?, index.params.dim);
        let query = query
            .contiguous()?
            .to_device(&candle_core::Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(!query.is_empty() && query.iter().all(|x| x.is_finite()));
        let mut full = vec![f32::NAN; count];
        for hit in search(&index, &query, SearchParams::exhaustive(count))? {
            full[positions[&hit.doc_id]] = hit.score;
        }
        assert!(full.iter().all(|x| x.is_finite()));
        let shortlist: Vec<_> =
            search(&index, &query, SearchParams::paper_defaults(80))?
                .into_iter()
                .map(|s| (positions[&s.doc_id], s.score))
                .collect();
        serde_json::to_writer(
            &mut out,
            &json!({
                "key": key, "query": query, "full": full, "shortlist": shortlist,
            }),
        )?;
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
