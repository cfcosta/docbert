//! Recheck close SciDocs scores in an archived source tree. Read a map
//! of query IDs to text or to the exact F32 bits from the other device.
use std::{
    collections::{BTreeMap, HashMap},
    io,
};

use docbert_core::{ConfigDb, DataDir, ModelManager, plaid};
use docbert_plaid::{
    device::default_device,
    search::{SearchParams, search},
};
use serde_json::{Value, json};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let queries: BTreeMap<String, Value> =
        serde_json::from_reader(io::stdin().lock())?;
    let data = DataDir::new("data");
    let mut model = ModelManager::new();
    let config = model.runtime_config()?;
    assert_eq!(config.embedding_dtype, "f32");
    assert_eq!(config.device == "cuda", default_device().is_cuda());
    let index = plaid::load_index(&data)?.ok_or("missing index")?;
    let db = ConfigDb::open(&data.config_db())?;
    let docs: HashMap<_, _> = db
        .list_all_document_metadata_typed()?
        .into_iter()
        .map(|(id, meta)| (id, meta.relative_path))
        .collect();
    for (key, item) in queries {
        let query = if let Some(text) = item.as_str() {
            model
                .encode_query(text)?
                .contiguous()?
                .to_device(&candle_core::Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?
        } else {
            serde_json::from_value::<Vec<u32>>(item)?
                .into_iter()
                .map(f32::from_bits)
                .collect()
        };
        assert!(!query.is_empty() && query.iter().all(|x| x.is_finite()));
        // Hybrid search takes 100 semantic documents after fetching
        // 8 times that many chunks and looking up their owners.
        let mut hits = Vec::new();
        for hit in search(&index, &query, SearchParams::paper_defaults(800))? {
            let names: Vec<_> = db
                .get_chunk_owners(hit.doc_id)?
                .into_iter()
                .map(|id| docs[&id].trim_end_matches(".md"))
                .collect();
            hits.push((hit.doc_id, hit.score.to_bits(), names));
        }
        let bits: Vec<_> = query.into_iter().map(f32::to_bits).collect();
        println!(
            "{}",
            json!({"key":key,"device":config.device,"query":bits,"hits":hits})
        );
    }
    Ok(())
}
