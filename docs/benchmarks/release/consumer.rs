use docbert_plaid::{
    device,
    index::{DocumentTokens, IndexParams, build_index},
    persistence,
    search::{SearchParams, search},
};
use docbert_pylate::ColBERT;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = device::default_device();
    assert_eq!(dev.is_cuda(), cfg!(feature = "cuda"));
    let mut model: ColBERT = ColBERT::from(&std::env::var("DOCBERT_MODEL")?)
        .with_device(dev.clone())
        .with_batch_size(4)
        .try_into()?;
    let docs = [
        "A sourdough starter turns flour and water into leaven for baking bread.",
        "Jupiter is a gas giant planet with dozens of moons and a great red spot.",
        "Violinists in the symphony orchestra played music by the conductor.",
        "A coral reef shelters fish and marine life in the ocean."
    ].map(|x| x.repeat(8));
    let (emb, lengths) = model.encode_documents_with_lengths(&docs)?;
    let (_, _, dim) = emb.dims3()?;
    let mut rows = Vec::new();
    for (i, len) in lengths.into_iter().enumerate() {
        let n_tokens = len as usize;
        let tokens = emb
            .get(i)?
            .narrow(0, 0, n_tokens)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        rows.push(DocumentTokens {
            doc_id: i as u64,
            tokens,
            n_tokens,
        });
    }
    let idx = build_index(
        &rows,
        IndexParams {
            dim,
            nbits: 2,
            k_centroids: 32,
            max_kmeans_iters: 10,
        },
    )?;
    let file = std::path::PathBuf::from(std::env::var("TEST_IDX")?);
    persistence::save(&idx, &file)?;
    let loaded = persistence::load(&file)?;
    for (question, id) in [
        ("how to get sourdough bread to rise when baking", 0),
        ("which gas giant planet has many moons", 1),
    ] {
        let q = model
            .encode(&[question.to_owned()], true)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let score = |i| {
            search(i, &q, SearchParams::exhaustive(4)).map(|v| {
                v.into_iter()
                    .map(|s| (s.doc_id, s.score.to_bits()))
                    .collect::<Vec<_>>()
            })
        };
        let results = score(&idx)?;
        assert_eq!(results.len(), 4);
        assert_eq!(results, score(&loaded)?);
        assert_eq!(results[0].0, id);
        assert!(results.iter().all(|r| f32::from_bits(r.1).is_finite()));
        println!(
            "CUDA={} id={} score={}",
            dev.is_cuda(),
            id,
            f32::from_bits(results[0].1)
        );
    }
    Ok(())
}
