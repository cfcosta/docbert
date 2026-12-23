#[cfg(feature = "cuda")]
mod cuda;

use std::num::NonZeroUsize;

use candle_core::Tensor;

use crate::{
    embedding_db::EmbeddingDb,
    error::{Error, Result},
    model_manager::ModelManager,
    token_pool,
};

/// How many documents to hand to `encode_documents` in one outer batch.
///
/// This stays above docbert-pylate' internal 32-document batch so CPU work can fan
/// out across several inner batches, but not so large that the returned tensor
/// becomes awkward to serialize into `EmbeddingDb`.
pub const EMBEDDING_SUBMISSION_BATCH_SIZE: usize = 128;

/// Ward-pooling factor applied to every indexed document.
///
/// Factor 2 is the paper-validated "safe" default from Clavié & Chaffin
/// (arXiv 2409.14683, §3): across BEIR it halves stored vectors with zero
/// average nDCG@10 loss. Higher factors compress further but the paper
/// shows measurable quality drop past factor 3, so we keep the
/// conservative setting.
const TOKEN_POOL_FACTOR: NonZeroUsize = match NonZeroUsize::new(2) {
    Some(n) => n,
    None => unreachable!(),
};

trait DocumentEncoder {
    /// Encode documents and return `(embeddings_tensor, per_doc_valid_token_counts)`.
    ///
    /// The tensor has shape `[batch, padded_tokens, dim]`. Each row `i` has
    /// its first `lengths[i]` token rows populated; everything after is
    /// zero-padding from the tokenizer's batch-longest strategy.
    fn encode_documents(
        &mut self,
        texts: &[String],
    ) -> Result<(Tensor, Vec<u32>)>;
}

impl DocumentEncoder for ModelManager {
    fn encode_documents(
        &mut self,
        texts: &[String],
    ) -> Result<(Tensor, Vec<u32>)> {
        ModelManager::encode_documents_with_lengths(self, texts)
    }
}

/// Encoded embedding entry ready to write into [`EmbeddingDb`].
///
/// The tuple fields are `(doc_id, num_tokens, dimension, data)`.
pub type EncodedEmbeddingEntry = (u64, u32, u32, Vec<f32>);

/// Encode a batch of documents without writing them to the database.
///
/// Accepts `(doc_numeric_id, document_text)` pairs, runs them through ColBERT,
/// and returns the per-token embeddings in the same format used by
/// [`EmbeddingDb::batch_store`].
///
/// Every document is compressed via hierarchical Ward token pooling
/// (Clavié & Chaffin, arXiv 2409.14683, §2.1) at factor
/// `TOKEN_POOL_FACTOR` before being returned, so the stored vector
/// count per document is `ceil(num_tokens / factor) + 1` at most.
/// Documents shorter than the factor short-circuit through
/// [`token_pool::pool_document_tokens`] unchanged.
pub fn embed_documents(
    model: &mut ModelManager,
    documents: Vec<(u64, String)>,
) -> Result<Vec<EncodedEmbeddingEntry>> {
    embed_documents_with(model, documents)
}

/// Encode a batch of documents and write the embeddings to the database.
///
/// Accepts `(doc_numeric_id, document_text)` pairs, runs them through ColBERT,
/// and stores the per-token embeddings in one batch transaction.
///
/// The input vector is consumed so callers do not need to clone document text.
/// The model is downloaded on first use if it is not cached yet.
///
/// Embeddings are pooled before storage — see [`embed_documents`] for
/// the compression scheme.
///
/// Returns the number of documents written.
pub fn embed_and_store(
    model: &mut ModelManager,
    db: &EmbeddingDb,
    documents: Vec<(u64, String)>,
) -> Result<usize> {
    embed_and_store_with(model, db, documents)
}

/// Encode and store many documents using larger submission batches.
///
/// docbert hands `docbert-pylate` groups that are bigger than its internal
/// 32-document batch size so CPU work can spread across multiple inner batches.
/// `on_progress` receives the cumulative document count after each batch is stored.
///
/// Encoding and pooling/storage run pipelined: while the GPU encodes
/// one submission batch, a worker thread Ward-pools the previous batch
/// and writes it to the database. `on_progress` therefore fires from
/// that worker thread, hence the `Send` bound.
///
/// Every document is pooled before storage — see [`embed_documents`] for
/// the compression scheme.
pub fn embed_and_store_in_batches<F>(
    model: &mut ModelManager,
    db: &EmbeddingDb,
    documents: Vec<(u64, String)>,
    submission_batch_size: usize,
    on_progress: F,
) -> Result<usize>
where
    F: FnMut(usize) + Send,
{
    embed_and_store_in_batches_with(
        model,
        db,
        documents,
        submission_batch_size,
        on_progress,
    )
}

/// GPU-side product of one submission batch: everything CPU pooling
/// needs, already copied to host memory. Plain `Vec`s so a batch can
/// cross the channel to the pooling/store worker thread.
struct EncodedBatch {
    doc_ids: Vec<u64>,
    lengths: Vec<u32>,
    dimension: usize,
    data: PoolInputs,
}

enum PoolInputs {
    Padded {
        embeddings: Vec<f32>,
        dots: Vec<f32>,
        stride: usize,
    },
    #[cfg(feature = "cuda")]
    Packed {
        values: Vec<f32>,
        // One offset per document, followed by the total length.
        offsets: Vec<usize>,
    },
}

fn encode_batch<E: DocumentEncoder>(
    model: &mut E,
    documents: Vec<(u64, String)>,
) -> Result<EncodedBatch> {
    // Unzip to avoid cloning - we take ownership of the strings
    let (doc_ids, texts): (Vec<u64>, Vec<String>) =
        documents.into_iter().unzip();
    let (embeddings, lengths) = model.encode_documents(&texts)?;

    // embeddings shape: [batch_size, num_tokens, dimension]
    let dims = embeddings.dims3().map_err(|e| {
        Error::Config(format!("unexpected embedding tensor shape: {e}"))
    })?;
    let (batch_size, padded_tokens, dimension) = dims;

    if batch_size != doc_ids.len()
        || lengths.len() != batch_size
        || lengths.iter().any(|&n| n as usize > padded_tokens)
    {
        return Err(Error::Config(format!(
            "encoder returned invalid batch dimensions or lengths for {} documents (shape {dims:?}, lengths {lengths:?})",
            doc_ids.len()
        )));
    }

    // Precompute the full `[batch, padded, padded]` pairwise dot-product
    // matrix on whatever device the encoder ran on. Pooling's dominant
    // cost on CPU was the O(num_tokens² · dim) cosine-distance scan;
    // one batched matmul replaces N² · D scalar multiplies per document
    // with a single GPU call for the whole batch, turning the per-doc
    // CPU work into an O(num_tokens²) table read. The padding rows are
    // guaranteed-zero (pylate's `finalize_embeddings` masks them out),
    // so the sub-matrix we actually read per doc is the same values the
    // scalar CPU path would produce.
    let embeddings_t = embeddings.transpose(1, 2)?.contiguous()?;
    let dots_tensor = embeddings.matmul(&embeddings_t)?;

    let data = transfer_pool_inputs(
        &embeddings,
        &dots_tensor,
        &lengths,
        padded_tokens,
    )?;
    Ok(EncodedBatch {
        doc_ids,
        lengths,
        dimension,
        data,
    })
}

fn transfer_pool_inputs(
    embeddings: &Tensor,
    dots: &Tensor,
    _lengths: &[u32],
    stride: usize,
) -> Result<PoolInputs> {
    #[cfg(feature = "cuda")]
    if embeddings.device().is_cuda()
        && let Some(packed) = cuda::pack(embeddings, dots, _lengths)?
    {
        return Ok(packed);
    }
    Ok(PoolInputs::Padded {
        embeddings: tensor_to_flat_f32(embeddings)?,
        dots: tensor_to_flat_f32(dots)?,
        stride,
    })
}

impl EncodedBatch {
    /// Slice the valid prefix using the encoder lengths, including
    /// legitimate all-zero vectors. Padding never determines a length.
    fn document(
        &self,
        i: usize,
    ) -> Result<(&[f32], token_pool::DotProducts<'_>)> {
        let len = self.lengths[i] as usize * self.dimension;
        let invalid = || {
            Error::Config(format!("invalid pooling inputs for document {i}"))
        };
        match &self.data {
            PoolInputs::Padded {
                embeddings,
                dots,
                stride,
            } => {
                let start = i * stride * self.dimension;
                let matrix = i * stride * stride;
                Ok((
                    embeddings.get(start..start + len).ok_or_else(invalid)?,
                    token_pool::DotProducts::Padded {
                        dots: dots
                            .get(matrix..matrix + stride * stride)
                            .ok_or_else(invalid)?,
                        stride: *stride,
                    },
                ))
            }
            #[cfg(feature = "cuda")]
            PoolInputs::Packed { values, offsets } => {
                let row = values
                    .get(offsets[i]..offsets[i + 1])
                    .ok_or_else(invalid)?;
                let (tokens, upper) =
                    row.split_at_checked(len).ok_or_else(invalid)?;
                Ok((tokens, token_pool::DotProducts::Upper(upper)))
            }
        }
    }
}

fn pool_batch(batch: EncodedBatch) -> Result<Vec<EncodedEmbeddingEntry>> {
    let dimension = batch.dimension;
    let mut entries = Vec::with_capacity(batch.doc_ids.len());
    for (i, &doc_id) in batch.doc_ids.iter().enumerate() {
        let (trimmed, dots) = batch.document(i)?;
        let (stored, stored_tokens) = token_pool::pool_with_dots(
            trimmed,
            batch.lengths[i] as usize,
            dimension,
            TOKEN_POOL_FACTOR,
            dots,
        );

        entries.push((doc_id, stored_tokens, dimension as u32, stored));
    }

    Ok(entries)
}

fn embed_documents_with<E: DocumentEncoder>(
    model: &mut E,
    documents: Vec<(u64, String)>,
) -> Result<Vec<EncodedEmbeddingEntry>> {
    if documents.is_empty() {
        return Ok(vec![]);
    }
    pool_batch(encode_batch(model, documents)?)
}

fn embed_and_store_with<E: DocumentEncoder>(
    model: &mut E,
    db: &EmbeddingDb,
    documents: Vec<(u64, String)>,
) -> Result<usize> {
    let entries = embed_documents_with(model, documents)?;
    let batch_size = entries.len();
    db.batch_store(&entries)?;
    Ok(batch_size)
}

fn embed_and_store_in_batches_with<E, F>(
    model: &mut E,
    db: &EmbeddingDb,
    documents: Vec<(u64, String)>,
    submission_batch_size: usize,
    mut on_progress: F,
) -> Result<usize>
where
    E: DocumentEncoder,
    F: FnMut(usize) + Send,
{
    if submission_batch_size == 0 {
        return Err(Error::Config(
            "embedding submission batch size must be greater than zero"
                .to_string(),
        ));
    }

    // Double-buffer: the producer keeps the GPU busy encoding batch
    // N+1 while a worker thread Ward-pools and stores batch N. The
    // channel bound of one caps host memory at two decoded batches
    // (~65 MB each) and keeps the two stages in lockstep.
    let (sender, receiver) = std::sync::mpsc::sync_channel::<EncodedBatch>(1);
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || -> Result<usize> {
            let mut stored_total = 0;
            while let Ok(encoded) = receiver.recv() {
                let entries = pool_batch(encoded)?;
                db.batch_store(&entries)?;
                stored_total += entries.len();
                on_progress(stored_total);
            }
            Ok(stored_total)
        });

        let mut documents = documents.into_iter();
        loop {
            let batch: Vec<(u64, String)> =
                documents.by_ref().take(submission_batch_size).collect();
            if batch.is_empty() {
                break;
            }
            let encoded = encode_batch(model, batch)?;
            // A closed channel means the worker bailed; fall through
            // to its join to surface the underlying store error.
            if sender.send(encoded).is_err() {
                break;
            }
        }
        drop(sender);

        worker.join().map_err(|_| {
            Error::Config("embedding pooling worker panicked".to_string())
        })?
    })
}

/// Reject invalid model values before Ward linkage or persistence. Both
/// the embeddings and the precomputed similarities are already on the host.
fn tensor_to_flat_f32(tensor: &Tensor) -> Result<Vec<f32>> {
    let flat = tensor
        .flatten_all()
        .map_err(|e| Error::Config(format!("failed to flatten tensor: {e}")))?
        .to_vec1::<f32>()
        .map_err(|e| {
            Error::Config(format!("failed to convert tensor to f32: {e}"))
        })?;
    if !flat.iter().all(|x| x.is_finite()) {
        return Err(Error::NonFiniteEmbedding);
    }
    Ok(flat)
}

/// Load several document embeddings and convert them to tensors.
///
/// The returned `Vec<(doc_id, Option<Tensor>)>` keeps the same order as the
/// input IDs. Missing embeddings come back as `None`.
///
/// Everything is loaded inside one database transaction. Each tensor has shape
/// `[num_tokens, dimension]`.
pub fn batch_load_embedding_tensors(
    db: &EmbeddingDb,
    doc_ids: &[u64],
) -> Result<Vec<(u64, Option<Tensor>)>> {
    let matrices = db.batch_load(doc_ids)?;

    matrices
        .into_iter()
        .map(|(doc_id, matrix_opt)| {
            let tensor_opt = match matrix_opt {
                Some(matrix) => Some(matrix_to_tensor(matrix)?),
                None => None,
            };
            Ok((doc_id, tensor_opt))
        })
        .collect()
}

/// Convert an [`EmbeddingMatrix`] to a Tensor.
///
/// [`EmbeddingMatrix`]: crate::embedding_db::EmbeddingMatrix
fn matrix_to_tensor(
    matrix: crate::embedding_db::EmbeddingMatrix,
) -> Result<Tensor> {
    let num_tokens = matrix.num_tokens as usize;
    let dimension = matrix.dimension as usize;
    Tensor::from_vec(
        matrix.data,
        (num_tokens, dimension),
        &candle_core::Device::Cpu,
    )
    .map_err(|e| {
        Error::Config(format!(
            "failed to create tensor from embedding data: {e}"
        ))
    })
}

/// Load one document embedding from the database and convert it to a tensor.
///
/// Returns `None` when the document has no stored embedding.
///
/// # Examples
///
/// ```
/// # let tmp = tempfile::tempdir().unwrap();
/// use docbert_core::{EmbeddingDb, embedding};
///
/// let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
/// db.store(42, 3, 4, &vec![0.0f32; 12]).unwrap();
///
/// let tensor = embedding::load_embedding_tensor(&db, 42).unwrap().unwrap();
/// assert_eq!(tensor.dims2().unwrap(), (3, 4));
///
/// assert!(embedding::load_embedding_tensor(&db, 999).unwrap().is_none());
/// ```
pub fn load_embedding_tensor(
    db: &EmbeddingDb,
    doc_id: u64,
) -> Result<Option<Tensor>> {
    let matrix = match db.load(doc_id)? {
        Some(m) => m,
        None => return Ok(None),
    };

    let num_tokens = matrix.num_tokens as usize;
    let dimension = matrix.dimension as usize;
    let tensor = Tensor::from_vec(
        matrix.data,
        (num_tokens, dimension),
        &candle_core::Device::Cpu,
    )
    .map_err(|e| {
        Error::Config(format!(
            "failed to create tensor from embedding data: {e}"
        ))
    })?;

    Ok(Some(tensor))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct RecordingEncoder {
        call_sizes: Vec<usize>,
    }

    impl RecordingEncoder {
        fn new() -> Self {
            Self {
                call_sizes: Vec::new(),
            }
        }
    }

    impl DocumentEncoder for RecordingEncoder {
        fn encode_documents(
            &mut self,
            texts: &[String],
        ) -> Result<(Tensor, Vec<u32>)> {
            self.call_sizes.push(texts.len());
            let data = vec![0.0f32; texts.len() * 2];
            let tensor = Tensor::from_vec(
                data,
                (texts.len(), 1, 2),
                &crate::test_util::test_device(),
            )?;
            Ok((tensor, vec![1; texts.len()]))
        }
    }

    struct PaddedEncoder;

    #[test]
    fn invalid_encoder_results_never_reach_pooling() {
        struct Invalid(f32);
        impl DocumentEncoder for Invalid {
            fn encode_documents(
                &mut self,
                _texts: &[String],
            ) -> Result<(Tensor, Vec<u32>)> {
                let row =
                    Tensor::new(&[[[self.0]]], &candle_core::Device::Cpu)?;
                Ok((row, vec![1]))
            }
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            // MAX is finite, but its self dot-product overflows.
            assert!(matches!(
                encode_batch(&mut Invalid(value), vec![(1, String::new())]),
                Err(Error::NonFiniteEmbedding)
            ));
        }
        assert!(
            encode_batch(&mut PaddedEncoder, vec![(1, String::new())]).is_err()
        );
    }

    impl DocumentEncoder for PaddedEncoder {
        fn encode_documents(
            &mut self,
            _texts: &[String],
        ) -> Result<(Tensor, Vec<u32>)> {
            // Two documents, padded to 2 token rows. Each document
            // reports exactly one real token; the trailing row is
            // all-zero padding the tokenizer left behind.
            //
            // Single real rows keep the mandatory pool path a no-op
            // (`pool_document_tokens` short-circuits at
            // `num_tokens <= 1`), so this test stays focused on the
            // slice-by-reported-length invariant without coupling to
            // compression behaviour.
            let data = vec![
                1.0f32, 2.0, 0.0, 0.0, // doc 1: 1 real row + padding
                5.0, 6.0, 0.0, 0.0, // doc 2: 1 real row + padding
            ];
            let tensor = Tensor::from_vec(
                data,
                (2, 2, 2),
                &crate::test_util::test_device(),
            )?;
            Ok((tensor, vec![1, 1]))
        }
    }

    #[test]
    fn embed_documents_slices_by_reported_lengths() {
        let mut encoder = PaddedEncoder;

        let entries = embed_documents_with(
            &mut encoder,
            vec![(1, "short".to_string()), (2, "long".to_string())],
        )
        .unwrap();

        assert_eq!(entries.len(), 2);
        // Each doc reports length 1, so only the first token row
        // (two dims) survives — the tail zero row of the doc's padded
        // slice is dropped by the length slice, not by a zero scan on
        // the row values.
        assert_eq!(entries[0], (1, 1, 2, vec![1.0, 2.0]));
        assert_eq!(entries[1], (2, 1, 2, vec![5.0, 6.0]));
    }

    #[test]
    fn embed_documents_slices_match_lengths_before_storing() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        let mut encoder = PaddedEncoder;

        embed_and_store_with(
            &mut encoder,
            &db,
            vec![(1, "short".to_string()), (2, "long".to_string())],
        )
        .unwrap();

        let first = db.load(1).unwrap().unwrap();
        assert_eq!(first.num_tokens, 1);
        assert_eq!(first.dimension, 2);
        assert_eq!(first.data, vec![1.0, 2.0]);

        let second = db.load(2).unwrap().unwrap();
        assert_eq!(second.num_tokens, 1);
        assert_eq!(second.dimension, 2);
        assert_eq!(second.data, vec![5.0, 6.0]);
    }

    /// Mandatory pooling: a per-doc vector with 4 identical tokens
    /// must collapse below 4 stored rows. With factor-2 pooling Ward
    /// cuts the dendrogram at ⌈4/2⌉ + 1 = 3 clusters (paper §2.1); for
    /// identical inputs every surviving row must still equal (0.6, 0.8)
    /// because mean-pooling identical rows is the row itself.
    #[test]
    fn embed_documents_compresses_redundant_tokens() {
        struct FourIdenticalTokensEncoder;
        impl DocumentEncoder for FourIdenticalTokensEncoder {
            fn encode_documents(
                &mut self,
                _texts: &[String],
            ) -> Result<(Tensor, Vec<u32>)> {
                // One doc, 4 tokens, each row (0.6, 0.8) so cosine
                // distances are all 0 — Ward will merge any pair first.
                let data: Vec<f32> =
                    vec![0.6, 0.8, 0.6, 0.8, 0.6, 0.8, 0.6, 0.8];
                let tensor = Tensor::from_vec(
                    data,
                    (1, 4, 2),
                    &crate::test_util::test_device(),
                )?;
                Ok((tensor, vec![4]))
            }
        }

        let mut encoder = FourIdenticalTokensEncoder;
        let entries =
            embed_documents_with(&mut encoder, vec![(1, "x".into())]).unwrap();
        assert_eq!(entries.len(), 1);
        let (doc_id, num_tokens, dim, data) = &entries[0];
        assert_eq!(*doc_id, 1);
        assert!(
            (*num_tokens as usize) < 4,
            "mandatory pooling must shrink a 4-row redundant doc"
        );
        assert_eq!(*dim, 2);
        assert_eq!(data.len(), (*num_tokens as usize) * 2);
        for row in data.as_chunks::<2>().0 {
            assert!((row[0] - 0.6).abs() < 1e-5);
            assert!((row[1] - 0.8).abs() < 1e-5);
        }
    }

    /// A length above the tensor width means tokens are missing.
    /// Surface the mismatch before writing a truncated document.
    #[test]
    fn embed_documents_rejects_overreported_lengths() {
        struct OverReportingEncoder;
        impl DocumentEncoder for OverReportingEncoder {
            fn encode_documents(
                &mut self,
                _texts: &[String],
            ) -> Result<(Tensor, Vec<u32>)> {
                let data = vec![1.0f32, 2.0];
                let tensor = Tensor::from_vec(
                    data,
                    (1, 1, 2),
                    &crate::test_util::test_device(),
                )?;
                // Claims 9 valid tokens against a tensor that only has 1.
                Ok((tensor, vec![9]))
            }
        }

        let mut encoder = OverReportingEncoder;
        let error = embed_documents_with(&mut encoder, vec![(1, "x".into())])
            .unwrap_err();
        assert!(
            matches!(error, Error::Config(msg) if msg.contains("lengths [9]"))
        );
    }

    /// Property test: for any batch of docs where each doc reports a
    /// length `L` in [0, padded], slicing by length matches the naive
    /// trailing-all-zero scan on a tensor whose tail is actual zeros.
    /// This is the oracle version of the optimisation we just shipped.
    #[hegel::test(test_cases = 200)]
    fn prop_length_slice_matches_zero_scan(tc: hegel::TestCase) {
        use hegel::generators as gs;

        let dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(16));
        let padded: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(32));
        let batch_size: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(8));

        // Build a synthetic [batch, padded, dim] tensor and a
        // `lengths` vec where the first L rows per doc are non-zero
        // and the rest are zero.
        let mut data = vec![0.0f32; batch_size * padded * dim];
        let mut lengths = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let l: usize =
                tc.draw(gs::integers::<usize>().min_value(0).max_value(padded));
            for t in 0..l {
                for d in 0..dim {
                    // Use a non-zero value for valid rows; shape
                    // doesn't matter, only non-zero-ness.
                    data[b * padded * dim + t * dim + d] =
                        (b + t + d + 1) as f32;
                }
            }
            lengths.push(l as u32);
        }

        // Reference: scan trailing all-zero rows per doc, same logic
        // the previous implementation used.
        fn reference_trim(
            data: &[f32],
            batch_size: usize,
            padded: usize,
            dim: usize,
        ) -> Vec<Vec<f32>> {
            (0..batch_size)
                .map(|b| {
                    let start = b * padded * dim;
                    let end = start + padded * dim;
                    let doc = &data[start..end];
                    let mut cut = doc.len();
                    while cut >= dim
                        && doc[cut - dim..cut].iter().all(|&v| v == 0.0)
                    {
                        cut -= dim;
                    }
                    doc[..cut].to_vec()
                })
                .collect()
        }

        let reference = reference_trim(&data, batch_size, padded, dim);
        let batch = EncodedBatch {
            doc_ids: (0..batch_size as u64).collect(),
            lengths,
            data: PoolInputs::Padded {
                embeddings: data,
                dots: vec![0.; batch_size * padded * padded],
                stride: padded,
            },
            dimension: dim,
        };
        let got: Vec<_> = (0..batch_size)
            .map(|i| batch.document(i).unwrap().0)
            .collect();

        assert_eq!(got, reference);
    }

    #[test]
    fn load_nonexistent_returns_none() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        assert!(load_embedding_tensor(&db, 999).unwrap().is_none());
    }

    #[test]
    fn roundtrip_tensor_through_db() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();

        // Manually store an embedding (3 tokens, 4 dimensions)
        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        db.store(42, 3, 4, &data).unwrap();

        // Load it back as a Tensor
        let tensor = load_embedding_tensor(&db, 42).unwrap().unwrap();
        let dims = tensor.dims2().unwrap();
        assert_eq!(dims, (3, 4));

        let flat: Vec<f32> = tensor.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(flat, data);
    }

    #[test]
    fn submission_batches_span_multiple_pylate_internal_batches() {
        const PYLATE_INTERNAL_BATCH_SIZE: usize = 32;

        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        let mut encoder = RecordingEncoder::new();
        let doc_count = PYLATE_INTERNAL_BATCH_SIZE * 3;
        let docs: Vec<(u64, String)> = (0..doc_count)
            .map(|i| (i as u64, format!("doc {i}")))
            .collect();

        let embedded = embed_and_store_in_batches_with(
            &mut encoder,
            &db,
            docs,
            EMBEDDING_SUBMISSION_BATCH_SIZE,
            |_| {},
        )
        .unwrap();

        assert_eq!(embedded, doc_count);
        assert_eq!(db.list_ids().unwrap().len(), doc_count);
        assert!(
            encoder.call_sizes.len()
                < doc_count.div_ceil(PYLATE_INTERNAL_BATCH_SIZE),
            "expected outer submission batching to coalesce work, got {:?}",
            encoder.call_sizes
        );
        assert!(
            encoder
                .call_sizes
                .iter()
                .any(|&size| size > PYLATE_INTERNAL_BATCH_SIZE),
            "expected at least one encode call to span multiple internal pylate batches, got {:?}",
            encoder.call_sizes
        );
    }

    #[test]
    fn submission_batches_report_cumulative_progress() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        let mut encoder = RecordingEncoder::new();
        let docs: Vec<(u64, String)> =
            (0..85).map(|i| (i as u64, format!("doc {i}"))).collect();
        let mut progress_updates = Vec::new();

        let embedded =
            embed_and_store_in_batches_with(&mut encoder, &db, docs, 40, |n| {
                progress_updates.push(n)
            })
            .unwrap();

        assert_eq!(embedded, 85);
        assert_eq!(encoder.call_sizes, vec![40, 40, 5]);
        assert_eq!(progress_updates, vec![40, 80, 85]);
    }

    #[test]
    fn zero_submission_batch_size_is_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let db = EmbeddingDb::open(&tmp.path().join("emb.db")).unwrap();
        let mut encoder = RecordingEncoder::new();

        let err = embed_and_store_in_batches_with(
            &mut encoder,
            &db,
            vec![(1, "doc".to_string())],
            0,
            |_| {},
        )
        .unwrap_err();

        assert!(err.to_string().contains(
            "embedding submission batch size must be greater than zero"
        ));
    }
}
