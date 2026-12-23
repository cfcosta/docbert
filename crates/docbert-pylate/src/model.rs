use std::cmp::Reverse;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use rayon::prelude::*;
use tokenizers::{
    Encoding,
    PaddingParams,
    PaddingStrategy,
    Tokenizer,
    pad_encodings,
};

use crate::{
    builder::{ColbertBuilder, DenseModuleData},
    error::ColbertError,
    modernbert::{Config as ModernBertConfig, ModernBert},
    types::Similarities,
    utils::normalize_l2,
};

/// An enum to abstract over different underlying BERT-based models.
///
/// This allows `ColBERT` to use different architectures like
/// `BertModel` or `ModernBert` without changing the core logic.
///
/// `ModernBert` and `BertModel` have very different struct sizes
/// (`clippy::large_enum_variant` would suggest boxing one), but boxing would
/// add an indirection on the hot forward path and we hold exactly one of
/// these per `ColBERT` anyway, so the size difference is immaterial.
#[allow(clippy::large_enum_variant)]
pub enum BaseModel {
    /// A variant holding a `ModernBert` model.
    ModernBert(ModernBert),
    /// A variant holding a standard `BertModel`.
    Bert(BertModel),
}

impl BaseModel {
    /// Performs a forward pass through the appropriate underlying model.
    fn forward(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        token_type_ids: &Tensor,
    ) -> Result<Tensor, candle_core::Error> {
        match self {
            BaseModel::ModernBert(model) => {
                model.forward(input_ids, attention_mask)
            }
            BaseModel::Bert(model) => {
                model.forward(input_ids, token_type_ids, Some(attention_mask))
            }
        }
    }
}

/// Normalizes embeddings and zeros out masked rows without changing the sequence length.
///
/// This is the fast path used for document encoding. Documents are tokenized with
/// right-padding to the batch longest sequence, so filtering rows out and then padding them
/// back in produces the same layout as simply zeroing the masked rows after normalization.
/// Keeping the whole operation on-device avoids per-row CPU roundtrips and tiny tensor ops.
pub(crate) fn normalize_and_mask_padded(
    embeddings: &Tensor,
    attention_mask: &Tensor,
) -> Result<Tensor, candle_core::Error> {
    let normalized = normalize_l2(embeddings)?;
    let mask = attention_mask.to_dtype(normalized.dtype())?.unsqueeze(2)?;
    normalized.broadcast_mul(&mask)
}

/// Filters rows with a mask, normalizes the kept rows, and pads back to the batch max length.
///
/// Reference implementation retained to back the fast-path parity
/// tests in `mod tests` below — production code paths use
/// [`normalize_mask_and_truncate_right_padded`] instead.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn filter_normalize_and_pad_compact(
    embeddings: &Tensor,
    attention_mask: &Tensor,
    device: &Device,
) -> Result<Tensor, candle_core::Error> {
    let (batch_size, _, dim) = embeddings.dims3()?;
    let dtype = embeddings.dtype();
    let mut processed_embeddings: Vec<Tensor> = Vec::with_capacity(batch_size);
    let mut max_len = 0;

    for i in 0..batch_size {
        let single_embedding = embeddings.i(i)?;
        let single_mask = attention_mask.i(i)?.to_vec1::<u32>()?;

        let mut kept_rows = Vec::new();
        for (j, &mask_val) in single_mask.iter().enumerate() {
            if mask_val == 1 {
                kept_rows.push(single_embedding.i(j)?);
            }
        }

        let (normalized, current_len) = if kept_rows.is_empty() {
            let zeros = Tensor::zeros((1, dim), dtype, device)?;
            (zeros, 1)
        } else {
            let filtered = Tensor::stack(&kept_rows, 0)?;
            let len = filtered.dim(0)?;
            (normalize_l2(&filtered)?, len)
        };

        if current_len > max_len {
            max_len = current_len;
        }
        processed_embeddings.push(normalized);
    }

    let mut padded_tensors = Vec::with_capacity(batch_size);
    for tensor in &processed_embeddings {
        let current_len = tensor.dim(0)?;
        let dim = tensor.dim(1)?;
        let pad_len = max_len - current_len;

        if pad_len > 0 {
            let padding = Tensor::zeros((pad_len, dim), dtype, device)?;
            let padded = Tensor::cat(&[tensor, &padding], 0)?;
            padded_tensors.push(padded);
        } else {
            padded_tensors.push(tensor.clone());
        }
    }

    Tensor::stack(&padded_tensors, 0)
}

/// Fast path for right-padded masks: normalize on-device, zero masked rows, then trim the
/// shared padded suffix down to the batch's maximum valid length.
pub(crate) fn normalize_mask_and_truncate_right_padded(
    embeddings: &Tensor,
    attention_mask: &Tensor,
    max_len: usize,
) -> Result<Tensor, candle_core::Error> {
    let masked = normalize_and_mask_padded(embeddings, attention_mask)?;
    masked.narrow(1, 0, max_len.max(1))
}

pub(crate) fn concatenate_embedding_batches(
    embeddings: Vec<Tensor>,
) -> Result<Tensor, candle_core::Error> {
    if embeddings.is_empty() {
        return Err(candle_core::Error::Msg(
            "embedding batches cannot be empty".into(),
        ));
    }
    if embeddings.len() == 1 {
        return Ok(embeddings.into_iter().next().unwrap());
    }

    let mut max_tokens = 0;
    let mut needs_padding = false;
    for batch in &embeddings {
        let (_, tokens, _) = batch.dims3()?;
        if max_tokens == 0 {
            max_tokens = tokens;
        } else if tokens != max_tokens {
            needs_padding = true;
            max_tokens = max_tokens.max(tokens);
        }
    }

    if !needs_padding {
        return Tensor::cat(&embeddings, 0);
    }

    let mut padded_batches = Vec::with_capacity(embeddings.len());
    for batch in embeddings {
        let (batch_size, tokens, dim) = batch.dims3()?;
        if tokens == max_tokens {
            padded_batches.push(batch);
            continue;
        }

        let padding = Tensor::zeros(
            (batch_size, max_tokens - tokens, dim),
            batch.dtype(),
            batch.device(),
        )?;
        padded_batches.push(Tensor::cat(&[&batch, &padding], 1)?);
    }

    Tensor::cat(&padded_batches, 0)
}

/// Computes MaxSim similarity scores between query and document embeddings.
///
/// `queries_embeddings` has shape `(n_queries, q_tokens, dim)` and
/// `documents_embeddings` has shape `(n_documents, d_tokens, dim)`. The
/// returned matrix is `(n_queries, n_documents)` where each entry is
/// `Σ_t max_k dot(Q[i,t], D[j,k])`.
pub(crate) fn compute_similarities(
    queries_embeddings: &Tensor,
    documents_embeddings: &Tensor,
) -> Result<Similarities, ColbertError> {
    let scores =
        compute_raw_similarity(queries_embeddings, documents_embeddings)?;
    let max_scores = scores.max(3)?;
    let similarities = max_scores.sum(2)?;
    let similarities_vec = similarities.to_vec2::<f32>()?;
    Ok(Similarities {
        data: similarities_vec,
    })
}

/// Computes the raw, un-reduced similarity matrix between query and document embeddings.
///
/// Output shape is `(n_queries, n_documents, q_tokens, d_tokens)` where each
/// entry is `dot(Q[i,t], D[j,k])`.
pub(crate) fn compute_raw_similarity(
    queries_embeddings: &Tensor,
    documents_embeddings: &Tensor,
) -> Result<Tensor, ColbertError> {
    queries_embeddings
        .unsqueeze(1)?
        .broadcast_matmul(&documents_embeddings.transpose(1, 2)?.unsqueeze(0)?)
        .map_err(ColbertError::from)
}

/// Builds the Dense layer chain from raw module bytes.
///
/// Each entry's `config.json` must be `{ in_features, out_features, bias,
/// activation_function, use_residual? }`. We only support bias=false and
/// `activation_function == "torch.nn.modules.linear.Identity"` because every
/// PyLate ColBERT model we ship is built that way; anything else is a
/// fail-fast in the loader rather than a silently-wrong projection.
pub(crate) fn build_dense_layers(
    dense_modules: &[DenseModuleData],
    dtype: DType,
    device: &Device,
) -> Result<Vec<DenseLayer>, ColbertError> {
    const SUPPORTED_ACTIVATION: &str = "torch.nn.modules.linear.Identity";

    let mut layers = Vec::with_capacity(dense_modules.len());
    for (idx, module) in dense_modules.iter().enumerate() {
        let cfg: serde_json::Value =
            serde_json::from_slice(&module.config_bytes)?;

        let activation = cfg["activation_function"]
            .as_str()
            .unwrap_or(SUPPORTED_ACTIVATION);
        if activation != SUPPORTED_ACTIVATION {
            return Err(ColbertError::Operation(format!(
                "Dense module {idx}: unsupported activation_function '{activation}' (only {SUPPORTED_ACTIVATION} is supported)"
            )));
        }
        if cfg["bias"].as_bool().unwrap_or(false) {
            return Err(ColbertError::Operation(format!(
                "Dense module {idx}: bias=true is not supported"
            )));
        }
        let in_features = cfg["in_features"].as_u64().ok_or_else(|| {
            ColbertError::Operation(format!(
                "Dense module {idx}: missing 'in_features'"
            ))
        })? as usize;
        let out_features = cfg["out_features"].as_u64().ok_or_else(|| {
            ColbertError::Operation(format!(
                "Dense module {idx}: missing 'out_features'"
            ))
        })? as usize;
        let use_residual = cfg["use_residual"].as_bool().unwrap_or(false);

        let vb = VarBuilder::from_slice_safetensors(
            &module.weights_bytes,
            dtype,
            device,
        )?;
        let linear = candle_nn::linear_no_bias(
            in_features,
            out_features,
            vb.pp("linear"),
        )?;
        let residual = if use_residual {
            Some(candle_nn::linear_no_bias(
                in_features,
                out_features,
                vb.pp("residual"),
            )?)
        } else {
            None
        };
        layers.push(DenseLayer { linear, residual });
    }
    Ok(layers)
}

/// One Dense projection layer in the SentenceTransformers pipeline.
///
/// Mirrors PyLate's `Dense` module: a linear projection optionally summed
/// with a parallel learned `residual` projection of the same shape. Both
/// branches are bias-free in every model we ship, and the activation in the
/// model's `config.json` is always `torch.nn.modules.linear.Identity`, so
/// this struct doesn't carry an activation.
#[derive(Clone)]
pub(crate) struct DenseLayer {
    pub(crate) linear: Linear,
    pub(crate) residual: Option<Linear>,
}

impl DenseLayer {
    pub(crate) fn project_all(
        layers: &[Self],
        token_embeddings: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let mut iter = layers.iter();
        let first = iter
            .next()
            .expect("ColBERT::new guarantees at least one Dense layer");
        let mut out = first.forward(token_embeddings)?;
        for layer in iter {
            out = layer.forward(&out)?;
        }
        // Everything downstream (normalization, MaxSim, storage) contracts
        // on F32 embeddings; a half-precision trunk ends here. No-op clone
        // when the trunk already runs in F32.
        out.to_dtype(DType::F32)
    }

    /// Applies the dense layer: `linear(x) + residual(x)` when residual is
    /// present, else just `linear(x)`.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
    ) -> Result<Tensor, candle_core::Error> {
        let proj = self.linear.forward(x)?;
        match &self.residual {
            Some(residual) => proj + residual.forward(x)?,
            None => Ok(proj),
        }
    }
}

/// The main ColBERT model structure.
///
/// This struct encapsulates the language model, the chain of Dense
/// projection layers declared in `modules.json`, the tokenizer, and all
/// necessary configuration for performing encoding and similarity
/// calculations based on the ColBERT architecture.
pub struct ColBERT {
    #[cfg(feature = "cuda")]
    pub(crate) query_graph: Option<crate::query_graph::Worker>,
    pub(crate) model: BaseModel,
    pub(crate) dense_layers: Vec<DenseLayer>,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) mask_token_id: u32,
    pub(crate) mask_token: String,
    pub(crate) query_prefix: String,
    pub(crate) document_prefix: String,
    pub(crate) query_prompt: String,
    pub(crate) document_prompt: String,
    pub(crate) do_query_expansion: bool,
    pub(crate) attend_to_expansion_tokens: bool,
    pub(crate) query_length: usize,
    pub document_length: usize,
    pub(crate) batch_size: usize,
    /// The device (CPU or GPU) on which the model is loaded.
    pub device: Device,
    /// The dtype the transformer trunk and Dense projection run in.
    /// Public embedding tensors are always F32 regardless of this value.
    pub dtype: DType,
    #[cfg(feature = "cuda")]
    batch_worker: Option<BatchWorker>,
}

#[cfg(feature = "cuda")]
struct BatchWorker {
    model: Box<ColBERT>,
    pool: rayon::ThreadPool,
    #[cfg(test)]
    batches_encoded: std::sync::atomic::AtomicUsize,
}

/// One tokenized batch, ready for a model forward pass.
///
/// `valid_lens` are the per-row attention-mask sums in caller order —
/// the true token counts regardless of how the rows were padded. The
/// CUDA varlen paths key their packing and flash `cu_seqlens` on them,
/// so they must never be read from padded encoding widths.
pub(crate) struct TokenizedBatch {
    pub(crate) token_ids: Tensor,
    pub(crate) attention_mask: Tensor,
    pub(crate) token_type_ids: Tensor,
    /// Longest valid row in the batch (never zero).
    pub(crate) max_valid_len: usize,
    pub(crate) valid_lens: Vec<usize>,
}

impl ColBERT {
    /// Creates a new instance of the `ColBERT` model from byte buffers.
    ///
    /// `dense_modules` carries the ordered list of Dense projection layers
    /// declared in `modules.json`. They are applied left-to-right after the
    /// transformer, with the last layer's `out_features` as the final stored
    /// embedding dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        weights: Vec<u8>,
        dense_modules: Vec<DenseModuleData>,
        tokenizer_bytes: Vec<u8>,
        config_bytes: Vec<u8>,
        query_prefix: String,
        document_prefix: String,
        query_prompt: String,
        document_prompt: String,
        mask_token: String,
        do_query_expansion: bool,
        attend_to_expansion_tokens: bool,
        query_length: Option<usize>,
        document_length: Option<usize>,
        batch_size: Option<usize>,
        device: &Device,
        dtype: Option<DType>,
    ) -> Result<Self, ColbertError> {
        Self::load(
            weights,
            dense_modules,
            tokenizer_bytes,
            config_bytes,
            query_prefix,
            document_prefix,
            query_prompt,
            document_prompt,
            mask_token,
            do_query_expansion,
            attend_to_expansion_tokens,
            query_length,
            document_length,
            batch_size,
            device,
            dtype,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        weights: Vec<u8>,
        dense_modules: Vec<DenseModuleData>,
        tokenizer_bytes: Vec<u8>,
        config_bytes: Vec<u8>,
        query_prefix: String,
        document_prefix: String,
        query_prompt: String,
        document_prompt: String,
        mask_token: String,
        do_query_expansion: bool,
        attend_to_expansion_tokens: bool,
        query_length: Option<usize>,
        document_length: Option<usize>,
        batch_size: Option<usize>,
        device: &Device,
        dtype: Option<DType>,
        should_parallelize_cuda_batches: bool,
    ) -> Result<Self, ColbertError> {
        if dense_modules.is_empty() {
            return Err(ColbertError::Operation(
                "ColBERT requires at least one Dense projection layer".into(),
            ));
        }

        let config_value: serde_json::Value =
            serde_json::from_slice(&config_bytes)?;
        let architectures = config_value["architectures"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ColbertError::Operation(
                    "Missing or invalid 'architectures' in config.json".into(),
                )
            })?;

        // BF16 reduces GEMM traffic and uses tensor cores. It changes
        // embeddings and can change rankings. See docs/cuda-audit.md.
        // Only ModernBERT is validated in half precision; other
        // architectures keep F32 unless the caller opts in explicitly.
        // F16 can overflow outside ±65504. Keep it opt-in.
        let dtype = dtype.unwrap_or({
            if architectures == "ModernBertModel" && device.is_cuda() {
                DType::BF16
            } else {
                DType::F32
            }
        });

        #[cfg(not(feature = "cuda"))]
        let _ = should_parallelize_cuda_batches;
        #[cfg(feature = "cuda")]
        let should_parallelize_cuda_batches = should_parallelize_cuda_batches
            && device.is_cuda()
            && dtype == DType::BF16;
        #[cfg(feature = "cuda")]
        let primary_device = if should_parallelize_cuda_batches {
            // Explicit streams keep the same CUDA stream across Rayon threads.
            Device::Cuda(candle_core::CudaDevice::new_with_stream(
                device.as_cuda_device()?.cuda_stream().context().ordinal(),
            )?)
        } else {
            device.clone()
        };
        #[cfg(feature = "cuda")]
        let device = &primary_device;

        let vb = VarBuilder::from_buffered_safetensors(weights, dtype, device)?;
        let tokenizer = Tokenizer::from_bytes(&tokenizer_bytes)?;
        let mask_token_id =
            tokenizer.token_to_id(mask_token.as_str()).ok_or_else(|| {
                ColbertError::Operation(format!(
                    "Token '{}' not found in the tokenizer's vocabulary.",
                    mask_token
                ))
            })?;

        // Reuse checkpoint bytes while loading fresh tensors and caches per device.
        let load_model = |device: &Device| -> Result<Self, ColbertError> {
            let vb = vb.clone().set_device(device.clone());
            let model = match architectures {
                "ModernBertModel" => {
                    let config = ModernBertConfig::from_checkpoint(
                        config_value.clone(),
                    )?;
                    BaseModel::ModernBert(ModernBert::load(vb, &config)?)
                }
                "BertForMaskedLM" | "BertModel" => {
                    let config: BertConfig =
                        serde_json::from_slice(&config_bytes)?;
                    BaseModel::Bert(BertModel::load(vb, &config)?)
                }
                arch => {
                    return Err(ColbertError::Operation(format!(
                        "Unsupported architecture: {}",
                        arch
                    )));
                }
            };
            let dense_layers =
                build_dense_layers(&dense_modules, dtype, device)?;
            Ok(Self {
                #[cfg(feature = "cuda")]
                query_graph: None,
                model,
                dense_layers,
                tokenizer: tokenizer.clone(),
                mask_token_id,
                mask_token: mask_token.clone(),
                query_prefix: query_prefix.clone(),
                document_prefix: document_prefix.clone(),
                query_prompt: query_prompt.clone(),
                document_prompt: document_prompt.clone(),
                do_query_expansion,
                attend_to_expansion_tokens: do_query_expansion
                    && attend_to_expansion_tokens,
                query_length: query_length.unwrap_or(32),
                document_length: document_length.unwrap_or(180),
                batch_size: batch_size.unwrap_or(32),
                device: device.clone(),
                dtype,
                #[cfg(feature = "cuda")]
                batch_worker: None,
            })
        };
        let model = load_model(device)?;
        #[cfg(feature = "cuda")]
        let model = if should_parallelize_cuda_batches {
            let worker_device =
                Device::Cuda(candle_core::CudaDevice::new_with_stream(
                    device.as_cuda_device()?.cuda_stream().context().ordinal(),
                )?);
            let worker = load_model(&worker_device)?;
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .thread_name(|index| format!("colbert-batch-{index}"))
                .build()
                .map_err(|error| ColbertError::Operation(error.to_string()))?;
            Self {
                batch_worker: Some(BatchWorker {
                    model: Box::new(worker),
                    pool,
                    #[cfg(test)]
                    batches_encoded: std::sync::atomic::AtomicUsize::new(0),
                }),
                ..model
            }
        } else {
            model
        };
        Ok(model)
    }

    /// Creates a `ColbertBuilder` to construct a `ColBERT` model from a Hugging Face repository.
    pub fn from(repo_id: &str) -> ColbertBuilder {
        ColbertBuilder::new(repo_id)
    }

    /// Finalizes projected embeddings after the linear layer.
    ///
    /// Queries without query expansion and documents both use an on-device right-padding fast
    /// path that preserves the same batch max token count while avoiding row-by-row CPU work.
    fn finalize_embeddings(
        &self,
        projected_embeddings: &Tensor,
        attention_mask: &Tensor,
        max_valid_len: usize,
        is_query: bool,
    ) -> Result<Tensor, candle_core::Error> {
        if is_query && self.do_query_expansion {
            normalize_l2(projected_embeddings).map_err(candle_core::Error::from)
        } else {
            normalize_mask_and_truncate_right_padded(
                projected_embeddings,
                attention_mask,
                max_valid_len,
            )
        }
    }

    /// Applies the full Dense projection chain: `dense_layers[0]` first,
    /// then `dense_layers[1]`, and so on. The constructor guarantees the
    /// chain has at least one layer, so this never returns the input
    /// unchanged.
    pub(crate) fn project(
        &self,
        token_embeddings: &Tensor,
    ) -> Result<Tensor, candle_core::Error> {
        DenseLayer::project_all(&self.dense_layers, token_embeddings)
    }

    /// Compute the post-truncation token count for each document sentence.
    ///
    /// Mirrors the prefix + prompt + tokenization pipeline used inside
    /// [`encode`] for documents so the returned lengths match the
    /// per-row valid-token count of the encoded tensor exactly. Used by
    /// callers that need to slice the padded output tensor without
    /// scanning for all-zero rows on the host.
    pub fn document_token_lengths(
        &mut self,
        sentences: &[String],
    ) -> Result<Vec<u32>, ColbertError> {
        if sentences.is_empty() {
            return Ok(Vec::new());
        }
        let _ = self.tokenizer.with_truncation(Some(
            tokenizers::TruncationParams {
                max_length: self.document_length,
                ..Default::default()
            },
        ));
        // `encode_batch_fast` is the tokenizer's per-call fast path; we
        // skip padding here because padding doesn't contribute to the
        // valid-token count we care about.
        self.tokenizer.with_padding(None);

        let prompt = self.document_prompt.as_str();
        let prefix = self.document_prefix.as_str();
        let prefixed_texts: Vec<String> =
            if prompt.is_empty() && prefix.is_empty() {
                sentences.to_vec()
            } else {
                sentences
                    .iter()
                    .map(|text| format!("{prefix}{prompt}{text}"))
                    .collect()
            };

        let encodings =
            self.tokenizer.encode_batch_fast(prefixed_texts, true)?;
        Ok(encodings.iter().map(|e| e.get_ids().len() as u32).collect())
    }

    /// Encode documents and return `(Tensor, per_doc_valid_token_counts)`.
    ///
    /// The lengths are returned in the caller-supplied order and index
    /// directly into the returned 3D tensor's `axis=1`: row `i` has the
    /// first `lengths[i]` rows populated with L2-normalized embeddings,
    /// and the remaining rows (up to the batch's padded length) zeroed
    /// by [`finalize_embeddings`].
    ///
    /// Intended for the docbert indexing path, which slices the tensor
    /// per-doc before serializing embeddings. Returning real counts
    /// lets callers skip the previous O(padded_tokens · dim) per-doc
    /// all-zero scan.
    pub fn encode_documents_with_lengths(
        &mut self,
        sentences: &[String],
    ) -> Result<(Tensor, Vec<u32>), ColbertError> {
        self.encode_with_lengths(sentences, false)
    }

    /// Encodes a batch of sentences (queries or documents) into embeddings.
    ///
    /// On CPU, this method leverages Rayon for parallel batch processing
    /// to accelerate encoding. CUDA document batches can use two streams when opted in.
    pub fn encode(
        &mut self,
        sentences: &[String],
        is_query: bool,
    ) -> Result<Tensor, ColbertError> {
        Ok(self.encode_with_lengths(sentences, is_query)?.0)
    }

    /// [`encode`] plus per-sentence valid-token counts, read off the
    /// tokenization each encode path performs anyway — no second
    /// tokenizer pass. For queries the counts are the pre-expansion
    /// token counts (mask sums), which callers currently ignore.
    fn encode_with_lengths(
        &mut self,
        sentences: &[String],
        is_query: bool,
    ) -> Result<(Tensor, Vec<u32>), ColbertError> {
        if sentences.is_empty() {
            return Err(ColbertError::Operation(
                "Input sentences cannot be empty.".into(),
            ));
        }

        let prompt = if is_query {
            &self.query_prompt
        } else {
            &self.document_prompt
        };
        let prompted: Vec<String>;
        let sentences: &[String] = if prompt.is_empty() {
            sentences
        } else {
            prompted =
                sentences.iter().map(|s| format!("{prompt}{s}")).collect();
            &prompted
        };

        if self.device.is_cpu() {
            let mut tokenized_batches = Vec::new();
            for batch_sentences in sentences.chunks(self.batch_size) {
                tokenized_batches
                    .push(self.tokenize(batch_sentences, is_query)?);
            }
            let lengths: Vec<u32> = tokenized_batches
                .iter()
                .flat_map(|batch| {
                    batch.valid_lens.iter().map(|&len| len as u32)
                })
                .collect();

            let all_embeddings = tokenized_batches
                .into_par_iter()
                .map(|batch: TokenizedBatch| -> Result<Tensor, ColbertError> {
                    let token_embeddings = self.model.forward(
                        &batch.token_ids,
                        &batch.attention_mask,
                        &batch.token_type_ids,
                    )?;
                    let token_embeddings = if token_embeddings.is_contiguous() {
                        token_embeddings
                    } else {
                        token_embeddings.contiguous()?
                    };
                    let projected_embeddings =
                        self.project(&token_embeddings)?;

                    self.finalize_embeddings(
                        &projected_embeddings,
                        &batch.attention_mask,
                        batch.max_valid_len,
                        is_query,
                    )
                    .map_err(ColbertError::from)
                })
                .collect::<Result<Vec<_>, _>>()?;

            let embeddings = concatenate_embedding_batches(all_embeddings)
                .map_err(ColbertError::from)?;
            return Ok((embeddings, lengths));
        }

        // Fallback to sequential processing for GPU, WASM, or other devices.
        // ModernBERT documents on CUDA always take the sorted path: its
        // flash varlen/unmasked kernels beat the eager masked forward at
        // any batch size, and small batches just skip the batching loop.
        let use_sorted_document_path = !is_query
            && (sentences.len() > self.batch_size
                || (self.device.is_cuda()
                    && matches!(&self.model, BaseModel::ModernBert(_))));
        if use_sorted_document_path {
            let texts_with_prefix: Vec<_> = sentences
                .iter()
                .map(|text| format!("{}{}", self.document_prefix, text))
                .collect();
            let _ = self.tokenizer.with_truncation(Some(
                tokenizers::TruncationParams {
                    max_length: self.document_length,
                    ..Default::default()
                },
            ));
            self.tokenizer.with_padding(None);

            let encodings =
                self.tokenizer.encode_batch_fast(texts_with_prefix, true)?;
            // Pre-padding widths are the true post-truncation token
            // counts; grab them in caller order before the sort.
            let lengths: Vec<u32> = encodings
                .iter()
                .map(|encoding| encoding.get_ids().len() as u32)
                .collect();
            let mut indexed_encodings: Vec<(usize, Encoding)> =
                encodings.into_iter().enumerate().collect();
            indexed_encodings.sort_unstable_by_key(|(_, encoding)| {
                Reverse(encoding.get_ids().len())
            });

            let mut inverse = vec![0u32; indexed_encodings.len()];
            for (sorted_idx, (original_idx, _)) in
                indexed_encodings.iter().enumerate()
            {
                inverse[*original_idx] = sorted_idx as u32;
            }
            let inverse_len = inverse.len();
            let mut sorted_encodings: Vec<Encoding> = indexed_encodings
                .into_iter()
                .map(|(_, encoding)| encoding)
                .collect();

            let mut all_embeddings = Vec::with_capacity(
                sorted_encodings.len().div_ceil(self.batch_size),
            );
            let max_tokens_per_batch =
                self.batch_size * self.document_length.max(1);
            let mut batch_sizes = Vec::new();
            let mut batch_start = 0usize;
            while batch_start < sorted_encodings.len() {
                let first_len =
                    sorted_encodings[batch_start].get_ids().len().max(1);
                let batch_cap = (max_tokens_per_batch / first_len).max(1);
                let batch_end =
                    (batch_start + batch_cap).min(sorted_encodings.len());
                batch_sizes.push(batch_end - batch_start);
                batch_start = batch_end;
            }
            let mut remaining_encodings = sorted_encodings.as_mut_slice();
            for pair in batch_sizes.chunks(2) {
                let (first, remaining) =
                    remaining_encodings.split_at_mut(pair[0]);
                remaining_encodings = remaining;
                #[cfg(feature = "cuda")]
                if let Some(worker) =
                    self.batch_worker.as_ref().filter(|_| pair.len() == 2)
                {
                    use candle_core::cuda_backend::WrapErr;

                    let (second, remaining) =
                        remaining_encodings.split_at_mut(pair[1]);
                    remaining_encodings = remaining;
                    let (first, second) = worker.pool.install(|| {
                        rayon::join(
                            || self.encode_document_batch(first),
                            || worker.model.encode_document_batch(second),
                        )
                    });
                    let first = first?;
                    let second = second?;
                    #[cfg(test)]
                    worker
                        .batches_encoded
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let primary_stream =
                        self.device.as_cuda_device()?.cuda_stream();
                    let worker_stream =
                        worker.model.device.as_cuda_device()?.cuda_stream();
                    // Order the device-to-device copy after worker finalization.
                    primary_stream.join(&worker_stream).w()?;
                    let worker_embeddings = second.to_device(&self.device)?;
                    // Keep the source allocation alive until the copy finishes.
                    worker_stream.join(&primary_stream).w()?;
                    all_embeddings.extend([first, worker_embeddings]);
                    continue;
                }
                all_embeddings.push(self.encode_document_batch(first)?);
                if let Some(&second_size) = pair.get(1) {
                    let (second, remaining) =
                        remaining_encodings.split_at_mut(second_size);
                    remaining_encodings = remaining;
                    all_embeddings.push(self.encode_document_batch(second)?);
                }
            }

            let embeddings = concatenate_embedding_batches(all_embeddings)
                .map_err(ColbertError::from)?;
            let restore_indices =
                Tensor::from_vec(inverse, inverse_len, &self.device)?;
            let embeddings = embeddings.index_select(&restore_indices, 0)?;
            return Ok((embeddings, lengths));
        }

        let mut all_embeddings =
            Vec::with_capacity(sentences.len().div_ceil(self.batch_size));
        let mut lengths: Vec<u32> = Vec::with_capacity(sentences.len());
        for batch_sentences in sentences.chunks(self.batch_size) {
            let encodings = self.tokenize_inputs(batch_sentences, is_query)?;
            #[cfg(feature = "cuda")]
            if is_query && sentences.len() == 1 && self.query_graph.is_some() {
                if let Some((embedding, len)) =
                    encodings.first().and_then(|e| self.replay_query(e))
                {
                    return Ok((embedding, vec![len]));
                }
            }
            let batch = self.tensorize_encodings(&encodings, is_query)?;
            drop(encodings);
            lengths.extend(batch.valid_lens.iter().map(|&len| len as u32));

            // ModernBERT queries on CUDA skip the eager masked forward:
            // fully valid batches attend everything (unmasked flash),
            // expansion-padded batches keep every row as a query but
            // only valid prefixes as keys (flash varlen), matching the
            // eager mask, which only masks key columns.
            #[cfg(feature = "cuda")]
            let token_embeddings = if let (true, BaseModel::ModernBert(model)) =
                (is_query && self.device.is_cuda(), &self.model)
            {
                let seq_len = batch.token_ids.dim(1)?;
                if batch.valid_lens.iter().all(|&len| len == seq_len) {
                    model.forward_unmasked(&batch.token_ids)?
                } else {
                    model.forward_query_varlen(
                        &batch.token_ids,
                        &batch.valid_lens,
                    )?
                }
            } else {
                self.model.forward(
                    &batch.token_ids,
                    &batch.attention_mask,
                    &batch.token_type_ids,
                )?
            };
            #[cfg(not(feature = "cuda"))]
            let token_embeddings = self.model.forward(
                &batch.token_ids,
                &batch.attention_mask,
                &batch.token_type_ids,
            )?;

            let token_embeddings = if token_embeddings.is_contiguous() {
                token_embeddings
            } else {
                token_embeddings.contiguous()?
            };

            let projected_embeddings = self.project(&token_embeddings)?;

            let final_embeddings = self.finalize_embeddings(
                &projected_embeddings,
                &batch.attention_mask,
                batch.max_valid_len,
                is_query,
            )?;

            all_embeddings.push(final_embeddings);
        }

        let embeddings = concatenate_embedding_batches(all_embeddings)
            .map_err(ColbertError::from)?;
        Ok((embeddings, lengths))
    }

    /// Calculates MaxSim across every supplied document token. Trim
    /// right padding first, since a zero row can beat a negative match.
    /// Use [`Self::encode_documents_with_lengths`] to get the valid lengths.
    pub fn similarity(
        &self,
        queries_embeddings: &Tensor,
        documents_embeddings: &Tensor,
    ) -> Result<Similarities, ColbertError> {
        compute_similarities(queries_embeddings, documents_embeddings)
    }

    /// Computes the raw, un-reduced similarity matrix between query and document embeddings.
    pub fn raw_similarity(
        &self,
        queries_embeddings: &Tensor,
        documents_embeddings: &Tensor,
    ) -> Result<Tensor, ColbertError> {
        compute_raw_similarity(queries_embeddings, documents_embeddings)
    }

    fn encode_document_batch(
        &self,
        batch_encodings: &mut [Encoding],
    ) -> Result<Tensor, ColbertError> {
        let first_len = batch_encodings
            .first()
            .map_or(0, |encoding| encoding.get_ids().len());
        let last_len = batch_encodings
            .last()
            .map_or(0, |encoding| encoding.get_ids().len());
        let has_padding = first_len != last_len;
        if has_padding {
            pad_encodings(
                batch_encodings,
                &PaddingParams {
                    strategy: PaddingStrategy::BatchLongest,
                    ..Default::default()
                },
            )?;
        }
        // The batch's valid_lens come from attention-mask sums,
        // which keep zeros on padding — never from the padded
        // encoding widths, or flash varlen would attend [PAD]
        // keys.
        let batch = self.tensorize_encodings(batch_encodings, false)?;

        let token_embeddings = {
            #[cfg(feature = "cuda")]
            {
                if !has_padding {
                    if let BaseModel::ModernBert(model) = &self.model {
                        model.forward_unmasked(&batch.token_ids)?
                    } else {
                        self.model.forward(
                            &batch.token_ids,
                            &batch.attention_mask,
                            &batch.token_type_ids,
                        )?
                    }
                } else if let BaseModel::ModernBert(model) = &self.model {
                    model.forward_varlen_padded(
                        &batch.token_ids,
                        &batch.valid_lens,
                    )?
                } else {
                    self.model.forward(
                        &batch.token_ids,
                        &batch.attention_mask,
                        &batch.token_type_ids,
                    )?
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                self.model.forward(
                    &batch.token_ids,
                    &batch.attention_mask,
                    &batch.token_type_ids,
                )?
            }
        };
        let token_embeddings = if token_embeddings.is_contiguous() {
            token_embeddings
        } else {
            token_embeddings.contiguous()?
        };
        let projected_embeddings = self.project(&token_embeddings)?;
        self.finalize_embeddings(
            &projected_embeddings,
            &batch.attention_mask,
            batch.max_valid_len,
            false,
        )
        .map_err(ColbertError::from)
    }

    fn tensorize_encodings(
        &self,
        encodings: &[Encoding],
        is_query: bool,
    ) -> Result<TokenizedBatch, ColbertError> {
        let device = &self.device;
        let batch_size = encodings.len();
        if batch_size == 0 {
            return Err(ColbertError::Operation(
                "Input sentences cannot be empty.".into(),
            ));
        }

        // Collect tokenization outputs into flat vectors, summing each
        // row's attention mask along the way: the mask keeps zeros on
        // padding even after `pad_encodings` mutates the ids, so these
        // sums are the true per-row lengths the CUDA varlen paths key
        // on.
        let seq_len = encodings.first().map_or(0, |e| e.get_ids().len());
        let attend_to_all = is_query && self.attend_to_expansion_tokens;
        let needs_token_type_ids = matches!(&self.model, BaseModel::Bert(_));
        let flat_len = batch_size * seq_len;
        let mut ids_vec = Vec::<u32>::with_capacity(flat_len);
        let mut mask_vec = Vec::<u32>::with_capacity(flat_len);
        let mut valid_lens = Vec::with_capacity(batch_size);
        let mut type_ids_vec =
            needs_token_type_ids.then(|| Vec::<u32>::with_capacity(flat_len));
        for enc in encodings {
            ids_vec.extend(enc.get_ids());
            let mut valid_len = 0usize;
            for &mask in enc.get_attention_mask() {
                valid_len += mask as usize;
                mask_vec.push(mask);
            }
            valid_lens.push(if attend_to_all {
                seq_len.max(1)
            } else {
                valid_len.max(1)
            });
            if let Some(type_ids_vec) = type_ids_vec.as_mut() {
                type_ids_vec.extend(enc.get_type_ids());
            }
        }
        let max_valid_len = valid_lens.iter().copied().max().unwrap_or(1);

        let token_ids =
            Tensor::from_vec(ids_vec, (batch_size, seq_len), device)?;
        let mut attention_mask =
            Tensor::from_vec(mask_vec, (batch_size, seq_len), device)?;
        let token_type_ids = match type_ids_vec {
            Some(type_ids_vec) => {
                Tensor::from_vec(type_ids_vec, (batch_size, seq_len), device)?
            }
            None => Tensor::zeros((1, 1), DType::U32, device)?,
        };

        if attend_to_all {
            attention_mask = attention_mask.ones_like()?;
        }

        Ok(TokenizedBatch {
            token_ids,
            attention_mask,
            token_type_ids,
            max_valid_len,
            valid_lens,
        })
    }

    /// Tokenizes a batch of texts, applying specific logic for queries and documents.
    pub(crate) fn tokenize(
        &mut self,
        texts: &[String],
        is_query: bool,
    ) -> Result<TokenizedBatch, ColbertError> {
        let encodings = self.tokenize_inputs(texts, is_query)?;
        self.tensorize_encodings(&encodings, is_query)
    }

    fn tokenize_inputs(
        &mut self,
        texts: &[String],
        is_query: bool,
    ) -> Result<Vec<Encoding>, ColbertError> {
        let (prefix, max_length) = if is_query {
            (self.query_prefix.as_str(), self.query_length)
        } else {
            (self.document_prefix.as_str(), self.document_length)
        };

        let texts_with_prefix: Vec<_> = texts
            .iter()
            .map(|text| format!("{}{}", prefix, text))
            .collect();

        let _ = self.tokenizer.with_truncation(Some(
            tokenizers::TruncationParams {
                max_length,
                ..Default::default()
            },
        ));

        let padding_params = if is_query {
            PaddingParams {
                strategy: PaddingStrategy::Fixed(max_length),
                pad_id: self.mask_token_id,
                pad_token: self.mask_token.clone(),
                ..Default::default()
            }
        } else {
            PaddingParams {
                strategy: PaddingStrategy::BatchLongest,
                ..Default::default()
            }
        };
        self.tokenizer.with_padding(Some(padding_params));

        Ok(self.tokenizer.encode_batch_fast(texts_with_prefix, true)?)
    }
}

/// Test-only device selector shared by `mod tests` and `mod hegel_tests`.
///
/// Prefers CUDA when the `cuda` feature is on, Metal when `metal` is on,
/// and falls back to CPU — with a runtime fall-back to CPU when the
/// preferred accelerator can't be initialised (typical on CI builds of
/// `--features cuda` without a GPU). Matches the selection order in
/// `ColBERT::with_device`, so tests run on the same backend production
/// encodes would use.
#[cfg(test)]
fn test_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(d) = Device::new_cuda(0) {
            return d;
        }
    }
    #[cfg(feature = "metal")]
    {
        if let Ok(d) = Device::new_metal(0) {
            return d;
        }
    }
    Device::Cpu
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Tensor};

    use super::{
        concatenate_embedding_batches,
        filter_normalize_and_pad_compact,
        normalize_and_mask_padded,
        normalize_mask_and_truncate_right_padded,
    };

    #[test]
    fn fast_document_path_matches_compact_path_for_right_padded_masks() {
        let device = super::test_device();
        let embeddings = Tensor::from_vec(
            vec![
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, // doc 1
                9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, // doc 2
            ],
            (2, 4, 2),
            &device,
        )
        .unwrap();
        let attention_mask =
            Tensor::from_vec(vec![1u32, 1, 1, 1, 1, 1, 0, 0], (2, 4), &device)
                .unwrap();

        let compact = filter_normalize_and_pad_compact(
            &embeddings,
            &attention_mask,
            &device,
        )
        .unwrap();
        let fast =
            normalize_and_mask_padded(&embeddings, &attention_mask).unwrap();

        let compact = compact.to_vec3::<f32>().unwrap();
        let fast = fast.to_vec3::<f32>().unwrap();

        assert_eq!(compact.len(), fast.len());
        for (compact_doc, fast_doc) in compact.iter().zip(fast.iter()) {
            assert_eq!(compact_doc.len(), fast_doc.len());
            for (compact_row, fast_row) in
                compact_doc.iter().zip(fast_doc.iter())
            {
                assert_eq!(compact_row.len(), fast_row.len());
                for (compact_value, fast_value) in
                    compact_row.iter().zip(fast_row.iter())
                {
                    assert!((compact_value - fast_value).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn fast_query_path_matches_compact_path_for_right_padded_masks() {
        let device = super::test_device();
        let embeddings = Tensor::from_vec(
            vec![
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, // q1
                9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, // q2
            ],
            (2, 4, 2),
            &device,
        )
        .unwrap();
        let attention_mask =
            Tensor::from_vec(vec![1u32, 1, 1, 0, 1, 1, 0, 0], (2, 4), &device)
                .unwrap();

        let compact = filter_normalize_and_pad_compact(
            &embeddings,
            &attention_mask,
            &device,
        )
        .unwrap();
        let fast = normalize_mask_and_truncate_right_padded(
            &embeddings,
            &attention_mask,
            3,
        )
        .unwrap();

        assert_eq!(
            compact.to_vec3::<f32>().unwrap(),
            fast.to_vec3::<f32>().unwrap()
        );
    }

    #[test]
    fn fast_document_path_zeroes_masked_rows() {
        let device = super::test_device();
        let embeddings = Tensor::from_vec(
            vec![1.0f32, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0],
            (1, 4, 2),
            &device,
        )
        .unwrap();
        let attention_mask =
            Tensor::from_vec(vec![1u32, 1, 0, 0], (1, 4), &device).unwrap();

        let fast = normalize_and_mask_padded(&embeddings, &attention_mask)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();

        assert!((fast[0][0][0] - 1.0).abs() < 1e-6);
        assert!((fast[0][0][1] - 0.0).abs() < 1e-6);
        assert!((fast[0][1][0] - 0.0).abs() < 1e-6);
        assert!((fast[0][1][1] - 1.0).abs() < 1e-6);
        assert_eq!(fast[0][2], vec![0.0, 0.0]);
        assert_eq!(fast[0][3], vec![0.0, 0.0]);
    }

    #[test]
    fn concatenate_embedding_batches_pads_variable_sequence_lengths() {
        let device = super::test_device();
        let first = Tensor::zeros((64, 514, 128), DType::F32, &device).unwrap();
        let second =
            Tensor::zeros((64, 519, 128), DType::F32, &device).unwrap();

        assert!(Tensor::cat(&[&first, &second], 0).is_err());

        let combined =
            concatenate_embedding_batches(vec![first, second]).unwrap();
        assert_eq!(combined.dims3().unwrap(), (128, 519, 128));
    }
}

#[cfg(test)]
mod hegel_tests {
    //! Hegel property tests for `model.rs` internals.
    //!
    //! Covers two tiers that need `pub(crate)` access and therefore can't live
    //! in `tests/properties.rs`:
    //!
    //! - **C** — `compute_similarities` / `compute_raw_similarity`: MaxSim
    //!   differential against a hand-rolled reference, shape contract,
    //!   zero-doc-token monotonicity, and query-scaling linearity.
    //! - **E** — masking and concatenation helpers: the right-padded fast
    //!   path must match the compact path, `normalize_and_mask_padded` must
    //!   zero masked rows and bound unmasked rows, and
    //!   `concatenate_embedding_batches` must preserve the batch/dim invariants
    //!   while zero-padding short batches up to the longest token length.
    use candle_core::{Device, Tensor};
    use candle_nn::{Linear, Module};
    use hegel::{TestCase, generators as gs};

    use super::{
        DenseLayer,
        compute_raw_similarity,
        compute_similarities,
        concatenate_embedding_batches,
        filter_normalize_and_pad_compact,
        normalize_and_mask_padded,
        normalize_mask_and_truncate_right_padded,
        test_device,
    };

    // -----------------------------------------------------------------------
    // Shared generators
    // -----------------------------------------------------------------------

    /// Draws an `(b, s, d)` embedding tensor plus an `(b, s)` attention mask.
    /// The mask is arbitrary 0/1 — used for properties that don't require
    /// right-padding (E1, E2).
    #[hegel::composite]
    fn embeddings_with_free_mask(
        tc: &TestCase,
        dev: Device,
    ) -> (Tensor, Tensor) {
        let b: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let s: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        let d: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let emb_data: Vec<f32> = tc.draw(
            gs::vecs(
                gs::floats::<f32>()
                    .min_value(-5.0)
                    .max_value(5.0)
                    .allow_nan(false)
                    .allow_infinity(false),
            )
            .min_size(b * s * d)
            .max_size(b * s * d),
        );
        let mask_data: Vec<u32> = tc.draw(
            gs::vecs(gs::integers::<u32>().min_value(0).max_value(1))
                .min_size(b * s)
                .max_size(b * s),
        );
        let embeddings = Tensor::from_vec(emb_data, (b, s, d), &dev).unwrap();
        let mask = Tensor::from_vec(mask_data, (b, s), &dev).unwrap();
        (embeddings, mask)
    }

    /// Draws an `(b, s, d)` embedding tensor plus a right-padded attention
    /// mask (each row is a prefix of 1s then 0s). Returns `(emb, mask,
    /// max_valid_len)`. This is exactly the precondition under which the
    /// fast and compact paths must agree (E3, E4).
    #[hegel::composite]
    fn embeddings_with_right_padded_mask(
        tc: &TestCase,
        dev: Device,
    ) -> (Tensor, Tensor, usize) {
        let b: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let s: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        let d: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let emb_data: Vec<f32> = tc.draw(
            gs::vecs(
                gs::floats::<f32>()
                    .min_value(-5.0)
                    .max_value(5.0)
                    .allow_nan(false)
                    .allow_infinity(false),
            )
            .min_size(b * s * d)
            .max_size(b * s * d),
        );
        let mut mask_flat = Vec::<u32>::with_capacity(b * s);
        let mut max_valid = 0usize;
        for _ in 0..b {
            let valid: usize =
                tc.draw(gs::integers::<usize>().min_value(0).max_value(s));
            max_valid = max_valid.max(valid);
            for j in 0..s {
                mask_flat.push(u32::from(j < valid));
            }
        }
        let embeddings = Tensor::from_vec(emb_data, (b, s, d), &dev).unwrap();
        let mask = Tensor::from_vec(mask_flat, (b, s), &dev).unwrap();
        (embeddings, mask, max_valid)
    }

    /// Draws a non-empty `Vec<Tensor>` with matching `(batch, dim)` and
    /// varying per-batch sequence length. Used to exercise
    /// `concatenate_embedding_batches`.
    #[hegel::composite]
    fn embedding_batch_list(tc: &TestCase, dev: Device) -> Vec<Tensor> {
        let n_batches: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
        let batch: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
        let finite = || {
            gs::floats::<f32>()
                .min_value(-3.0)
                .max_value(3.0)
                .allow_nan(false)
                .allow_infinity(false)
        };
        let mut out = Vec::with_capacity(n_batches);
        for _ in 0..n_batches {
            let tokens: usize =
                tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
            let data: Vec<f32> = tc.draw(
                gs::vecs(finite())
                    .min_size(batch * tokens * dim)
                    .max_size(batch * tokens * dim),
            );
            out.push(
                Tensor::from_vec(data, (batch, tokens, dim), &dev).unwrap(),
            );
        }
        out
    }

    /// Draws query and document embeddings that share the last dim but can
    /// differ in batch size and token count. Used for every C-tier property.
    #[hegel::composite]
    fn query_doc_pair(tc: &TestCase, dev: Device) -> (Tensor, Tensor) {
        let dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let q_batch: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let q_tokens: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let d_batch: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let d_tokens: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let finite = || {
            gs::floats::<f32>()
                .min_value(-1.0)
                .max_value(1.0)
                .allow_nan(false)
                .allow_infinity(false)
        };
        let q_data: Vec<f32> = tc.draw(
            gs::vecs(finite())
                .min_size(q_batch * q_tokens * dim)
                .max_size(q_batch * q_tokens * dim),
        );
        let d_data: Vec<f32> = tc.draw(
            gs::vecs(finite())
                .min_size(d_batch * d_tokens * dim)
                .max_size(d_batch * d_tokens * dim),
        );
        let q =
            Tensor::from_vec(q_data, (q_batch, q_tokens, dim), &dev).unwrap();
        let d =
            Tensor::from_vec(d_data, (d_batch, d_tokens, dim), &dev).unwrap();
        (q, d)
    }

    // -----------------------------------------------------------------------
    // E — masking / concat helpers
    // -----------------------------------------------------------------------

    /// E1: `normalize_and_mask_padded` zeros every row whose mask is 0.
    /// E2: rows whose mask is 1 have squared L2 norm ≤ 1 + ε.
    /// These are one property in two assertions because the generator is
    /// shared.
    #[hegel::test(test_cases = 200)]
    fn normalize_and_mask_padded_respects_mask(tc: TestCase) {
        let dev = test_device();
        let (emb, mask) = tc.draw(embeddings_with_free_mask(dev));
        let out = normalize_and_mask_padded(&emb, &mask).unwrap();
        assert_eq!(out.dims(), emb.dims(), "shape must be preserved");

        let out_v: Vec<Vec<Vec<f32>>> = out.to_vec3::<f32>().unwrap();
        let mask_v: Vec<Vec<u32>> = mask.to_vec2::<u32>().unwrap();
        for (b_idx, row_block) in out_v.iter().enumerate() {
            for (s_idx, row) in row_block.iter().enumerate() {
                let bit = mask_v[b_idx][s_idx];
                if bit == 0 {
                    for v in row {
                        assert_eq!(
                            *v, 0.0,
                            "masked row at ({b_idx},{s_idx}) not zeroed",
                        );
                    }
                } else {
                    let n2: f32 = row.iter().map(|v| v * v).sum();
                    assert!(
                        n2 <= 1.0 + 1e-4,
                        "unmasked row at ({b_idx},{s_idx}) has n²={n2}",
                    );
                }
            }
        }
    }

    /// E3: `normalize_mask_and_truncate_right_padded` output shape is
    /// `(batch, max(max_len, 1), dim)`.
    #[hegel::test(test_cases = 200)]
    fn truncate_right_padded_has_expected_shape(tc: TestCase) {
        let dev = test_device();
        let (emb, mask, max_valid) =
            tc.draw(embeddings_with_right_padded_mask(dev));
        let (b, _, d) = emb.dims3().unwrap();
        let out =
            normalize_mask_and_truncate_right_padded(&emb, &mask, max_valid)
                .unwrap();
        assert_eq!(out.dim(0).unwrap(), b);
        assert_eq!(out.dim(1).unwrap(), max_valid.max(1));
        assert_eq!(out.dim(2).unwrap(), d);
    }

    /// E4: under the right-padded-mask precondition the fast path and the
    /// compact path produce the same tensor. This is the single highest-value
    /// property in the suite — a bug that diverges the two would silently
    /// corrupt document embeddings.
    #[hegel::test(test_cases = 200)]
    fn truncate_right_padded_matches_compact(tc: TestCase) {
        let dev = test_device();
        let (emb, mask, max_valid) =
            tc.draw(embeddings_with_right_padded_mask(dev.clone()));
        let fast =
            normalize_mask_and_truncate_right_padded(&emb, &mask, max_valid)
                .unwrap();
        let compact =
            filter_normalize_and_pad_compact(&emb, &mask, &dev).unwrap();

        // When every row in a given batch is masked out, the compact path
        // emits one zero row while the fast path emits `max(max_valid, 1)`
        // zero rows. Both are legitimate zero-padding layouts; only compare
        // the rows that the compact path actually produced.
        let (fast_b, fast_s, fast_d) = fast.dims3().unwrap();
        let (comp_b, comp_s, comp_d) = compact.dims3().unwrap();
        assert_eq!(fast_b, comp_b);
        assert_eq!(fast_d, comp_d);
        let common = fast_s.min(comp_s);
        let fast_cmp = fast.narrow(1, 0, common).unwrap();
        let comp_cmp = compact.narrow(1, 0, common).unwrap();

        let fv: Vec<Vec<Vec<f32>>> = fast_cmp.to_vec3::<f32>().unwrap();
        let cv: Vec<Vec<Vec<f32>>> = comp_cmp.to_vec3::<f32>().unwrap();
        for (fb, cb) in fv.iter().zip(cv.iter()) {
            for (fr, cr) in fb.iter().zip(cb.iter()) {
                for (fv, cv) in fr.iter().zip(cr.iter()) {
                    assert!(
                        (fv - cv).abs() < 1e-5,
                        "fast vs compact divergence: {fv} vs {cv}",
                    );
                }
            }
        }
    }

    /// E5: `concatenate_embedding_batches` is identity on a single-element
    /// input — the fast-path clone returns the tensor unchanged.
    #[hegel::test(test_cases = 100)]
    fn concatenate_single_is_identity(tc: TestCase) {
        let dev = test_device();
        let list = tc.draw(embedding_batch_list(dev));
        let only = list.into_iter().next().unwrap();
        let clone = only.to_vec3::<f32>().unwrap();
        let out = concatenate_embedding_batches(vec![only.clone()]).unwrap();
        let out_v: Vec<Vec<Vec<f32>>> = out.to_vec3::<f32>().unwrap();
        assert_eq!(clone, out_v);
    }

    /// E6: concatenation preserves `dim`, sums `batch` across inputs, and
    /// takes the max `tokens` across inputs. E7: every row beyond a batch's
    /// original token count is zero.
    #[hegel::test(test_cases = 150)]
    fn concatenate_shape_and_zero_padding(tc: TestCase) {
        let dev = test_device();
        let list = tc.draw(embedding_batch_list(dev));
        let expected_batch: usize =
            list.iter().map(|t| t.dim(0).unwrap()).sum();
        let expected_tokens: usize =
            list.iter().map(|t| t.dim(1).unwrap()).max().unwrap();
        let expected_dim = list[0].dim(2).unwrap();

        let originals: Vec<Vec<Vec<Vec<f32>>>> =
            list.iter().map(|t| t.to_vec3::<f32>().unwrap()).collect();

        let out = concatenate_embedding_batches(list).unwrap();
        assert_eq!(out.dim(0).unwrap(), expected_batch);
        assert_eq!(out.dim(1).unwrap(), expected_tokens);
        assert_eq!(out.dim(2).unwrap(), expected_dim);

        let out_v: Vec<Vec<Vec<f32>>> = out.to_vec3::<f32>().unwrap();
        let mut row = 0usize;
        for orig_batch in originals {
            let tokens_here = orig_batch[0].len();
            for orig_row in orig_batch {
                let out_row = &out_v[row];
                // Unpadded region must match the input verbatim.
                for (t, ot) in orig_row.iter().enumerate() {
                    assert_eq!(&out_row[t], ot);
                }
                // Padded region beyond the batch's own tokens is zero.
                for (t, pad_row) in out_row.iter().enumerate().skip(tokens_here)
                {
                    for v in pad_row {
                        assert_eq!(
                            *v, 0.0,
                            "pad region at (row={row}, t={t}) not zero",
                        );
                    }
                }
                row += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // C — similarity / raw_similarity
    // -----------------------------------------------------------------------

    fn naive_raw_similarity(q: &Tensor, d: &Tensor) -> Vec<Vec<Vec<Vec<f32>>>> {
        let qv: Vec<Vec<Vec<f32>>> = q.to_vec3::<f32>().unwrap();
        let dv: Vec<Vec<Vec<f32>>> = d.to_vec3::<f32>().unwrap();
        qv.iter()
            .map(|query| {
                dv.iter()
                    .map(|doc| {
                        query
                            .iter()
                            .map(|qt| {
                                doc.iter()
                                    .map(|dt| {
                                        qt.iter()
                                            .zip(dt.iter())
                                            .map(|(a, b)| a * b)
                                            .sum::<f32>()
                                    })
                                    .collect::<Vec<f32>>()
                            })
                            .collect::<Vec<Vec<f32>>>()
                    })
                    .collect::<Vec<Vec<Vec<f32>>>>()
            })
            .collect()
    }

    fn naive_max_sim(q: &Tensor, d: &Tensor) -> Vec<Vec<f32>> {
        naive_raw_similarity(q, d)
            .iter()
            .map(|query| {
                query
                    .iter()
                    .map(|doc| {
                        doc.iter()
                            .map(|per_qtok| {
                                per_qtok
                                    .iter()
                                    .copied()
                                    .fold(f32::NEG_INFINITY, f32::max)
                            })
                            .sum::<f32>()
                    })
                    .collect::<Vec<f32>>()
            })
            .collect()
    }

    fn approx_eq_matrix(a: &[Vec<f32>], b: &[Vec<f32>], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (ra, rb) in a.iter().zip(b.iter()) {
            assert_eq!(ra.len(), rb.len());
            for (x, y) in ra.iter().zip(rb.iter()) {
                assert!(
                    (x - y).abs() < tol,
                    "matrix drift: {x} vs {y} (tol={tol})",
                );
            }
        }
    }

    /// C1: `compute_similarities` agrees with a hand-rolled MaxSim reference.
    #[hegel::test(test_cases = 200)]
    fn similarity_matches_naive_maxsim(tc: TestCase) {
        let dev = test_device();
        let (q, d) = tc.draw(query_doc_pair(dev));
        let got = compute_similarities(&q, &d).unwrap();
        let want = naive_max_sim(&q, &d);
        approx_eq_matrix(&got.data, &want, 1e-4);
    }

    /// C2: `compute_raw_similarity` equals the pointwise `Q · Dᵀ` reference.
    /// Candle only exposes `to_vec0`…`to_vec3`, so we reshape the 4-D output
    /// `(nq, nd, qt, dt)` down to 3-D `(nq*nd, qt, dt)` and walk the flat
    /// reference in the same order.
    #[hegel::test(test_cases = 150)]
    fn raw_similarity_matches_naive(tc: TestCase) {
        let dev = test_device();
        let (q, d) = tc.draw(query_doc_pair(dev));
        let raw = compute_raw_similarity(&q, &d).unwrap();
        let (nq, nd, qt, dt) = raw.dims4().unwrap();
        let flat = raw.reshape((nq * nd, qt, dt)).unwrap();
        let got: Vec<Vec<Vec<f32>>> = flat.to_vec3::<f32>().unwrap();
        let want = naive_raw_similarity(&q, &d);

        let mut idx = 0usize;
        for query_block in &want {
            for doc_block in query_block {
                let got_slab = &got[idx];
                idx += 1;
                assert_eq!(got_slab.len(), doc_block.len());
                for (g_row, w_row) in got_slab.iter().zip(doc_block.iter()) {
                    assert_eq!(g_row.len(), w_row.len());
                    for (x, y) in g_row.iter().zip(w_row.iter()) {
                        assert!(
                            (x - y).abs() < 1e-4,
                            "raw sim drift: {x} vs {y}",
                        );
                    }
                }
            }
        }
        assert_eq!(idx, nq * nd);
    }

    /// C3: output shape is `(n_queries, n_documents)` — the plumbing must not
    /// drop or duplicate rows.
    #[hegel::test(test_cases = 100)]
    fn similarity_shape_contract(tc: TestCase) {
        let dev = test_device();
        let (q, d) = tc.draw(query_doc_pair(dev));
        let nq = q.dim(0).unwrap();
        let nd = d.dim(0).unwrap();
        let out = compute_similarities(&q, &d).unwrap();
        assert_eq!(out.data.len(), nq);
        for row in &out.data {
            assert_eq!(row.len(), nd);
        }
    }

    /// C4: appending a zero-valued token row to every document cannot reduce
    /// the similarity — `max_k` now includes `0.0` as an option, so the per-
    /// query-token max is non-decreasing and the sum follows.
    #[hegel::test(test_cases = 150)]
    fn zero_doc_token_is_non_decreasing(tc: TestCase) {
        let dev = test_device();
        let (q, d) = tc.draw(query_doc_pair(dev.clone()));
        let (db, dt, dd) = d.dims3().unwrap();
        let zeros = Tensor::zeros((db, 1, dd), d.dtype(), &dev).unwrap();
        let d_padded = Tensor::cat(&[&d, &zeros], 1).unwrap();
        assert_eq!(d_padded.dim(1).unwrap(), dt + 1);

        let before = compute_similarities(&q, &d).unwrap();
        let after = compute_similarities(&q, &d_padded).unwrap();
        for (rb, ra) in before.data.iter().zip(after.data.iter()) {
            for (vb, va) in rb.iter().zip(ra.iter()) {
                assert!(
                    *va + 1e-4 >= *vb,
                    "zero-doc-token decreased similarity: {vb} → {va}",
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Tier F — Dense projection chain
    //
    // The PyLate Dense module pipeline is the slice of the loader most
    // exposed to silent dimension drift: the model card promises a final
    // `out_features`, but the real number is whatever the *last* loaded
    // Dense layer emits. These properties pin the chain semantics with
    // differential checks against linear-algebra equivalents (so the
    // reference doesn't share the SUT's iteration logic):
    //
    // - **F1** — no-residual layer collapses to a plain `Linear`.
    // - **F2** — residual sum is equivalent to a single `Linear` whose
    //   weight is `linear + residual`.
    // - **F3** — a two-layer chain composes like `Linear(W2 @ W1)`.
    // - **F4** — chain output dim equals the last layer's `out_features`,
    //   regardless of intermediate widths.
    // -----------------------------------------------------------------------

    /// Generator: an `(out, in)` weight matrix in a numerically friendly
    /// range so f32 matmul drift stays below the assert tolerance.
    #[hegel::composite]
    fn weight_matrix(
        tc: &TestCase,
        out_features: usize,
        in_features: usize,
        dev: Device,
    ) -> Tensor {
        let n = out_features * in_features;
        let data: Vec<f32> = tc.draw(
            gs::vecs(
                gs::floats::<f32>()
                    .min_value(-1.0)
                    .max_value(1.0)
                    .allow_nan(false)
                    .allow_infinity(false),
            )
            .min_size(n)
            .max_size(n),
        );
        Tensor::from_vec(data, (out_features, in_features), &dev).unwrap()
    }

    /// Generator: an `(batch, tokens, dim)` activation tensor, also bounded.
    #[hegel::composite]
    fn activations(
        tc: &TestCase,
        batch: usize,
        tokens: usize,
        dim: usize,
        dev: Device,
    ) -> Tensor {
        let n = batch * tokens * dim;
        let data: Vec<f32> = tc.draw(
            gs::vecs(
                gs::floats::<f32>()
                    .min_value(-1.0)
                    .max_value(1.0)
                    .allow_nan(false)
                    .allow_infinity(false),
            )
            .min_size(n)
            .max_size(n),
        );
        Tensor::from_vec(data, (batch, tokens, dim), &dev).unwrap()
    }

    /// Element-wise max-abs distance between two tensors as a scalar `f32`.
    /// Crashes on shape mismatch — that's the property we want to fail loudly.
    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        let diff = (a - b).unwrap().abs().unwrap();
        let flat: Vec<f32> = diff.flatten_all().unwrap().to_vec1().unwrap();
        flat.into_iter().fold(0.0f32, f32::max)
    }

    /// F1: a residual-less Dense layer must produce exactly what
    /// `candle_nn::Linear::new(weight, None)` produces — the residual
    /// branch is the only behaviour change relative to a plain linear.
    #[hegel::test(test_cases = 100)]
    fn dense_layer_without_residual_matches_plain_linear(tc: TestCase) {
        let dev = test_device();
        let in_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        let out_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        let batch: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let tokens: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(4));

        let w = tc.draw(weight_matrix(out_dim, in_dim, dev.clone()));
        let x = tc.draw(activations(batch, tokens, in_dim, dev));

        let layer = DenseLayer {
            linear: Linear::new(w.clone(), None),
            residual: None,
        };
        let plain = Linear::new(w, None);

        let got = layer.forward(&x).unwrap();
        let want = plain.forward(&x).unwrap();
        assert_eq!(got.dims(), want.dims());
        assert!(
            max_abs_diff(&got, &want) < 1e-5,
            "no-residual DenseLayer diverged from plain Linear",
        );
    }

    /// F2: with residual, `DenseLayer { linear: W1, residual: W2 }` must
    /// equal `Linear(W1 + W2)` because both branches are bias-free linear
    /// maps over the same input — addition distributes over matmul.
    #[hegel::test(test_cases = 200)]
    fn dense_layer_with_residual_matches_summed_weights(tc: TestCase) {
        let dev = test_device();
        let in_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        let out_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        let batch: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let tokens: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(4));

        let w_linear = tc.draw(weight_matrix(out_dim, in_dim, dev.clone()));
        let w_residual = tc.draw(weight_matrix(out_dim, in_dim, dev.clone()));
        let x = tc.draw(activations(batch, tokens, in_dim, dev));

        let layer = DenseLayer {
            linear: Linear::new(w_linear.clone(), None),
            residual: Some(Linear::new(w_residual.clone(), None)),
        };
        let summed = Linear::new((&w_linear + &w_residual).unwrap(), None);

        let got = layer.forward(&x).unwrap();
        let want = summed.forward(&x).unwrap();
        assert_eq!(got.dims(), want.dims());
        assert!(
            max_abs_diff(&got, &want) < 1e-4,
            "residual DenseLayer diverged from Linear(linear + residual)",
        );
    }

    /// F3: a two-layer no-residual chain must be equivalent to a single
    /// `Linear` whose weight is the product of the layer weights, because
    /// matmul is associative: `(x @ W1.T) @ W2.T = x @ (W2 @ W1).T`. This
    /// catches any reversed-iteration bug in `ColBERT::project`.
    #[hegel::test(test_cases = 200)]
    fn two_layer_chain_equivalent_to_composed_weights(tc: TestCase) {
        let dev = test_device();
        let in_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let mid_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let out_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let batch: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let tokens: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(4));

        let w1 = tc.draw(weight_matrix(mid_dim, in_dim, dev.clone()));
        let w2 = tc.draw(weight_matrix(out_dim, mid_dim, dev.clone()));
        let x = tc.draw(activations(batch, tokens, in_dim, dev));

        let layers = [
            DenseLayer {
                linear: Linear::new(w1.clone(), None),
                residual: None,
            },
            DenseLayer {
                linear: Linear::new(w2.clone(), None),
                residual: None,
            },
        ];

        // SUT mirrors `ColBERT::project`'s left-to-right fold without
        // depending on the ColBERT struct (which would require loading a
        // full transformer just to test its projection chain).
        let mut iter = layers.iter();
        let first = iter.next().unwrap();
        let mut chain_out = first.forward(&x).unwrap();
        for layer in iter {
            chain_out = layer.forward(&chain_out).unwrap();
        }

        // Reference: composed-weight `Linear` (out_dim x in_dim).
        let composed_weight = w2.matmul(&w1).unwrap();
        let composed = Linear::new(composed_weight, None);
        let reference = composed.forward(&x).unwrap();

        assert_eq!(chain_out.dims(), reference.dims());
        assert!(
            max_abs_diff(&chain_out, &reference) < 1e-3,
            "two-layer chain diverged from composed-weight Linear",
        );
    }

    /// F4: the chain's output dim is whatever the last layer's `linear`
    /// emits, regardless of intermediate widths or whether intermediate
    /// layers carry a residual branch. This is the property the LateOn
    /// fix turns on: 768 → 1536 → 768 → 128 must end at 128, not 1536.
    #[hegel::test(test_cases = 100)]
    fn chain_output_dim_matches_last_layer_out_features(tc: TestCase) {
        let dev = test_device();
        let in_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let mid_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let final_dim: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
        let batch: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let tokens: usize =
            tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
        let mid_has_residual: bool = tc.draw(gs::booleans());

        let w1 = tc.draw(weight_matrix(mid_dim, in_dim, dev.clone()));
        let w1_res = mid_has_residual
            .then(|| tc.draw(weight_matrix(mid_dim, in_dim, dev.clone())));
        let w2 = tc.draw(weight_matrix(final_dim, mid_dim, dev.clone()));
        let x = tc.draw(activations(batch, tokens, in_dim, dev));

        let layers = [
            DenseLayer {
                linear: Linear::new(w1, None),
                residual: w1_res.map(|w| Linear::new(w, None)),
            },
            DenseLayer {
                linear: Linear::new(w2, None),
                residual: None,
            },
        ];

        let mut iter = layers.iter();
        let first = iter.next().unwrap();
        let mut out = first.forward(&x).unwrap();
        for layer in iter {
            out = layer.forward(&out).unwrap();
        }
        assert_eq!(out.dims(), &[batch, tokens, final_dim]);
    }

    /// C5: scaling queries uniformly by `k > 0` scales the similarity matrix
    /// by `k`. MaxSim is `Σ_t max_k dot(k·Q[i,t], D[j,k]) = k · Σ_t max_k
    /// dot(Q[i,t], D[j,k])` because `k > 0` preserves the argmax of each
    /// per-q-token inner dot-product row.
    #[hegel::test(test_cases = 150)]
    fn similarity_linear_in_positive_query_scale(tc: TestCase) {
        let dev = test_device();
        let (q, d) = tc.draw(query_doc_pair(dev));
        let k: f32 = tc.draw(
            gs::floats::<f32>()
                .min_value(0.25)
                .max_value(4.0)
                .allow_nan(false)
                .allow_infinity(false),
        );
        let q_scaled = q.affine(f64::from(k), 0.0).unwrap();

        let base = compute_similarities(&q, &d).unwrap();
        let scaled = compute_similarities(&q_scaled, &d).unwrap();
        for (rb, rs) in base.data.iter().zip(scaled.data.iter()) {
            for (vb, vs) in rb.iter().zip(rs.iter()) {
                assert!(
                    (*vs - vb * k).abs() < 1e-3,
                    "scale-linearity drift: k·{vb}={} vs {vs} (k={k})",
                    vb * k,
                );
            }
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod parallel_batch_tests {
    use std::sync::atomic::Ordering;

    use super::*;

    fn read_bits(tensor: &Tensor) -> candle_core::Result<Vec<u32>> {
        Ok(tensor
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn count_batches(
        lengths: &[u32],
        batch_size: usize,
        document_length: usize,
    ) -> usize {
        let mut lengths = lengths.to_vec();
        lengths.sort_unstable_by_key(|&length| Reverse(length));
        let mut start = 0;
        let mut batches = 0;
        while start < lengths.len() {
            start += (batch_size * document_length
                / lengths[start].max(1) as usize)
                .max(1);
            batches += 1;
        }
        batches
    }

    fn build_documents(
        count: usize,
        has_mixed_lengths: bool,
        is_alternate: bool,
    ) -> Vec<String> {
        (0..count)
            .map(|index| {
                let words = if has_mixed_lengths {
                    1 + (index * 37) % 440
                } else {
                    400
                };
                let word = if is_alternate { "vector " } else { "document " };
                format!("Document {index}: {}", word.repeat(words))
            })
            .collect()
    }

    #[test]
    #[ignore = "requires CUDA and cached GTE-ModernColBERT-v1; run alone"]
    fn parallel_batches_preserve_embeddings_lengths_and_order()
    -> anyhow::Result<()> {
        let device = Device::new_cuda(0)?;
        for batch_size in [16, 64] {
            let mut serial: ColBERT =
                ColBERT::from("lightonai/GTE-ModernColBERT-v1")
                    .with_device(device.clone())
                    .with_batch_size(batch_size)
                    .try_into()?;
            let mut parallel: ColBERT =
                ColBERT::from("lightonai/GTE-ModernColBERT-v1")
                    .with_device(device.clone())
                    .with_batch_size(batch_size)
                    .with_parallel_cuda_batches(true)
                    .try_into()?;
            assert!(serial.batch_worker.is_none());
            assert_eq!(parallel.dtype, DType::BF16);
            let worker =
                parallel.batch_worker.as_ref().expect("CUDA BF16 worker");
            assert!(!parallel.device.same_device(&worker.model.device));
            let primary_stream =
                parallel.device.as_cuda_device()?.cuda_stream();
            let worker_stream =
                worker.model.device.as_cuda_device()?.cuda_stream();
            assert_ne!(primary_stream.cu_stream(), worker_stream.cu_stream());
            assert!(primary_stream.cu_stream() as usize > 2);
            assert!(worker_stream.cu_stream() as usize > 2);
            assert_eq!(worker.pool.current_num_threads(), 2);
            assert!(worker.model.batch_worker.is_none());
            assert!(serial.encode_documents_with_lengths(&[]).is_err());
            assert!(parallel.encode_documents_with_lengths(&[]).is_err());

            // Changed content and shape revisits exercise both models' caches.
            for is_alternate in [false, true, false] {
                for (count, has_mixed_lengths, expected_batches) in [
                    (1, false, Some(1)),
                    (batch_size * 2 + 1, false, Some(3)),
                    (batch_size * 2, false, Some(2)),
                    (batch_size * 4 + 7, true, None),
                ] {
                    let documents =
                        build_documents(count, has_mixed_lengths, is_alternate);
                    let before = parallel
                        .batch_worker
                        .as_ref()
                        .unwrap()
                        .batches_encoded
                        .load(Ordering::Relaxed);
                    let (expected, expected_lengths) =
                        serial.encode_documents_with_lengths(&documents)?;
                    let (actual, actual_lengths) =
                        parallel.encode_documents_with_lengths(&documents)?;
                    let batches = count_batches(
                        &expected_lengths,
                        batch_size,
                        serial.document_length,
                    );
                    if let Some(expected_batches) = expected_batches {
                        assert_eq!(batches, expected_batches);
                    } else {
                        assert!(batches >= 2);
                        assert!(
                            expected_lengths
                                .windows(2)
                                .any(|pair| pair[0] != pair[1])
                        );
                    }
                    assert_eq!(
                        parallel
                            .batch_worker
                            .as_ref()
                            .unwrap()
                            .batches_encoded
                            .load(Ordering::Relaxed)
                            - before,
                        batches / 2
                    );
                    assert!(actual.device().same_device(&parallel.device));
                    assert_eq!(actual_lengths, expected_lengths);
                    assert_eq!(actual.dims(), expected.dims());
                    assert_eq!(
                        read_bits(&actual)?,
                        read_bits(&expected)?,
                        "batch_size={batch_size}, documents={count}, mixed={has_mixed_lengths}, alternate={is_alternate}"
                    );
                    println!(
                        "batch_size={batch_size} documents={count} batches={batches} mixed={has_mixed_lengths} alternate={is_alternate} embedding_bit_differences=0 lengths_match=true"
                    );
                }
            }
            let queries = vec!["find a document".to_string(); batch_size + 1];
            let before = parallel
                .batch_worker
                .as_ref()
                .unwrap()
                .batches_encoded
                .load(Ordering::Relaxed);
            let expected = serial.encode(&queries, true)?;
            let actual = parallel.encode(&queries, true)?;
            assert_eq!(actual.dims(), expected.dims());
            assert_eq!(read_bits(&actual)?, read_bits(&expected)?);
            assert_eq!(
                parallel
                    .batch_worker
                    .as_ref()
                    .unwrap()
                    .batches_encoded
                    .load(Ordering::Relaxed),
                before
            );
            println!(
                "batch_size={batch_size} query_bit_differences=0 worker_batches=0"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and cached GTE-ModernColBERT-v1; run alone"]
    fn parallel_batches_keep_f32_on_the_original_device() -> anyhow::Result<()>
    {
        let device = Device::new_cuda(0)?;
        let model: ColBERT = ColBERT::from("lightonai/GTE-ModernColBERT-v1")
            .with_device(device.clone())
            .with_dtype(DType::F32)
            .with_parallel_cuda_batches(true)
            .try_into()?;
        assert!(model.batch_worker.is_none());
        assert!(model.device.same_device(&device));
        assert_eq!(model.dtype, DType::F32);
        Ok(())
    }
}
