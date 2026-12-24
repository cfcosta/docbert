use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use candle_core::{D, DType, Device, IndexOp, Result, Tensor};
use candle_nn::{
    Embedding,
    Linear,
    Module,
    VarBuilder,
    embedding,
    linear,
    linear_no_bias,
    ops::{softmax, softmax_last_dim},
};
use serde::Deserialize;

use crate::encoder_norm::EncoderNorm;

// This module has been adapted from the `candle` library in order to properly fit the PyLate format.

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f64,
    pub pad_token_id: u32,
    pub global_attn_every_n_layers: usize,
    pub global_rope_theta: f64,
    pub local_attention: usize,
    pub local_rope_theta: f64,
    #[serde(default)]
    #[serde(flatten)]
    pub classifier_config: Option<ClassifierConfig>,
}

impl Config {
    /// Read the pretrained encoder options that determine the arithmetic.
    /// The low-level Config describes the supported bias-free GeGLU variant.
    pub fn from_checkpoint(mut json: serde_json::Value) -> Result<Self> {
        for key in ["attention_bias", "mlp_bias", "norm_bias"] {
            if json.get(key).is_some_and(|v| v != false) {
                candle_core::bail!(
                    "unsupported ModernBERT option {key}={}",
                    json[key]
                )
            }
        }
        if let Some(scaling) = json.get("rope_scaling").filter(|v| !v.is_null())
        {
            let kind = scaling.get("rope_type").or_else(|| scaling.get("type"));
            if kind.and_then(|v| v.as_str()) != Some("default") {
                candle_core::bail!(
                    "unsupported ModernBERT rope_scaling={scaling}"
                )
            }
        }
        if json.get("hidden_activation").is_some_and(|v| v != "gelu") {
            candle_core::bail!(
                "expected ModernBERT gelu, got {}",
                json["hidden_activation"]
            )
        }
        // Transformers uses norm_eps. Older pylate-rs files only supplied
        // layer_norm_eps. Prefer the actual encoder setting when both exist.
        if let Some(eps) = json.get("norm_eps").cloned() {
            json["layer_norm_eps"] = eps;
        }
        serde_json::from_value(json).map_err(candle_core::Error::wrap)
    }

    fn validate(&self) -> Result<()> {
        if self.num_attention_heads == 0
            || self.hidden_size == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
            || !(self.hidden_size / self.num_attention_heads).is_multiple_of(2)
            || self.hidden_size.checked_mul(3).is_none()
            || self.intermediate_size == 0
            || self.intermediate_size.checked_mul(2).is_none()
            || self.global_attn_every_n_layers == 0
            || !(1..=i32::MAX as usize).contains(&self.max_position_embeddings)
        {
            candle_core::bail!(
                "invalid ModernBERT dimensions or attention schedule"
            )
        }
        if [
            self.layer_norm_eps,
            self.global_rope_theta,
            self.local_rope_theta,
        ]
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.)
        {
            candle_core::bail!(
                "invalid ModernBERT LayerNorm epsilon or rotary base"
            )
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq, Copy, Default)]
#[serde(rename_all = "lowercase")]
pub enum ClassifierPooling {
    #[default]
    CLS,
    MEAN,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ClassifierConfig {
    pub id2label: HashMap<String, String>,
    pub label2id: HashMap<String, String>,
    pub classifier_pooling: ClassifierPooling,
}

/// Single-slot last-used cache for per-batch GPU tensors.
///
/// The tensors cached during a forward pass (packed rope tables, packed
/// position ids, local attention masks) are reused heavily *within* one
/// pass — up to all 22 layers share the same key — but a long indexing
/// run sees a near-unique key per batch, so a grow-only map slowly
/// leaks VRAM (the reason `release_cached_device_memory` exists). One
/// slot keeps the intra-forward reuse and caps the footprint at a
/// single entry.
#[derive(Debug)]
struct LastUsedCache<K, V>(Mutex<Option<(K, V)>>);

impl<K, V: Clone> LastUsedCache<K, V> {
    fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// Returns the value cached under `key`, or builds, caches, and
    /// returns it, evicting whatever was cached before.
    fn get_or_try_insert<Q>(
        &self,
        key: &Q,
        build: impl FnOnce() -> Result<V>,
    ) -> Result<V>
    where
        K: std::borrow::Borrow<Q>,
        Q: PartialEq + ToOwned<Owned = K> + ?Sized,
    {
        let mut slot = self.0.lock().unwrap();
        if let Some((cached_key, value)) = slot.as_ref() {
            if cached_key.borrow() == key {
                return Ok(value.clone());
            }
        }
        let value = build()?;
        *slot = Some((key.to_owned(), value.clone()));
        Ok(value)
    }
}

/// Cache of the last-used packed cos/sin tables keyed by the list of
/// valid sequence lengths.
#[cfg(feature = "cuda")]
type PackedCosSinCache = Arc<LastUsedCache<Vec<usize>, (Tensor, Tensor)>>;

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
    #[cfg(feature = "cuda")]
    packed_cos_sin: PackedCosSinCache,
}

impl RotaryEmbedding {
    fn new(
        dtype: DType,
        config: &Config,
        rope_theta: f64,
        dev: &Device,
    ) -> Result<Self> {
        let dim = config.hidden_size / config.num_attention_heads;
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let max_seq_len = config.max_position_embeddings;
        // Angles are always computed in F32: a half-precision position
        // index quantizes badly (position 300 in BF16 has a ULP of 2),
        // while the resulting sin/cos values live in [-1, 1] and cast to
        // the trunk dtype without meaningful loss.
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?.to_dtype(dtype)?,
            cos: freqs.cos()?.to_dtype(dtype)?,
            #[cfg(feature = "cuda")]
            packed_cos_sin: Arc::new(LastUsedCache::new()),
        })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let q_embed = candle_nn::rotary_emb::rope(
            &q.contiguous()?,
            &self.cos,
            &self.sin,
        )?;
        let k_embed = candle_nn::rotary_emb::rope(
            &k.contiguous()?,
            &self.cos,
            &self.sin,
        )?;
        Ok((q_embed, k_embed))
    }

    #[cfg(feature = "cuda")]
    fn apply_rotary_emb_thd(
        &self,
        q: &Tensor,
        k: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        crate::rope_cuda::apply_rotary_pair(q, k, &self.cos, &self.sin)
    }

    /// Applies RoPE to `(1, total_tokens, heads, head_dim)` packed Q/K.
    ///
    /// `rope_thd` applies cos/sin row `i` to token row `i`, so the
    /// fused kernel works on a packed layout as long as the tables are
    /// gathered into the same packed order first — that gather is what
    /// `positions` encodes, and the gathered tables are cached because
    /// every layer of a forward pass shares them.
    #[cfg(feature = "cuda")]
    fn apply_rotary_emb_packed(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
        valid_lens: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (cos, sin) =
            self.packed_cos_sin.get_or_try_insert(valid_lens, || {
                let cos = self.cos.index_select(positions, 0)?;
                let sin = self.sin.index_select(positions, 0)?;
                Ok((cos, sin))
            })?;
        let (q, k) = crate::rope_cuda::apply_rotary_pair(q, k, &cos, &sin)?;
        Ok((q.squeeze(0)?, k.squeeze(0)?))
    }
}

fn scaled_masked_softmax(
    scores: &Tensor,
    mask: &Tensor,
    scale: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(result) = crate::softmax_cuda::try_softmax(scores, mask, scale)?
    {
        return Ok(result);
    }
    attention_softmax(&(scores * f64::from(scale))?.broadcast_add(mask)?)
}

fn attention_softmax(logits: &Tensor) -> Result<Tensor> {
    // Transformers computes the entire softmax in F32. Candle's half
    // kernels widen the sum but store rounded exponentials in the output.
    match logits.dtype() {
        DType::BF16 | DType::F16 => {
            softmax_last_dim(&logits.to_dtype(DType::F32)?)?
                .to_dtype(logits.dtype())
        }
        _ => softmax_last_dim(logits),
    }
}

#[derive(Clone)]
struct ModernBertAttention {
    qkv: Linear,
    proj: Linear,
    num_attention_heads: usize,
    attention_head_size: usize,
    rotary_emb: Arc<RotaryEmbedding>,
}

impl ModernBertAttention {
    fn load(
        vb: VarBuilder,
        config: &Config,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let num_attention_heads = config.num_attention_heads;
        let attention_head_size =
            config.hidden_size / config.num_attention_heads;

        let qkv = linear_no_bias(
            config.hidden_size,
            config.hidden_size * 3,
            vb.pp("Wqkv"),
        )?;
        let proj = linear_no_bias(
            config.hidden_size,
            config.hidden_size,
            vb.pp("Wo"),
        )?;

        Ok(Self {
            qkv,
            proj,
            num_attention_heads,
            attention_head_size,
            rotary_emb,
        })
    }

    // Keep the checkpoint intact. Folding this into Wqkv would round
    // the learned weights before the projection and rotary operations.
    fn score_scale(&self) -> f32 {
        (self.attention_head_size as f64).sqrt().recip() as f32
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: &Tensor,
    ) -> Result<Tensor> {
        let xs = hidden_states.clone();
        let (b, seq_len, d) = xs.dims3()?;
        let qkv = xs
            .apply(&self.qkv)?
            .reshape((
                b,
                seq_len,
                3,
                self.num_attention_heads,
                self.attention_head_size,
            ))?
            .permute((2, 0, 3, 1, 4))?;

        let q = qkv.get(0)?;
        let k = qkv.get(1)?;
        let v = qkv.get(2)?;

        let (q, k) = self.rotary_emb.apply_rotary_emb_qkv(&q, &k)?;

        let att = q.matmul(&k.transpose(D::Minus2, D::Minus1)?)?;

        let att =
            scaled_masked_softmax(&att, attention_mask, self.score_scale())?;

        let xs = att.matmul(&v)?;

        let xs = xs.transpose(1, 2)?.reshape((b, seq_len, d))?;
        let xs = xs.apply(&self.proj)?;
        let xs = xs.reshape((b, seq_len, d))?;

        Ok(xs)
    }

    // Reshape while the projection is contiguous. Narrowing first
    // would materialize three separate copies in Candle's reshape.
    // FlashAttention accepts a strided V with contiguous head channels.
    #[cfg(feature = "cuda")]
    fn split_qkv(
        &self,
        projection: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, t, _) = projection.dims3()?;
        let qkv = projection.reshape((
            b,
            t,
            3,
            self.num_attention_heads,
            self.attention_head_size,
        ))?;
        let part = |i| qkv.narrow(2, i, 1)?.squeeze(2);
        Ok((part(0)?, part(1)?, part(2)?))
    }

    #[cfg(feature = "cuda")]
    fn forward_unmasked(
        &self,
        hidden_states: &Tensor,
        local_window: Option<usize>,
    ) -> Result<Tensor> {
        let xs = hidden_states.clone();
        let (b, seq_len, d) = xs.dims3()?;
        let qkv = match crate::gemm_m48_cuda::try_gemm_m48_k768(&xs, &self.qkv)?
        {
            Some(qkv) => qkv,
            None => xs.apply(&self.qkv)?,
        };

        let (q, k, v) = self.split_qkv(&qkv)?;
        let (q, k) = self.rotary_emb.apply_rotary_emb_thd(&q, &k)?;
        let xs = match local_window {
            Some(window) => candle_flash_attn::flash_attn_windowed(
                &q,
                &k,
                &v,
                self.score_scale(),
                Some(window),
                Some(window),
            )?,
            None => candle_flash_attn::flash_attn(
                &q,
                &k,
                &v,
                self.score_scale(),
                false,
            )?,
        };

        let xs = xs.reshape((b, seq_len, d))?;
        let xs = xs.apply(&self.proj)?;
        let xs = xs.reshape((b, seq_len, d))?;

        Ok(xs)
    }

    /// Varlen flash attention on `(total_tokens, hidden)` packed input.
    ///
    /// Both global and local (sliding-window) layers run directly on
    /// the packed layout: rope goes through the gathered-table
    /// `rope_thd` fast path and the window, when present, is handled
    /// inside the flash kernel. Nothing is unpacked or repacked per
    /// layer.
    #[cfg(feature = "cuda")]
    fn forward_varlen_fully_packed(
        &self,
        packed_hidden_states: &Tensor,
        positions: &Tensor,
        valid_lens: &[usize],
        seqlens: &Tensor,
        max_seq_len: usize,
        local_window: Option<usize>,
    ) -> Result<Tensor> {
        let (total_tokens, d) = packed_hidden_states.dims2()?;
        let qkv = match crate::gemm_m48_cuda::try_gemm_m48_k768(
            packed_hidden_states,
            &self.qkv,
        )? {
            Some(qkv) => qkv,
            None => packed_hidden_states.apply(&self.qkv)?,
        };

        let (q, k, v) = self.split_qkv(&qkv.unsqueeze(0)?)?;
        let v = v.squeeze(0)?;
        let (q, k) = self
            .rotary_emb
            .apply_rotary_emb_packed(&q, &k, positions, valid_lens)?;
        let xs = match local_window {
            Some(window) => candle_flash_attn::flash_attn_varlen_windowed(
                &q,
                &k,
                &v,
                seqlens,
                seqlens,
                max_seq_len,
                max_seq_len,
                self.score_scale(),
                Some(window),
                Some(window),
            )?,
            None => candle_flash_attn::flash_attn_varlen(
                &q,
                &k,
                &v,
                seqlens,
                seqlens,
                max_seq_len,
                max_seq_len,
                self.score_scale(),
                false,
            )?,
        };

        let xs = xs.reshape((total_tokens, d))?;
        xs.apply(&self.proj)
    }

    /// Flash attention for fixed-length query batches: every padded
    /// row stays a query (ColBERT expansion rows' outputs feed
    /// MaxSim), but only each sequence's valid prefix serves as
    /// keys/values — mirroring the eager path's additive mask, which
    /// only masks key columns.
    #[cfg(feature = "cuda")]
    fn forward_query_varlen(
        &self,
        hidden_states: &Tensor,
        valid_lens: &[usize],
        seqlens_q: &Tensor,
        seqlens_k: &Tensor,
        max_seqlen_k: usize,
        local_window: Option<usize>,
    ) -> Result<Tensor> {
        let (b, seq_len, d) = hidden_states.dims3()?;
        let qkv = match crate::gemm_m48_cuda::try_gemm_m48_k768(
            hidden_states,
            &self.qkv,
        )? {
            Some(qkv) => qkv,
            None => hidden_states.apply(&self.qkv)?,
        };

        let (q, k, v) = self.split_qkv(&qkv)?;
        let (q, k) = self.rotary_emb.apply_rotary_emb_thd(&q, &k)?;
        if local_window.is_none() && b == 1 && seq_len == 48 {
            if let Some(xs) = crate::query_attn_cuda::try_singleton_query_attn(
                &q.squeeze(0)?,
                &k.squeeze(0)?,
                &v.squeeze(0)?,
                seqlens_k,
                self.score_scale(),
            )? {
                let xs = xs.reshape((b, seq_len, d))?;
                return xs.apply(&self.proj);
            }
        }
        let q = q.reshape((
            b * seq_len,
            self.num_attention_heads,
            self.attention_head_size,
        ))?;
        let k = pack_varlen_thd(&k, valid_lens)?;
        let v = pack_varlen_thd(&v, valid_lens)?;
        let xs = match local_window {
            Some(window) => candle_flash_attn::flash_attn_varlen_windowed(
                &q,
                &k,
                &v,
                seqlens_q,
                seqlens_k,
                seq_len,
                max_seqlen_k,
                self.score_scale(),
                Some(window),
                Some(window),
            )?,
            None => candle_flash_attn::flash_attn_varlen(
                &q,
                &k,
                &v,
                seqlens_q,
                seqlens_k,
                seq_len,
                max_seqlen_k,
                self.score_scale(),
                false,
            )?,
        };

        let xs = xs.reshape((b, seq_len, d))?;
        xs.apply(&self.proj)
    }
}

#[derive(Clone)]
pub struct ModernBertMLP {
    wi: Linear,
    wo: Linear,
}

impl ModernBertMLP {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let wi = linear_no_bias(
            config.hidden_size,
            config.intermediate_size * 2,
            vb.pp("Wi"),
        )?;
        let wo = linear_no_bias(
            config.intermediate_size,
            config.hidden_size,
            vb.pp("Wo"),
        )?;
        Ok(Self { wi, wo })
    }
}

impl Module for ModernBertMLP {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        let xs = crate::cutlass_geglu::project_geglu(xs, &self.wi)?;
        #[cfg(not(feature = "cuda"))]
        let xs = {
            let xs = xs.apply(&self.wi)?.chunk(2, D::Minus1)?;
            (&xs[0].gelu_erf()? * &xs[1])?
        };
        xs.apply(&self.wo)
    }
}

#[derive(Clone)]
pub struct ModernBertLayer {
    attn: ModernBertAttention,
    mlp: ModernBertMLP,
    attn_norm: Option<EncoderNorm>,
    mlp_norm: EncoderNorm,
    uses_local_attention: bool,
}

impl ModernBertLayer {
    fn load(
        vb: VarBuilder,
        config: &Config,
        rotary_emb: Arc<RotaryEmbedding>,
        layer_id: usize,
    ) -> Result<Self> {
        let attn =
            ModernBertAttention::load(vb.pp("attn"), config, rotary_emb)?;
        let mlp = ModernBertMLP::load(vb.pp("mlp"), config)?;
        // Transformers uses Identity only on the first layer. Any other
        // missing or malformed tensor must fail the checkpoint load.
        let attn_norm = if layer_id == 0 {
            None
        } else {
            Some(EncoderNorm::load(
                config.hidden_size,
                config.layer_norm_eps,
                vb.pp("attn_norm"),
            )?)
        };
        let mlp_norm = EncoderNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("mlp_norm"),
        )?;
        Ok(Self {
            attn,
            mlp,
            attn_norm,
            mlp_norm,
            uses_local_attention: !layer_id
                .is_multiple_of(config.global_attn_every_n_layers),
        })
    }

    fn forward(&self, xs: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let residual = xs.clone();
        let mut xs = xs.clone();
        if let Some(norm) = &self.attn_norm {
            xs = xs.apply(norm)?;
        }

        let xs = self.attn.forward(&xs, attention_mask)?;
        let xs = (xs + residual)?;
        let mlp_out = xs.apply(&self.mlp_norm)?.apply(&self.mlp)?;
        let xs = (xs + mlp_out)?;
        Ok(xs)
    }

    #[cfg(feature = "cuda")]
    fn forward_unmasked(
        &self,
        xs: &Tensor,
        local_window: Option<usize>,
    ) -> Result<Tensor> {
        let residual = xs.clone();
        let mut xs = xs.clone();
        if let Some(norm) = &self.attn_norm {
            xs = xs.apply(norm)?;
        }

        let xs = self.attn.forward_unmasked(&xs, local_window)?;
        let xs = (xs + residual)?;
        let mlp_out = xs.apply(&self.mlp_norm)?.apply(&self.mlp)?;
        let xs = (xs + mlp_out)?;
        Ok(xs)
    }

    #[cfg(feature = "cuda")]
    fn normalize_attention_input(
        &self,
        xs: &Tensor,
        pending: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        if let (Some(pending), Some(norm)) = (pending, &self.attn_norm) {
            return crate::residual_norm_cuda::add_and_normalize(
                xs, pending, norm,
            );
        }
        let residual = match pending {
            Some(pending) => (xs + pending)?,
            None => xs.clone(),
        };
        let normalized = match &self.attn_norm {
            Some(norm) => residual.apply(norm)?,
            None => residual.clone(),
        };
        Ok((residual, normalized))
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_varlen_packed_input(
        &self,
        packed_xs: &Tensor,
        pending: Option<&Tensor>,
        valid_lens: &[usize],
        positions: &Tensor,
        seqlens: &Tensor,
        max_seq_len: usize,
        local_window: Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        let (residual, xs) =
            self.normalize_attention_input(packed_xs, pending)?;
        let attn_out = self.attn.forward_varlen_fully_packed(
            &xs,
            positions,
            valid_lens,
            seqlens,
            max_seq_len,
            local_window,
        )?;
        let (residual, normalized) =
            crate::residual_norm_cuda::add_and_normalize(
                &attn_out,
                &residual,
                &self.mlp_norm,
            )?;
        let mlp_out = normalized.apply(&self.mlp)?;
        Ok((residual, mlp_out))
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_query_varlen(
        &self,
        xs: &Tensor,
        pending: Option<&Tensor>,
        valid_lens: &[usize],
        seqlens_q: &Tensor,
        seqlens_k: &Tensor,
        max_seqlen_k: usize,
        local_window: Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        let (residual, xs) = self.normalize_attention_input(xs, pending)?;

        let xs = self.attn.forward_query_varlen(
            &xs,
            valid_lens,
            seqlens_q,
            seqlens_k,
            max_seqlen_k,
            local_window,
        )?;
        let (residual, normalized) =
            crate::residual_norm_cuda::add_and_normalize(
                &xs,
                &residual,
                &self.mlp_norm,
            )?;
        let mlp_out = normalized.apply(&self.mlp)?;
        Ok((residual, mlp_out))
    }
}

#[derive(Clone)]
pub struct ModernBertHead {
    dense: Linear,
    norm: EncoderNorm,
}

impl ModernBertHead {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let dense = linear_no_bias(
            config.hidden_size,
            config.hidden_size,
            vb.pp("dense"),
        )?;
        let norm = EncoderNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("norm"),
        )?;
        Ok(Self { dense, norm })
    }
}

impl Module for ModernBertHead {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.apply(&self.dense)?.gelu_erf()?.apply(&self.norm)?;
        Ok(xs)
    }
}

#[derive(Clone)]
pub struct ModernBertDecoder {
    decoder: Linear,
}

impl ModernBertDecoder {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        // The decoder weights are tied with the embeddings layer weights
        let decoder_weights = vb.get(
            (config.vocab_size, config.hidden_size),
            "embeddings.tok_embeddings.weight",
        )?;
        let decoder_bias = vb.get(config.vocab_size, "decoder.bias")?;
        let decoder = Linear::new(decoder_weights, Some(decoder_bias));
        Ok(Self { decoder })
    }
}

impl Module for ModernBertDecoder {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.apply(&self.decoder)?;
        Ok(xs)
    }
}

// A fully masked row can occur for a padded query outside the last
// key's local window. Match the eager model's finite masked_fill value
// so the row still has a well-defined softmax.
fn mask_value(dtype: DType) -> f32 {
    match dtype {
        DType::F16 => -65504.0,
        DType::BF16 => f32::from_bits(0xff7f_0000),
        _ => f32::MIN,
    }
}

// Global attention mask calculated from padded token inputs
fn prepare_4d_attention_mask(
    mask: &Tensor,
    dtype: DType,
    tgt_len: Option<usize>,
) -> Result<Tensor> {
    let bsz = mask.dim(0)?;
    let src_len = mask.dim(1)?;
    let tgt_len = tgt_len.unwrap_or(src_len);

    let expanded_mask = mask
        .to_dtype(dtype)?
        .unsqueeze(1)?
        .unsqueeze(2)?
        .expand((bsz, 1, tgt_len, src_len))?;

    let inverted_mask = (1.0 - expanded_mask)?;

    (inverted_mask * f64::from(mask_value(dtype)))?.to_dtype(dtype)
}

/// The greatest distance between any two positions is width - 1.
/// A radius of 64 covers a whole sequence only through width 65.
#[cfg(any(feature = "cuda", test))]
fn flash_window(width: usize, local_attention: usize) -> Option<usize> {
    let radius = local_attention / 2;
    (width > radius + 1).then_some(radius)
}

/// Validate before constructing any packed storage. FlashAttention reads
/// offsets as signed 32-bit integers and expects one nonempty key prefix
/// per input row. The padded product bounds both packed K and untrimmed Q.
fn validate_lengths(
    (batch, width): (usize, usize),
    max_positions: usize,
    lengths: Option<&[usize]>,
) -> Result<()> {
    if batch == 0
        || width == 0
        || width > max_positions
        || batch > i32::MAX as usize / width
    {
        candle_core::bail!(
            "invalid ModernBERT input shape ({batch}, {width}), position limit {max_positions}"
        )
    }
    if let Some(lengths) = lengths {
        if lengths.len() != batch
            || lengths.iter().any(|&n| n == 0 || n > width)
        {
            candle_core::bail!(
                "expected {batch} valid prefix lengths in 1..={width}"
            )
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cumulative_seqlens(
    valid_lens: &[usize],
    device: &Device,
) -> Result<(Tensor, usize)> {
    let mut seqlens = Vec::with_capacity(valid_lens.len() + 1);
    seqlens.push(0u32);
    let mut total = 0u32;
    let mut max_seq_len = 0usize;
    for &len in valid_lens {
        total += len as u32;
        seqlens.push(total);
        max_seq_len = max_seq_len.max(len);
    }
    Ok((
        Tensor::from_vec(seqlens, valid_lens.len() + 1, device)?,
        max_seq_len,
    ))
}

#[cfg(feature = "cuda")]
fn packed_position_ids(
    valid_lens: &[usize],
    device: &Device,
) -> Result<Tensor> {
    let total_tokens = valid_lens.iter().sum();
    let mut positions = Vec::with_capacity(total_tokens);
    for &len in valid_lens {
        positions.extend(0..len as u32);
    }
    Tensor::from_vec(positions, total_tokens, device)
}

#[cfg(feature = "cuda")]
fn pack_varlen_bsd(xs: &Tensor, valid_lens: &[usize]) -> Result<Tensor> {
    let mut packed = Vec::with_capacity(valid_lens.len());
    for (batch_idx, &len) in valid_lens.iter().enumerate() {
        packed.push(xs.i(batch_idx)?.narrow(0, 0, len)?);
    }
    Tensor::cat(&packed, 0)
}

/// Packs `(batch, seq, heads, head_dim)` rows into flash varlen's
/// `(total_tokens, heads, head_dim)` layout, keeping each sequence's
/// valid prefix only.
#[cfg(feature = "cuda")]
fn pack_varlen_thd(xs: &Tensor, valid_lens: &[usize]) -> Result<Tensor> {
    if let [len] = valid_lens {
        return xs.squeeze(0)?.narrow(0, 0, *len);
    }
    let mut packed = Vec::with_capacity(valid_lens.len());
    for (batch_idx, &len) in valid_lens.iter().enumerate() {
        packed.push(xs.i(batch_idx)?.narrow(0, 0, len)?);
    }
    Tensor::cat(&packed, 0)
}

#[cfg(feature = "cuda")]
fn unpack_varlen_bsd(
    xs: &Tensor,
    valid_lens: &[usize],
    max_seq_len: usize,
    device: &Device,
) -> Result<Tensor> {
    let (_, dim) = xs.dims2()?;
    let mut batches = Vec::with_capacity(valid_lens.len());
    let mut offset = 0usize;
    for &len in valid_lens {
        let valid = xs.narrow(0, offset, len)?;
        offset += len;
        if len < max_seq_len {
            let pad_len = max_seq_len - len;
            let padding = Tensor::zeros((pad_len, dim), xs.dtype(), device)?;
            batches.push(Tensor::cat(&[&valid, &padding], 0)?);
        } else {
            batches.push(valid);
        }
    }
    Tensor::stack(&batches, 0)
}

// Attention mask caused by the sliding window
fn get_local_attention_mask(
    seq_len: usize,
    max_distance: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mask: Vec<_> = (0..seq_len)
        .flat_map(|i| {
            (0..seq_len).map(move |j| {
                if j.abs_diff(i) > max_distance {
                    mask_value(dtype)
                } else {
                    0.
                }
            })
        })
        .collect();
    Tensor::from_slice(&mask, (seq_len, seq_len), device)?.to_dtype(dtype)
}

// ModernBERT backbone
#[derive(Clone)]
pub struct ModernBert {
    word_embeddings: Embedding,
    norm: EncoderNorm,
    layers: Vec<ModernBertLayer>,
    final_norm: EncoderNorm,
    max_positions: usize,
    local_attention_size: usize,
    local_attention_masks: Arc<LastUsedCache<usize, Tensor>>,
    #[cfg(feature = "cuda")]
    varlen_positions: Arc<LastUsedCache<Vec<usize>, Tensor>>,
}

impl ModernBert {
    #[cfg(feature = "cuda")]
    pub(crate) fn supports_document_stream(&self) -> bool {
        self.is_gte_bf16()
            && self.word_embeddings.embeddings().dims() == [50370, 768]
            && self.layers[0].mlp.wi.weight().dims() == [2304, 768]
    }

    #[cfg(feature = "cuda")]
    // A different Candle CUDA device owns an independent stream and
    // cuBLAS handle. Preserve the exact rounded weights on that stream.
    // Packed positions, masks and rotary tables must never cross streams.
    pub(crate) fn on_document_stream(&self, device: &Device) -> Result<Self> {
        let mut model = self.clone();
        let norm = |x: &EncoderNorm| {
            EncoderNorm::with_zero_bias(
                x.inner().weight().to_device(device)?,
                x.inner().eps(),
            )
        };
        model.word_embeddings = Embedding::new(
            self.word_embeddings.embeddings().to_device(device)?,
            self.word_embeddings.hidden_size(),
        );
        model.norm = norm(&self.norm)?;
        model.final_norm = norm(&self.final_norm)?;
        model.local_attention_masks = Arc::new(LastUsedCache::new());
        model.varlen_positions = Arc::new(LastUsedCache::new());
        let mut tables = [None, None];
        for layer in &mut model.layers {
            let attn = &mut layer.attn;
            let mlp = &mut layer.mlp;
            for linear in
                [&mut attn.qkv, &mut attn.proj, &mut mlp.wi, &mut mlp.wo]
            {
                *linear = Linear::new(
                    linear.weight().to_device(device)?,
                    linear.bias().map(|x| x.to_device(device)).transpose()?,
                );
            }
            layer.attn_norm = layer.attn_norm.as_ref().map(norm).transpose()?;
            layer.mlp_norm = norm(&layer.mlp_norm)?;
            let slot = &mut tables[usize::from(layer.uses_local_attention)];
            let rotary = if let Some(table) = slot {
                table
            } else {
                slot.insert(Arc::new(RotaryEmbedding {
                    sin: attn.rotary_emb.sin.to_device(device)?,
                    cos: attn.rotary_emb.cos.to_device(device)?,
                    packed_cos_sin: Arc::new(LastUsedCache::new()),
                }))
            };
            attn.rotary_emb = Arc::clone(rotary);
        }
        Ok(model)
    }

    pub fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        config.validate()?;
        let word_embeddings = embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("embeddings.tok_embeddings"),
        )?;
        let norm = EncoderNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("embeddings.norm"),
        )?;
        let global_rotary_emb = Arc::new(RotaryEmbedding::new(
            vb.dtype(),
            config,
            config.global_rope_theta,
            vb.device(),
        )?);
        let local_rotary_emb = Arc::new(RotaryEmbedding::new(
            vb.dtype(),
            config,
            config.local_rope_theta,
            vb.device(),
        )?);

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_id in 0..config.num_hidden_layers {
            let layer_uses_local_attention =
                layer_id % config.global_attn_every_n_layers != 0;
            layers.push(ModernBertLayer::load(
                vb.pp(format!("layers.{layer_id}")),
                config,
                if layer_uses_local_attention {
                    local_rotary_emb.clone()
                } else {
                    global_rotary_emb.clone()
                },
                layer_id,
            )?);
        }

        let final_norm = EncoderNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("final_norm"),
        )?;

        Ok(Self {
            word_embeddings,
            norm,
            layers,
            final_norm,
            max_positions: config.max_position_embeddings,
            local_attention_size: config.local_attention,
            local_attention_masks: Arc::new(LastUsedCache::new()),
            #[cfg(feature = "cuda")]
            varlen_positions: Arc::new(LastUsedCache::new()),
        })
    }

    pub fn forward(&self, xs: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (batch, seq_len) = xs.dims2()?;
        validate_lengths((batch, seq_len), self.max_positions, None)?;
        if mask.dims() != [batch, seq_len] {
            candle_core::bail!("expected a ({batch}, {seq_len}) attention mask")
        }
        let mut xs = xs.apply(&self.word_embeddings)?.apply(&self.norm)?;
        let attention_dtype = xs.dtype();
        let global_attention_mask =
            prepare_4d_attention_mask(mask, attention_dtype, None)?;
        let local_attention_mask =
            self.local_attention_masks.get_or_try_insert(&seq_len, || {
                get_local_attention_mask(
                    seq_len,
                    self.local_attention_size / 2,
                    attention_dtype,
                    xs.device(),
                )
            })?;
        // Combining two finite minima by addition can overflow to -inf.
        let combined_local_attention_mask =
            global_attention_mask.broadcast_minimum(&local_attention_mask)?;
        for layer in self.layers.iter() {
            let attention_mask = if layer.uses_local_attention {
                &combined_local_attention_mask
            } else {
                &global_attention_mask
            };
            xs = layer.forward(&xs, attention_mask)?;
        }
        let xs = xs.apply(&self.final_norm)?;
        Ok(xs)
    }

    /// FlashAttention has no F32 kernel here. Honor an explicit F32
    /// request throughout the encoder, including attention.
    #[cfg(feature = "cuda")]
    fn can_use_flash(&self) -> bool {
        let weights = self.word_embeddings.embeddings();
        weights.device().is_cuda()
            && matches!(weights.dtype(), DType::F16 | DType::BF16)
            && self.layers.first().is_some_and(|layer| {
                let size = layer.attn.attention_head_size;
                size <= 512 && size.is_multiple_of(8)
            })
    }

    #[cfg(feature = "cuda")]
    fn prefix_mask(xs: &Tensor, lengths: &[usize]) -> Result<Tensor> {
        let (batch, width) = xs.dims2()?;
        let mask: Vec<_> = lengths
            .iter()
            .flat_map(|&len| (0..width).map(move |col| u32::from(col < len)))
            .collect();
        Tensor::from_vec(mask, (batch, width), xs.device())
    }

    #[cfg(feature = "cuda")]
    pub fn forward_unmasked(&self, xs: &Tensor) -> Result<Tensor> {
        validate_lengths(xs.dims2()?, self.max_positions, None)?;
        if !self.can_use_flash() {
            let mask = Tensor::ones(xs.dims(), DType::U32, xs.device())?;
            return self.forward(xs, &mask);
        }
        let mut xs = xs.apply(&self.word_embeddings)?.apply(&self.norm)?;
        let window = flash_window(xs.dim(1)?, self.local_attention_size);
        for layer in self.layers.iter() {
            let effective_window =
                window.filter(|_| layer.uses_local_attention);
            xs = layer.forward_unmasked(&xs, effective_window)?;
        }
        let xs = xs.apply(&self.final_norm)?;
        Ok(xs)
    }

    #[cfg(feature = "cuda")]
    fn cached_packed_positions(
        &self,
        valid_lens: &[usize],
        device: &Device,
    ) -> Result<Tensor> {
        self.varlen_positions.get_or_try_insert(valid_lens, || {
            packed_position_ids(valid_lens, device)
        })
    }

    #[cfg(feature = "cuda")]
    pub fn forward_varlen_padded(
        &self,
        xs: &Tensor,
        valid_lens: &[usize],
    ) -> Result<Tensor> {
        self.forward_varlen_padded_with_mask(xs, valid_lens, None)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn forward_varlen_padded_with_mask(
        &self,
        xs: &Tensor,
        valid_lens: &[usize],
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        validate_lengths(xs.dims2()?, self.max_positions, Some(valid_lens))?;
        if !self.can_use_flash() {
            let owned_mask;
            let mask = match attention_mask {
                Some(mask) => mask,
                None => {
                    owned_mask = Self::prefix_mask(xs, valid_lens)?;
                    &owned_mask
                }
            };
            let output = self.forward(xs, mask)?;
            let width = valid_lens.iter().copied().max().unwrap_or(0);
            // Preserve the packed API's trimmed width and positive zero padding.
            let keep = mask.unsqueeze(2)?.broadcast_as(output.dims())?;
            return keep
                .where_cond(&output, &output.zeros_like()?)?
                .narrow(1, 0, width);
        }
        let xs = xs.apply(&self.word_embeddings)?;
        let (seqlens, max_seq_len) =
            cumulative_seqlens(valid_lens, xs.device())?;
        let positions =
            self.cached_packed_positions(valid_lens, xs.device())?;
        let window = flash_window(max_seq_len, self.local_attention_size);
        let mut packed_xs =
            pack_varlen_bsd(&xs, valid_lens)?.apply(&self.norm)?;
        let mut pending = None;
        for layer in self.layers.iter() {
            let effective_window =
                window.filter(|_| layer.uses_local_attention);
            let (residual, mlp_out) = layer.forward_varlen_packed_input(
                &packed_xs,
                pending.as_ref(),
                valid_lens,
                &positions,
                &seqlens,
                max_seq_len,
                effective_window,
            )?;
            packed_xs = residual;
            pending = Some(mlp_out);
        }
        if packed_xs.device().is_cuda() && packed_xs.dtype() == DType::BF16 {
            let normalized = match pending {
                Some(pending) => {
                    crate::residual_norm_cuda::add_and_normalize(
                        &packed_xs,
                        &pending,
                        &self.final_norm,
                    )?
                    .1
                }
                None => packed_xs.apply(&self.final_norm)?,
            };
            // Zero padding remains positive zero under the zero-bias CUDA norm.
            return unpack_varlen_bsd(
                &normalized,
                valid_lens,
                max_seq_len,
                xs.device(),
            );
        }
        if let Some(pending) = pending {
            packed_xs = (packed_xs + pending)?;
        }
        let xs = unpack_varlen_bsd(
            &packed_xs,
            valid_lens,
            max_seq_len,
            xs.device(),
        )?;
        xs.apply(&self.final_norm)
    }

    /// Forward pass for fixed-length query batches where padding rows
    /// must produce outputs (ColBERT query expansion feeds [MASK]
    /// expansion rows into MaxSim) without serving as attention keys.
    /// Rows keep the padded layout end to end; only k/v are packed to
    /// each sequence's valid prefix per layer.
    #[cfg(feature = "cuda")]
    pub fn forward_query_varlen(
        &self,
        xs: &Tensor,
        valid_lens: &[usize],
    ) -> Result<Tensor> {
        self.forward_query_varlen_with_mask(xs, valid_lens, None)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn forward_query_varlen_with_mask(
        &self,
        xs: &Tensor,
        valid_lens: &[usize],
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch, seq_len) = xs.dims2()?;
        validate_lengths(
            (batch, seq_len),
            self.max_positions,
            Some(valid_lens),
        )?;
        let window = flash_window(seq_len, self.local_attention_size);
        // Flash varlen aligns sliding windows to the bottom-right
        // diagonal when a sequence's key prefix is shorter than its
        // query rows, which diverges from ModernBERT's centered band.
        // Use the eager key mask to preserve all expansion outputs.
        if !self.can_use_flash()
            || (window.is_some() && valid_lens.iter().any(|&len| len < seq_len))
        {
            return match attention_mask {
                Some(mask) => self.forward(xs, mask),
                None => self.forward(xs, &Self::prefix_mask(xs, valid_lens)?),
            };
        }
        self.forward_query_flash(xs, valid_lens, window, None, None)
    }

    #[cfg(feature = "cuda")]
    fn is_gte_bf16(&self) -> bool {
        self.can_use_flash()
            && self.layers.len() == 22
            && self.layers[0].attn.num_attention_heads == 12
            && self.layers[0].attn.attention_head_size == 64
            && self.word_embeddings.embeddings().dtype() == DType::BF16
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn supports_query_graph(&self, width: usize) -> bool {
        self.is_gte_bf16()
            && width <= self.max_positions
            && flash_window(width, self.local_attention_size).is_none()
    }

    /// A single sequence starts at offset zero. Keep K and V at their
    /// padded strides and let attention read the true end on device.
    /// This is valid only when every local window covers the whole query.
    #[cfg(feature = "cuda")]
    pub(crate) fn forward_graph_query(
        &self,
        xs: &Tensor,
        query_offsets: &Tensor,
        key_offsets: &Tensor,
    ) -> Result<Tensor> {
        let (batch, width) = xs.dims2()?;
        if batch != 1 || !self.supports_query_graph(width) {
            candle_core::bail!("unsupported query graph shape")
        }
        self.forward_query_flash(
            xs,
            &[width],
            None,
            Some(query_offsets),
            Some(key_offsets),
        )
    }

    #[cfg(feature = "cuda")]
    fn forward_query_flash(
        &self,
        xs: &Tensor,
        valid_lens: &[usize],
        window: Option<usize>,
        query_offsets: Option<&Tensor>,
        key_offsets: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch, seq_len) = xs.dims2()?;
        let mut xs = xs.apply(&self.word_embeddings)?.apply(&self.norm)?;
        let seqlens_q = match query_offsets {
            Some(offsets) => offsets.clone(),
            None => {
                let uniform_q = vec![seq_len; batch];
                cumulative_seqlens(&uniform_q, xs.device())?.0
            }
        };
        let (seqlens_k, max_seqlen_k) = match key_offsets {
            Some(offsets) => (offsets.clone(), seq_len),
            None => cumulative_seqlens(valid_lens, xs.device())?,
        };
        let mut pending = None;
        for layer in self.layers.iter() {
            let effective_window =
                window.filter(|_| layer.uses_local_attention);
            let (residual, mlp_out) = layer.forward_query_varlen(
                &xs,
                pending.as_ref(),
                valid_lens,
                &seqlens_q,
                &seqlens_k,
                max_seqlen_k,
                effective_window,
            )?;
            xs = residual;
            pending = Some(mlp_out);
        }
        match pending {
            Some(pending) => Ok(crate::residual_norm_cuda::add_and_normalize(
                &xs,
                &pending,
                &self.final_norm,
            )?
            .1),
            None => xs.apply(&self.final_norm),
        }
    }
}

// ModernBERT for the fill-mask task
#[derive(Clone)]
pub struct ModernBertForMaskedLM {
    model: ModernBert,
    decoder: ModernBertDecoder,
    head: ModernBertHead,
}

impl ModernBertForMaskedLM {
    pub fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let model = ModernBert::load(vb.clone(), config)?;
        let decoder = ModernBertDecoder::load(vb.clone(), config)?;
        let head = ModernBertHead::load(vb.pp("head"), config)?;
        Ok(Self {
            model,
            decoder,
            head,
        })
    }

    pub fn forward(&self, xs: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let xs = self
            .model
            .forward(xs, mask)?
            .apply(&self.head)?
            .apply(&self.decoder)?;
        Ok(xs)
    }
}

#[derive(Clone)]
pub struct ModernBertClassifier {
    classifier: Linear,
}

impl ModernBertClassifier {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        // The decoder weights are tied with the embeddings layer weights
        let classifier = linear(
            config.hidden_size,
            config
                .classifier_config
                .as_ref()
                .map(|cc| cc.id2label.len())
                .unwrap_or_default(),
            vb.pp("classifier"),
        )?;
        Ok(Self { classifier })
    }
}

impl Module for ModernBertClassifier {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.apply(&self.classifier)?;
        softmax(&xs, D::Minus1)
    }
}

#[derive(Clone)]
pub struct ModernBertForSequenceClassification {
    model: ModernBert,
    head: ModernBertHead,
    classifier: ModernBertClassifier,
    classifier_pooling: ClassifierPooling,
}

impl ModernBertForSequenceClassification {
    pub fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let model = ModernBert::load(vb.clone(), config)?;
        let classifier = ModernBertClassifier::load(vb.clone(), config)?;
        let head = ModernBertHead::load(vb.pp("head"), config)?;
        Ok(Self {
            model,
            head,
            classifier,
            classifier_pooling: config
                .classifier_config
                .as_ref()
                .map(|cc| cc.classifier_pooling)
                .unwrap_or_default(),
        })
    }

    pub fn forward(&self, xs: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let output = self.model.forward(xs, mask)?;
        let last_hidden_state = match self.classifier_pooling {
            ClassifierPooling::CLS => output.i((.., .., 0))?,
            ClassifierPooling::MEAN => {
                let unsqueezed_mask =
                    &mask.unsqueeze(D::Minus1)?.to_dtype(DType::F32)?;
                let sum_output =
                    output.broadcast_mul(unsqueezed_mask)?.sum(1)?;
                sum_output.broadcast_div(
                    &mask.sum_keepdim(1)?.to_dtype(DType::F32)?,
                )?
            }
        };
        let xs = self
            .head
            .forward(&last_hidden_state)?
            .apply(&self.classifier)?;
        Ok(xs)
    }
}

#[cfg(test)]
mod attention_mask_tests {
    use super::*;

    fn sample_config() -> serde_json::Value {
        serde_json::json!({
            "vocab_size": 10, "hidden_size": 4, "num_hidden_layers": 2,
            "num_attention_heads": 2, "intermediate_size": 6,
            "max_position_embeddings": 128, "layer_norm_eps": 1e-5,
            "pad_token_id": 0, "global_attn_every_n_layers": 3,
            "global_rope_theta": 160000., "local_rope_theta": 10000.,
            "local_attention": 128
        })
    }

    #[test]
    fn honor_the_encoder_config_or_reject_unsupported_arithmetic() -> Result<()>
    {
        let mut json = sample_config();
        json["norm_eps"] = 1e-6.into();
        assert_eq!(Config::from_checkpoint(json.clone())?.layer_norm_eps, 1e-6);
        for key in ["attention_bias", "mlp_bias", "norm_bias"] {
            let mut variant = json.clone();
            variant[key] = true.into();
            assert!(Config::from_checkpoint(variant).is_err());
        }
        for key in ["type", "rope_type"] {
            let mut variant = json.clone();
            variant["rope_scaling"] = serde_json::json!({(key): "default"});
            Config::from_checkpoint(variant.clone())?;
            variant["rope_scaling"][key] = "linear".into();
            assert!(Config::from_checkpoint(variant).is_err());
        }
        json["hidden_activation"] = "silu".into();
        assert!(Config::from_checkpoint(json).is_err());
        for (key, bad) in [
            ("num_attention_heads", 0),
            ("num_attention_heads", 3),
            ("hidden_size", 6),
            ("global_attn_every_n_layers", 0),
            ("max_position_embeddings", 0),
            ("layer_norm_eps", 0),
        ] {
            let mut variant = sample_config();
            variant[key] = bad.into();
            assert!(Config::from_checkpoint(variant)?.validate().is_err());
        }
        Ok(())
    }

    #[test]
    fn scale_scores_after_projection_for_an_irrational_scale() -> Result<()> {
        let mut config = Config::from_checkpoint(sample_config())?;
        config.hidden_size = 8;
        config.num_attention_heads = 1;
        let device = &Device::Cpu;
        let eye = Tensor::eye(8, DType::F32, device)?;
        let vb = VarBuilder::from_tensors(
            HashMap::from([
                ("Wqkv.weight".into(), Tensor::cat(&[&eye, &eye, &eye], 0)?),
                ("Wo.weight".into(), eye.clone()),
            ]),
            DType::F32,
            device,
        );
        let rotary = Arc::new(RotaryEmbedding {
            cos: Tensor::ones((2, 4), DType::F32, device)?,
            sin: Tensor::zeros((2, 4), DType::F32, device)?,
            #[cfg(feature = "cuda")]
            packed_cos_sin: Arc::new(LastUsedCache::new()),
        });
        let attention = ModernBertAttention::load(vb, &config, rotary)?;
        // Folding 1/sqrt(8) into Q before rounding changes the checkpoint.
        assert_eq!(
            attention.qkv.weight().narrow(0, 0, 8)?.to_vec2::<f32>()?,
            eye.to_vec2::<f32>()?
        );
        let input = (eye.narrow(0, 0, 2)?.unsqueeze(0)? * 2.0)?;
        let mask = Tensor::zeros((1, 1, 2, 2), DType::F32, device)?;
        let output = attention.forward(&input, &mask)?.to_vec3::<f32>()?;
        let expected = 2. / (1. + (-4.0f32 / 8.0f32.sqrt()).exp());
        for (i, row) in output[0].iter().enumerate() {
            assert!((row[i] - expected).abs() < 1e-6);
            assert!((row[1 - i] - (2. - expected)).abs() < 1e-6);
            assert!(row[2..].iter().all(|&v| v == 0.));
        }
        Ok(())
    }

    #[test]
    fn only_layer_zero_omits_the_attention_norm() -> Result<()> {
        let config: Config = serde_json::from_value(sample_config()).unwrap();
        let device = &Device::Cpu;
        let mut tensors = HashMap::new();
        for (name, dims) in [
            ("embeddings.tok_embeddings", vec![10, 4]),
            ("embeddings.norm", vec![4]),
            ("final_norm", vec![4]),
        ] {
            tensors.insert(
                format!("{name}.weight"),
                Tensor::ones(dims, DType::F32, device)?,
            );
        }
        for i in 0..2 {
            for (name, dims) in [
                ("attn.Wqkv", vec![12, 4]),
                ("attn.Wo", vec![4, 4]),
                ("mlp.Wi", vec![12, 4]),
                ("mlp.Wo", vec![4, 6]),
                ("mlp_norm", vec![4]),
            ] {
                tensors.insert(
                    format!("layers.{i}.{name}.weight"),
                    Tensor::ones(dims, DType::F32, device)?,
                );
            }
        }
        let load = |tensors| {
            ModernBert::load(
                VarBuilder::from_tensors(tensors, DType::F32, device),
                &config,
            )
        };
        let key = "layers.1.attn_norm.weight".to_string();
        assert!(load(tensors.clone()).is_err(), "missing second norm");
        tensors.insert(key.clone(), Tensor::ones(3, DType::F32, device)?);
        assert!(load(tensors.clone()).is_err(), "malformed second norm");
        tensors.insert(key, Tensor::ones(4, DType::F32, device)?);
        let model = load(tensors)?;
        assert!(model.layers[0].attn_norm.is_none());
        assert!(model.layers[1].attn_norm.is_some());
        Ok(())
    }

    #[test]
    fn validate_before_packing_flash_offsets() -> Result<()> {
        validate_lengths((2, 128), 128, Some(&[128, 1]))?;
        validate_lengths((2, 128), 128, Some(&[1, 64]))?;
        for lengths in [&[][..], &[2], &[1, 2, 3], &[128, 0], &[129, 1]] {
            assert!(validate_lengths((2, 128), 128, Some(lengths)).is_err());
        }
        for shape in [
            (0, 2),
            (1, 0),
            (2, 129),
            (i32::MAX as usize, 2),
            (usize::MAX, 128),
        ] {
            assert!(validate_lengths(shape, 128, None).is_err());
        }
        Ok(())
    }

    #[test]
    fn flash_window_covers_exactly_the_eager_band() -> Result<()> {
        for size in [0, 1, 2, 16, 127, 128, 129] {
            let radius = size / 2;
            for width in [1, radius + 1, radius + 2, size + 1, size + 2] {
                let eager = get_local_attention_mask(
                    width,
                    radius,
                    DType::F32,
                    &Device::Cpu,
                )?
                .to_vec2::<f32>()?;
                let window = flash_window(width, size).unwrap_or(usize::MAX);
                for (i, row) in eager.iter().enumerate() {
                    for (j, value) in row.iter().enumerate() {
                        assert_eq!(*value == 0., i.abs_diff(j) <= window);
                    }
                }
            }
        }
        assert_eq!(flash_window(65, 128), None);
        assert_eq!(flash_window(66, 128), Some(64));
        Ok(())
    }

    #[test]
    fn fully_masked_query_rows_use_one_finite_minimum() -> Result<()> {
        let device = &Device::Cpu;
        let mask = Tensor::new(&[[1u32, 0, 0, 0]], device)?;
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let keys = prepare_4d_attention_mask(&mask, dtype, None)?;
            let local = get_local_attention_mask(4, 1, dtype, device)?;
            let combined =
                keys.broadcast_minimum(&local)?.to_dtype(DType::F32)?;
            let rows = combined.i((0, 0))?.to_vec2::<f32>()?;
            let min = mask_value(dtype);
            assert!(min.is_finite());
            assert_eq!(rows[0], [0., min, min, min]);
            assert_eq!(rows[1], [0., min, min, min]);
            assert_eq!(rows[2], [min; 4]);
            assert_eq!(rows[3], [min; 4]);
            let probabilities =
                softmax_last_dim(&combined)?.i((0, 0))?.to_vec2::<f32>()?;
            assert_eq!(probabilities[0], [1., 0., 0., 0.]);
            assert_eq!(probabilities[3], [0.25; 4]);
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod residual_norm_tests {
    use super::*;

    fn assert_matches_bits(actual: &Tensor, expected: &Tensor) -> Result<()> {
        assert_eq!(actual.dims(), expected.dims());
        let bits = |tensor: &Tensor| -> Result<Vec<u32>> {
            Ok(tensor
                .flatten_all()?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        for (index, (actual, expected)) in
            bits(actual)?.iter().zip(bits(expected)?).enumerate()
        {
            assert_eq!(*actual, expected, "encoder element {index}");
        }
        Ok(())
    }

    fn forward_documents_separately(
        model: &ModernBert,
        ids: &Tensor,
        valid_lens: &[usize],
    ) -> Result<Tensor> {
        let embeddings = ids.apply(&model.word_embeddings)?;
        let (seqlens, max_seq_len) =
            cumulative_seqlens(valid_lens, ids.device())?;
        let positions =
            model.cached_packed_positions(valid_lens, ids.device())?;
        let mut xs =
            pack_varlen_bsd(&embeddings, valid_lens)?.apply(&model.norm)?;
        for layer in &model.layers {
            let normalized = match &layer.attn_norm {
                Some(norm) => xs.apply(norm)?,
                None => xs.clone(),
            };
            let window = (layer.uses_local_attention
                && max_seq_len - 1 > model.local_attention_size / 2)
                .then_some(model.local_attention_size / 2);
            let attention = layer.attn.forward_varlen_fully_packed(
                &normalized,
                &positions,
                valid_lens,
                &seqlens,
                max_seq_len,
                window,
            )?;
            xs = (attention + xs)?;
            let mlp = xs.apply(&layer.mlp_norm)?.apply(&layer.mlp)?;
            xs = (xs + mlp)?;
        }
        unpack_varlen_bsd(&xs, valid_lens, max_seq_len, ids.device())?
            .apply(&model.final_norm)
    }

    fn forward_queries_separately(
        model: &ModernBert,
        ids: &Tensor,
        valid_lens: &[usize],
    ) -> Result<Tensor> {
        let (batch, seq_len) = ids.dims2()?;
        let (seqlens_q, _) =
            cumulative_seqlens(&vec![seq_len; batch], ids.device())?;
        let (seqlens_k, max_seqlen_k) =
            cumulative_seqlens(valid_lens, ids.device())?;
        let mut xs = ids.apply(&model.word_embeddings)?.apply(&model.norm)?;
        for layer in &model.layers {
            let normalized = match &layer.attn_norm {
                Some(norm) => xs.apply(norm)?,
                None => xs.clone(),
            };
            let window = (layer.uses_local_attention
                && seq_len - 1 > model.local_attention_size / 2)
                .then_some(model.local_attention_size / 2);
            let attention = layer.attn.forward_query_varlen(
                &normalized,
                valid_lens,
                &seqlens_q,
                &seqlens_k,
                max_seqlen_k,
                window,
            )?;
            xs = (attention + xs)?;
            let mlp = xs.apply(&layer.mlp_norm)?.apply(&layer.mlp)?;
            xs = (xs + mlp)?;
        }
        xs.apply(&model.final_norm)
    }

    #[test]
    #[ignore = "requires CUDA and cached GTE-ModernColBERT-v1"]
    fn residual_norm_matches_encoder_bits_including_padding()
    -> anyhow::Result<()> {
        let device = Device::new_cuda(0)?;
        let colbert: crate::ColBERT =
            crate::ColBERT::from("lightonai/GTE-ModernColBERT-v1")
                .with_device(device.clone())
                .with_dtype(DType::BF16)
                .try_into()?;
        let crate::BaseModel::ModernBert(model) = &colbert.model else {
            panic!("expected ModernBERT");
        };
        assert!(model.layers[0].attn_norm.is_none());
        for (seq_len, valid_lens, is_query) in [
            (145, vec![145, 37, 1], false),
            (96, vec![96, 66, 65], false),
            (7, vec![1, 7, 3], false),
            (32, vec![5, 17, 31], true),
            (32, vec![7], true),
        ] {
            let batch = valid_lens.len();
            let ids = Tensor::from_vec(
                (0..batch * seq_len)
                    .map(|i| (i * 37 % 20000 + 1) as u32)
                    .collect(),
                (batch, seq_len),
                &device,
            )?;
            let expected = if is_query {
                forward_queries_separately(model, &ids, &valid_lens)?
            } else {
                forward_documents_separately(model, &ids, &valid_lens)?
            };
            let before = crate::residual_norm_cuda::DISPATCH_COUNT.get();
            let actual = if is_query {
                model.forward_query_varlen(&ids, &valid_lens)?
            } else {
                model.forward_varlen_padded(&ids, &valid_lens)?
            };
            assert_eq!(
                crate::residual_norm_cuda::DISPATCH_COUNT.get() - before,
                2 * model.layers.len()
            );
            assert_matches_bits(&actual, &expected)?;
            if !is_query {
                for (batch, len) in valid_lens.iter().copied().enumerate() {
                    if len == seq_len {
                        continue;
                    }
                    let padding =
                        actual.i(batch)?.narrow(0, len, seq_len - len)?;
                    assert!(
                        padding
                            .flatten_all()?
                            .to_dtype(DType::F32)?
                            .to_vec1::<f32>()?
                            .iter()
                            .all(|value| value.to_bits() == 0)
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod flash_tests;
