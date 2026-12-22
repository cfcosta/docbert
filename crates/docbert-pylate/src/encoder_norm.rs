//! ModernBERT's bias-free LayerNorm. Only this type can enter the fused
//! residual kernel, which has no parameter for a learned bias.
use candle_core::{Result, Tensor};
use candle_nn::{LayerNorm, Module, VarBuilder, layer_norm_no_bias};

#[derive(Clone)]
pub(crate) struct EncoderNorm(LayerNorm);

impl EncoderNorm {
    pub(crate) fn load(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let plain = layer_norm_no_bias(size, eps, vb)?;
        if plain.weight().device().is_cuda() {
            Self::with_zero_bias(plain.weight().clone(), eps)
        } else {
            Ok(Self(plain))
        }
    }

    // Candle selects its fused CUDA LayerNorm only with a bias tensor.
    // Keep a persistent +0 for that path. Its F32 reduction and rounding
    // can differ from the composed no-bias implementation.
    pub(crate) fn with_zero_bias(weight: Tensor, eps: f64) -> Result<Self> {
        let bias = weight.zeros_like()?;
        Ok(Self(LayerNorm::new(weight, bias, eps)))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn inner(&self) -> &LayerNorm {
        &self.0
    }
}

impl Module for EncoderNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.0.forward(input)
    }
}
