pub mod builder;
#[cfg(feature = "cuda")]
mod cutlass_geglu;
#[cfg(feature = "cuda")]
mod document_stream;
mod encoder_norm;
pub mod error;
#[cfg(feature = "cuda")]
mod geglu_cuda;
#[cfg(feature = "cuda")]
mod gemm_m48_cuda;
#[cfg(feature = "cuda")]
mod l2norm_cuda;
pub mod model;
pub mod modernbert;
pub mod pooling;
#[cfg(feature = "cuda")]
mod query_attn_cuda;
#[cfg(feature = "cuda")]
mod query_graph;
#[cfg(feature = "cuda")]
mod residual_norm_cuda;
#[cfg(feature = "cuda")]
mod rope_cuda;
#[cfg(feature = "cuda")]
mod softmax_cuda;
pub mod types;
pub mod utils;

pub use builder::ColbertBuilder;
pub use error::ColbertError;
pub use model::{BaseModel, ColBERT};
pub use pooling::hierarchical_pooling;
pub use types::{
    EncodeInput,
    EncodeOutput,
    RawSimilarityOutput,
    Similarities,
    SimilarityInput,
};
pub use utils::normalize_l2;
