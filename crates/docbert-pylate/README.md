# docbert-pylate

This crate is a Rust library for late-interaction (ColBERT) model inference.
The [`docbert`](../../) crate uses this library to encode queries and
documents.

This crate is a vendored, Rust-only fork of
[`pylate-rs`](https://github.com/lightonai/pylate-rs). We removed the upstream
Python, WebAssembly, and npm packaging layers. Only the crates in this
workspace use `docbert-pylate` as a library. We will not publish
`docbert-pylate` as a standalone crate.

## What this crate gives

This crate gives you:

- A `ColBERT` model that you can load from a Hugging Face repository or a
  local directory
- BERT and ModernBERT backbones that use
  [Candle](https://github.com/huggingface/candle)
- Query and document encoding with batched, rayon-parallel CPU execution
- Optional CUDA, Metal, MKL, and Accelerate backends
- Hierarchical token pooling for document embeddings.

## Acceleration features

| Feature      | Backend              |
| ------------ | -------------------- |
| _(default)_  | Standard CPU         |
| `accelerate` | Apple CPU (macOS)    |
| `mkl`        | Intel CPU (MKL)      |
| `metal`      | Apple GPU (M-series) |
| `cuda`       | NVIDIA GPU (CUDA)    |

The `docbert` and `docbert-core` crates give these features to
`docbert-pylate`. For the user-facing build options, refer to the top-level
`docbert` crate.

With CUDA, `ColBERT::encode` automatically records and replays the
forward pass for [eligible BF16 singleton queries](../../docs/mcp.md#cuda-query-replay).
Keep the model alive across calls to reuse the recording. The first
query starts a worker. Each returned tensor owns its result, so
subsequent queries cannot overwrite it. The read-only
`cuda_query_graph_replays()` counter reports successful launches on
the active graph.

Document batches can overlap on two streams when the default BF16
GTE model has at least two batches to encode, the token budget is
at most 19,200 per batch and at least 2 GiB is free on the GPU.
The first such pair creates a second copy of the weights on the same
GPU. Queries and single batches alone never request it. Explicit
streams stay under the caller's control. `cuda_document_pairs()`
counts the pairs completed by the model.

## License

This crate has the MIT license. The upstream `pylate-rs` has the same license.
