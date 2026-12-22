# CUDA audit and reproducible baselines

The audit starts at `fd262fc43ead` on 2026-12-22. The MCP cleanup through
`a545768a20de` removes HTTP, browser assets, chat and upload support. It
leaves the CLI, indexing pipeline and stdio server. The first encoder
measurements use that model code with the test drivers added below. The
[previous experiment log](speed-up-v1.0.md) describes older versions and
fixtures. Do not multiply gains from different experiments.

## Test environment

- Shared Linux desktop, RTX 3080 Ti (SM 86, 12 GiB), driver 595.45.04.
  The tests use GPU 0, release builds, Rust 1.100.0, Candle 0.11.1 and
  cudarc 0.19.10. PTX targets compute 80. The primary measurements use
  nvcc 13.2.86, GCC 15.3 and cuBLASLt 130401. The second build uses nvcc
  12.9.86, GCC 14.3 and cuBLASLt 120901 to exercise the guarded dual GEMM.
- The previous Nix shell emitted PTX 9.5. The installed driver rejected
  the module with CUDA error 222. The flake now selects CUDA 13.2 and its
  supported host compiler. PTX 9.2 loaded successfully. Check the toolkit,
  driver, actual dynamically loaded cuBLASLt version and GPU on each host.
  The Nix package and the standalone compiler kits may differ in patch level.
- Use `nix develop`, a writable Cargo target directory and a local model
  snapshot. Set `CUDA_COMPUTE_CAP=80` and `CUDAFORGE_THREADS=4` before
  building. Use separate target and FlashAttention build directories for
  different toolkits. Tests marked as requiring a GPU must actually run on
  CUDA. A CPU fallback cannot establish GPU parity.

## Independent encoder reference

The reference follows the public [pylate-rs 1.0.4 encoder](https://github.com/lightonai/pylate-rs/tree/7033ed6d95ff5a44db1716ac05e7b98645d08f3c/src)
contract for prefixes, prompt text, expansion and padding. The Python
script reads those settings, tokenizes independently, runs the original
Hugging Face checkpoint in eager CPU F32 and applies the saved projection
matrices, including LateOn's residuals. It checks the model load report
and fingerprints all JSON and safetensors files before comparison. This
isolates the encoder from pooling, quantization, candidate selection and
any alternate punctuation filtering in other clients.

Use these exact LightOn snapshots. Each row links to a model revision.

| Model                                                                                                                       | Query / document limits | Valid rows checked | Largest CPU MaxSim error |
| --------------------------------------------------------------------------------------------------------------------------- | ----------------------: | -----------------: | -----------------------: |
| [GTE-ModernColBERT-v1](https://huggingface.co/lightonai/GTE-ModernColBERT-v1/tree/25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639) |                48 / 300 |              1,393 |                  1.91e-6 |
| [ColBERT-Zero](https://huggingface.co/lightonai/ColBERT-Zero/tree/43aefda07cf4fea7a13dbdab0eef8ecf78580d3d)                 |                39 / 519 |              1,658 |                  2.86e-6 |
| [LateOn](https://huggingface.co/lightonai/LateOn/tree/62911e105059585d244384c7d17826e35f669c17)                             |                32 / 300 |              1,393 |                  9.54e-7 |
| [colbertv2.0](https://huggingface.co/lightonai/colbertv2.0/tree/0b9b1e380096a3b72b6b4877f68d59effb62e0f2)                   |                32 / 300 |              1,516 |                  7.63e-6 |

[CPU measurements](benchmarks/cuda/reference-cpu.jsonl) cover 5,960
valid token rows. Minimum cosine exceeded 0.9999999998 on each model.
All 20 top documents agreed. Each model sees five queries, seven mixed
documents including empty and truncated input, six single-document
widths (65, 66, 96, 128, 129 and 130) and a ragged batch. A longer
companion can hide a bug in attention routing that depends on batch
width. Keep the single-document cases separate.

Use a Python 3.13 virtual environment and one work directory per snapshot.
Set `snapshot` to a directory containing the checkpoint, tokenizer, JSON
files and Dense subdirectories. Use the revision hash as its basename to
make the output identifiable.

```bash
uv pip install --index https://download.pytorch.org/whl/cpu \
  'torch==2.6.0+cpu' 'transformers==4.48.2' 'tokenizers==0.21.4' 'numpy==2.2.6'
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=6 HF_HUB_OFFLINE=1
cargo build --locked --release -p docbert-pylate --features cuda --examples
bin="${CARGO_TARGET_DIR:-target}/release/examples"
work="$(mktemp -d)"
python scripts/check-encoder-reference.py "$snapshot" "$work" generate
python scripts/check-encoder-reference.py "$snapshot" "$work" \
  check "$bin/encoder_reference" cpu --min-cos 0.9999
```

All modes require matching dimensions and document lengths, finite F32
outputs, exact zero padding and normalized valid vectors (absolute norm
error at most 2e-5). Compute token cosine in F64. For MaxSim, exclude
padded document tokens before taking maxima, then sum in query order.
A padded zero would beat any negative match. Compare the entire score
matrix and report top-1 changes. This small fixture detects regressions.
It cannot establish corpus-wide retrieval quality.

## PLAID and original implementations

Compare [Stanford ColBERT's residual codec](https://github.com/stanford-futuredata/ColBERT/blob/cc4f3dc91c0b45d2d08c251d9d95178285c65f1c/colbert/indexing/codecs/residual.py)
and [fast-plaid indexing](https://github.com/lightonai/fast-plaid/blob/df2be46ee930d066507a813208e4cfd1117eac74/rust/index/create.rs)
and [search](https://github.com/lightonai/fast-plaid/blob/df2be46ee930d066507a813208e4cfd1117eac74/rust/search/search.rs)
with `docbert-plaid`'s scalar codec, tensor backend and persisted format.
Their indexes are not interchangeable.

- Assignment minimizes squared L2 distance. Dropping the point norm is
  valid because it is constant over centers. Maximizing a dot product
  alone would require equal center norms. Keep each center norm, including
  in the new warp reduction. A second pass retains the old center when
  the cluster is empty. Near ties may depend on GEMM rounding.
- Candle's CUDA argmin could return a later equal minimum from a lower
  reduction lane. The negative control returned `[2, 2]` for expected
  `[1, 2]`. Change `cc7daf63f02d` compares score and original column
  together. It keeps the original F32 scale and add, avoids writing two
  intermediate matrices and prefers the earliest equal minimum. The
  tests exercise nonzero offsets, partial warps and 1 to 4,097 centers.
- Stanford uses the default lower bucket on equality. The two booleans in
  fast-plaid's [tch bucketize](https://docs.rs/tch/0.20.0/tch/struct.Tensor.html#method.bucketize)
  are `out_int32` and `right`. DocBERT learns cutoffs from the first
  value in the upper slice and uses slice means. It counts cutoffs
  **less than or equal to** the residual and packs low bits first.
  Retain that convention for existing indexes. Change `4620697b4a3a`
  rejects a nonfinite single cutoff that escaped a pairwise check.
- `search/backend_tests.rs` compares 1, 2, 4 and 8 bits, widths 13 and
  128, ties, chunk boundaries, candidate permutations, exact IDs and
  bytes, decoded components within 1e-6 and signed MaxSim within 1e-5.
  Candidate pruning is approximate. The benchmark probes every center
  and scores every document so pruning cannot hide a bad score.

```bash
cargo test --locked --release -p docbert-plaid --features cuda \
  --lib -- --include-ignored --test-threads=1
cargo build --locked --release -p docbert-plaid --features cuda --example plaid_speed
```

All 121 PLAID library tests including the GPU cases passed on CUDA 13.2.
Compute Sanitizer memcheck reported zero errors on the CUDA assignment,
tie and scalar pipeline cases.

## Timing and exact comparisons

Save the release example binaries at each revision outside the target
directory. Run the same command line on the same GPU, with an otherwise
idle compute queue. The paired driver alternates AB and BA, refuses CPU
fallback and compares SHA-256 of the complete result of every run against
the first. It records binary digests, arguments, each pair and medians.
The speedup is the median of per-pair time ratios A/B. Record wins too.
Differences on an unchanged control indicate noise.

```bash
python scripts/bench-cuda.py plaid "$before/plaid_speed" "$after/plaid_speed" 12
python scripts/bench-cuda.py documents "$before/encode_speed" "$after/encode_speed" \
  12 --model "$snapshot" --docs 128 --batch-size 64 --repeats 5
python scripts/bench-cuda.py queries "$before/encode_speed" "$after/encode_speed" \
  12 --model "$snapshot"
```

Each PLAID process warms up five times and measures 21 synchronized
iterations per operation. The fixture uses 65,536 unit vectors of width
128, 256 centers, two-bit residuals, 512 documents and 12 query tokens.
The dump includes all center IDs, packed bytes, result IDs in rank order
and F32 score bits. [Raw assignment pairs](benchmarks/cuda/plaid-assignment.json)
compare the previous Candle path to `cc7daf63f02d` on a tie-free fixture.
All 24 dumps matched. These numbers exclude model inference, training,
disk I/O and index construction.

| Operation                     | Previous median (ms) | Stable assignment (ms) | Paired speedup |  Wins |
| ----------------------------- | -------------------: | ---------------------: | -------------: | ----: |
| Assignment                    |                5.180 |                  1.146 |          4.53× | 12/12 |
| Encoding including assignment |                8.010 |                  7.008 |          1.14× | 12/12 |
| Search, unchanged control     |                4.198 |                  3.982 |          1.05× |  9/12 |
