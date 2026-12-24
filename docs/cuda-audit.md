# CUDA audit and reproducible baselines

The audit starts at `fd262fc43ead` on 2026-12-22. The MCP cleanup through
`a545768a20de` removes HTTP, browser assets, chat and upload support. It
leaves the CLI, indexing pipeline and stdio server. The first encoder
measurements use that model code with the test drivers added below. The
[previous experiment log](speed-up-v1.0.md) describes older versions and
fixtures. See the [Strata review](strata.md) for experiments against
the corrected encoder and codec. Do not multiply gains from different
experiments.

Use the [release results](release-results.md) for the installed packages,
the built-in model name, fresh indexes and per-query samples.

For the development runs, see the [MCP measurements](strata.md#measure-the-stdio-server).
On the 9,000-chunk SciFact fixture prepared with a local checkpoint path,
scoring every chunk raised BF16 semantic Recall@10 from 58.85% to 87.22%.
The model name enters the chunk IDs, so these numbers are specific to
that index. Reusing those decoded
rows cut warm median latency from 16.98 to 5.04 ms at identical responses.
These are separate comparisons. The default switches to exhaustive
scoring only for CUDA indexes within a 512 MiB budget. See the
[configuration and limits](mcp.md#semantic-search-settings).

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

| Model                                                                                                                                 | Query / document limits | Valid rows checked | Largest CPU MaxSim error |
| ------------------------------------------------------------------------------------------------------------------------------------- | ----------------------: | -----------------: | -----------------------: |
| [GTE-ModernColBERT-v1](https://huggingface.co/lightonai/GTE-ModernColBERT-v1/tree/25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639)           |                48 / 300 |              1,393 |                  1.91e-6 |
| [ColBERT-Zero](https://huggingface.co/lightonai/ColBERT-Zero/tree/43aefda07cf4fea7a13dbdab0eef8ecf78580d3d)                           |                39 / 519 |              1,658 |                  2.86e-6 |
| [LateOn](https://huggingface.co/lightonai/LateOn/tree/62911e105059585d244384c7d17826e35f669c17)                                       |                32 / 300 |              1,393 |                  9.54e-7 |
| [colbertv2.0](https://huggingface.co/lightonai/colbertv2.0/tree/0b9b1e380096a3b72b6b4877f68d59effb62e0f2)                             |                32 / 300 |              1,516 |                  7.63e-6 |
| [answerai-colbert-small-v1](https://huggingface.co/lightonai/answerai-colbert-small-v1/tree/e507cd12947a2b4b52201d150967df3c19a90590) |                32 / 300 |              1,516 |                  5.72e-6 |

[CPU measurements](benchmarks/cuda/reference-cpu.jsonl) cover 7,476
valid token rows. Minimum cosine exceeded 0.9999999998 on each model.
All 25 top documents agreed. Each model sees five queries, seven mixed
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

The low-level [pylate-rs similarity](https://github.com/lightonai/pylate-rs/blob/7033ed6d95ff5a44db1716ac05e7b98645d08f3c/src/model.rs#L322-L337)
and DocBERT's matching `ColBERT::similarity` reduce every supplied row.
Use unpadded documents with that API. The oracle, timed comparisons and
production PLAID retrieval use valid lengths or token offsets. The
search tests use content-derived chunk IDs and register their owners.
The previous fixture used raw document IDs and no owners, so the
semantic-only test failed while hybrid tests could pass on lexical hits.

### Compare with upstream pylate-rs

[Original encoder source](https://github.com/lightonai/pylate-rs/blob/7033ed6d95ff5a44db1716ac05e7b98645d08f3c/src/model.rs#L74-L148)
loads both the trunk and projection in F32. Build
[the adapter](../scripts/upstream_reference.rs) as an example inside
that checkout. It calls the unmodified public encoder on groups of up
to four inputs. The upstream method concatenates internal batches even
when their padded widths differ, so the adapter pads **returned**
tensors to a common width. It infers document lengths from trailing
zero rows. The checker independently enforces the lengths, positions
of zero padding and unit norms.

Use a dedicated Cargo target and the [audit lockfile](benchmarks/cuda/upstream-Cargo.lock)
with SHA-256 `9d6bd00278ec791a3dd080014007123600d8747807289c64231597e36b303b64`.
This run used Candle 0.9.2, cudarc 0.19.10, tokenizers 0.21.4 and CUDA
12.9. The CPU and CUDA runs used the same CUDA-enabled executable.

```bash
up="$work/pylate-rs"
git clone https://github.com/lightonai/pylate-rs "$up"
git -C "$up" checkout --detach 7033ed6d95ff5a44db1716ac05e7b98645d08f3c
mkdir -p "$up/examples"
cp scripts/upstream_reference.rs "$up/examples/"
cp docs/benchmarks/cuda/upstream-Cargo.lock "$up/Cargo.lock"
CARGO_TARGET_DIR="$work/upstream-target" cargo build --release --locked \
  --manifest-path "$up/Cargo.toml" --features cuda --example upstream_reference
original="$work/upstream-target/release/examples/upstream_reference"
# Use the oracle directory produced for each snapshot in the preceding section.
python scripts/check-encoder-reference.py "$snapshot" "$oracle" \
  check "$original" cuda-f32 --min-cos .9999
# For ColBERT-Zero only, align the input strings using the public prefix overrides.
UPSTREAM_WITH_PROMPTS=1 python scripts/check-encoder-reference.py "$zero" "$zero_oracle" \
  check "$original" cuda-f32 --min-cos .9999
```

Maximum absolute MaxSim error against the eager PyTorch reference on
the small fixtures. All four aligned cases kept all five winners on
each backend. The last two rows are negative controls.

| Checkpoint or stress case     |   [Upstream CPU](benchmarks/cuda/upstream-cpu.jsonl) |  [Upstream CUDA](benchmarks/cuda/upstream-cuda-f32.jsonl) |
| ----------------------------- | ---------------------------------------------------: | --------------------------------------------------------: |
| GTE-ModernColBERT-v1          |                                              2.86e-6 |                                                   1.91e-6 |
| ColBERT-Zero, prompts aligned | [1.91e-6](benchmarks/cuda/upstream-prompt-cpu.jsonl) | [2.86e-6](benchmarks/cuda/upstream-prompt-cuda-f32.jsonl) |
| colbertv2.0                   |                                              7.63e-6 |                                                   9.54e-6 |
| answerai-colbert-small-v1     |                                              5.72e-6 |                                                   7.63e-6 |
| GTE expansion 96              |                                             0.183128 |                                                  0.183136 |
| GTE expansion 130             |                                             1.065300 |                                                  1.065308 |

Three differences affect which reference to use.

- The [upstream builder](https://github.com/lightonai/pylate-rs/blob/7033ed6d95ff5a44db1716ac05e7b98645d08f3c/src/builder.rs#L169-L206)
  omits the optional ColBERT-Zero prompts. With its defaults the query
  shape was `[5,12,128]` instead of `[5,15,128]` on both backends. The
  aligned run appended `search_query: ` and `search_document: ` to the
  configured prefixes. DocBERT's library reads the prompts directly.
  The application deliberately clears the query prompt. The default GTE
  model has no such prompts.
- Upstream loads a single linear projection from `1_Dense`. On LateOn
  both backends returned `[5,12,1536]`. The [checkpoint](https://huggingface.co/lightonai/LateOn/tree/62911e105059585d244384c7d17826e35f669c17)
  specifies three Dense stages with widths 1,536, 768 and 128. The first
  two include residual weights. Use the full PyTorch stack for this
  model. Both DocBERT implementations returned `[5,12,128]`.
- On fully blocked expansion rows, [upstream adds](https://github.com/lightonai/pylate-rs/blob/7033ed6d95ff5a44db1716ac05e7b98645d08f3c/src/modernbert.rs#L219-L224)
  a local mask with negative infinity to the global padding mask with
  the finite F32 minimum. That distinguishes blocked keys from each
  other. Both upstream backends failed the score and token gates at
  widths 96 and 130. At width 96 two of five winners changed. Keep the
  [checkpoint mask semantics](#what-went-wrong) for this case.

### Direct encoder comparison

The adapter and DocBERT each exported document lengths and embeddings.
The independent tokenizer supplied query lengths. Comparing the Rust
outputs directly at F32 preserved all twenty winners
on each backend. The minimum valid-row cosine was above 0.9999999998.
These are maximum absolute score differences between the two Rust
implementations, with prompts aligned for ColBERT-Zero.

| Checkpoint                | [CPU](benchmarks/cuda/direct-cpu.jsonl) | [CUDA](benchmarks/cuda/direct-cuda-f32.jsonl) |
| ------------------------- | --------------------------------------: | --------------------------------------------: |
| GTE-ModernColBERT-v1      |                                 3.81e-6 |                                       1.43e-6 |
| ColBERT-Zero              |                                 2.86e-6 |                                       1.91e-6 |
| colbertv2.0               |                                 4.77e-6 |                                       2.38e-6 |
| answerai-colbert-small-v1 |                                 7.63e-6 |                                       5.72e-6 |

Run the adapter with its own CUDA 12.9 libraries and DocBERT with CUDA
13.2. If both toolkits are on one machine, set `original` to a wrapper
that sets its library path and forwards all arguments to the adapter.
Use the respective model's oracle, or the full SciFact directory below.

```bash
for mode in cpu cuda-f32; do
  UPSTREAM_WITH_PROMPTS=1 python scripts/check-encoder-reference.py "$snapshot" "$oracle" \
    check "$bin/encoder_reference" "$mode" --min-cos .9999 --max-score-delta .0001 \
    --reference-binary "$original"
done
```

### Full-corpus test on SciFact

Use [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) with
the [BEIR archive](https://github.com/beir-cellar/beir/wiki/Datasets-available)
and the GTE snapshot above. The harness checks the archive SHA-256
`536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`.
It joins the title and body with a space, truncates to the model limit
and sorts by token length then document ID. Each input group has up to
16 items. The Rust example encodes up to four at once. Short groups
exercise both sides of the local attention boundary.

For both encoders the same CPU PyTorch F32 scorer compares all 300 test
queries with all 5,183 documents (1,554,900 scores, 6,456 query tokens,
1,330,645 document tokens). It removes padding, uses token dot products,
takes a maximum per document for each query token and sums them. Exact
ties keep corpus order. Recall and nDCG use binary test judgments.
Overlap is the mean fraction of the reference top ten present in the
candidate top ten, regardless of order. This isolates encoder error.
The test excludes chunking, BF16 storage, pooling, PLAID and hybrid search.

| CUDA encoder                                                  | Minimum token cosine | 99th percentile absolute score error | Maximum error | Top hit changes | Overlap |  nDCG@10 | Recall@100 |
| ------------------------------------------------------------- | -------------------: | -----------------------------------: | ------------: | --------------: | ------: | -------: | ---------: |
| Eager CPU PyTorch reference                                   |                    1 |                                    0 |             0 |               0 |    100% | 0.764225 |   0.963333 |
| [Previous F32](benchmarks/cuda/scifact-before-f32.json)       |             0.836184 |                             0.025715 |      0.150484 |               0 |  99.07% | 0.764586 |   0.960000 |
| [Previous BF16](benchmarks/cuda/scifact-before-bf16.json)     |             0.836690 |                             0.061659 |      0.183456 |               3 |  97.83% | 0.765079 |   0.963333 |
| [Corrected F32](benchmarks/cuda/scifact-corrected-f32.json)   |          0.999999987 |                           0.00000573 |    0.00001908 |               0 |    100% | 0.764225 |   0.963333 |
| [Corrected BF16](benchmarks/cuda/scifact-corrected-bf16.json) |             0.847933 |                             0.056534 |      0.107264 |               3 |  98.57% | 0.764865 |   0.963333 |
| [Corrected F16](benchmarks/cuda/scifact-corrected-f16.json)   |             0.967086 |                             0.006796 |      0.026940 |               2 |  99.83% | 0.765407 |   0.963333 |

The [original pylate-rs CUDA F32](benchmarks/cuda/scifact-upstream-f32.json)
passed the same test with a minimum cosine of 0.999999977, maximum score
error of 1.72e-5, zero top-1 changes and 100% top-ten set overlap.

The [direct CUDA F32 comparison](benchmarks/cuda/scifact-direct-f32.json)
between pylate-rs and DocBERT reproduced the respective embedding hashes
from the separate PyTorch checks. Across 1,554,900 query-document scores
the mean absolute difference was 1.18e-6, p99 was 5.72e-6 and the maximum
was 1.91e-5. All 300 first hits and top-ten sets agreed. Scores differ
at the bit level. The stricter exact-output requirement below applies to
an optimization of the same implementation.

The previous encoder uses `93ebc3ac47b1`. The corrected encoder includes
`705199b60fd8`. All runs had Recall@10 of 0.881222. Among DocBERT runs,
only corrected F32 passed the reference gate. The three changed BF16 queries (275, 587, 775)
each had a reference margin under 0.001 between the two winners. The same
holds for both F16 changes (324, 775). Similar relevance metrics can hide
substantial individual errors. This single corpus does not establish a
quality gain for either half precision. Use `DOCBERT_EMBEDDING_DTYPE=f32`
on both the indexer and MCP server for the closest reference match.
The existing ModernBERT CUDA default remains BF16. For speed changes require
**identical output at a fixed precision**, even when recall is unchanged.

Use the Python environment and release example above. Save the dataset and
oracle outside the repository. Allow several GiB of disk and host RAM.
Each comparison prints JSON before exiting nonzero on a failed numerical
or top-hit gate. Keep that output, including failed controls.

```bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
curl -fL https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip \
  -o "$work/scifact.zip"
ref=(python scripts/check-encoder-reference.py "$snapshot" "$work/scifact")
"${ref[@]}" generate --scifact "$work/scifact.zip"
"${ref[@]}" check "$bin/encoder_reference" cuda-f32 --min-cos .9999 --max-score-delta .0001
"${ref[@]}" check "$bin/encoder_reference" cuda-f32 --min-cos .9999 --reference-binary "$original"
# Both of these are diagnostic failures against eager F32 on this corpus.
"${ref[@]}" check "$bin/encoder_reference" cuda-bf16 --min-cos .99 --max-score-delta .025
"${ref[@]}" check "$bin/encoder_reference" cuda-f16 --min-cos .99 --max-score-delta .025
```

### Repeat the encoder test on the release candidate

I ran the [nine comparisons](benchmarks/release/checks/encoder.json)
again at `b4d6c3e84a72` after the performance changes. Each used the
same CPU oracle. For each precision, all three library configurations
matched the corresponding corrected embeddings in the table above.
The digest covers the valid lengths and all output tensor bytes in
batch order, including padding. All reported errors, rankings and
changed winners also matched the corrected reports.

| CUDA toolkit | cuBLASLt | F32 winners changed | BF16 winners changed | F16 winners changed |
| ------------ | -------: | ------------------: | -------------------: | ------------------: |
| 13.2         |   130401 |               0/300 |                3/300 |               2/300 |
| 13.2         |   130403 |               0/300 |                3/300 |               2/300 |
| 12.9         |   120901 |               0/300 |                3/300 |               2/300 |

For 13.2 I used one release executable twice, selecting the Nix
libraries first in `LD_LIBRARY_PATH` for 130403. For 12.9 I rebuilt
with the second toolkit and its own FlashAttention objects. Reuse
the SciFact oracle above. In each environment check the loaded
library before running the three comparisons. The same strict limits
apply to all three. Only F32 passes on this fixture.

```bash
set -e
lt=$(python -c 'import ctypes as c; print(c.CDLL("libcublasLt.so").cublasLtGetVersion())')
echo "cuBLASLt $lt"
for dtype in f32 bf16 f16; do
  file="$work/check-$lt-$dtype.json"
  result=0
  "${ref[@]}" check "$bin/encoder_reference" "cuda-$dtype" \
    --min-cos .9999 --max-score-delta .0001 > "$file" || result=$?
  jq -es 'length == 2 and .[0].pairs == 1554900 and
    (.[0] | del(.reference_embedding_sha256)) == .[1]' \
    "$file" "docs/benchmarks/cuda/scifact-corrected-$dtype.json"
  if [[ $dtype == f32 ]]; then
    test "$result" = 0
  else
    test "$result" = 1
  fi
done
```

## ModernBERT attention

**Existing indexes** — Run `docbert rebuild --refresh-embeddings` once
with every affected collection root available. Check warnings for files
that could not be read. A plain rebuild can hit the embedding cache.
`reindex` trains PLAID from the existing rows. The MCP test replaces
a valid row with zeros in a temporary collection, confirms a normal
rebuild keeps the zeros, forces a refresh, and checks that the vector
and search results are restored. No existing user store was modified.

### What went wrong

- The [Transformers 4.48.2 local mask](https://github.com/huggingface/transformers/blob/v4.48.2/src/transformers/models/modernbert/modeling_modernbert.py#L1024-L1038)
  and [pylate-rs](https://github.com/lightonai/pylate-rs/blob/7033ed6d95ff5a44db1716ac05e7b98645d08f3c/src/modernbert.rs#L385-L397)
  allow `abs(q - k) <= local_attention / 2`. For 128, a middle token
  can see 129 keys. An **edge** token can see only 65. The previous
  FlashAttention path incorrectly allowed every key up to width 129.
  The relevant width is the maximum in the actual batch. Change
  `d4a60426bb82` supplies radius 64 starting at width 66 for uniform,
  packed and query paths. Global layers still see all valid keys.
- With query expansion and short valid prefixes, a local query row can
  be far from the last valid key. FlashAttention aligns unequal query
  and key lengths at the end. For these long local queries, use an
  explicit mask in the original positions. Combine local and padding
  constraints with a minimum. Every blocked entry gets the same finite
  minimum for the dtype, even in a fully masked row.
- An explicit F32 request still performed attention in F16. Once the
  mask was fixed, two random-ID runs missed the 0.999 cosine gate.
  In a separate control, round Q, K and V after rotation and the
  attention result before projection to F16 and back, keeping eager F32
  matmuls and masks. Minimum cosine fell to 0.996934 (packed 96) and
  0.998286 (expanded query). Change `46c306dfb34a` keeps F32 eager.
  It can cost more time and memory. BF16 remains the default on CUDA
  ModernBERT. The other tested encoders default to F32.
- Check layer and checkpoint semantics before comparing kernels.
  [Only encoder layer zero omits attention normalization](https://github.com/huggingface/transformers/blob/v4.48.2/src/transformers/models/modernbert/modeling_modernbert.py#L537-L545).
  A failed lookup used to silently disable normalization at later
  layers. Change `b8ff66f6416c` requires those weights, prefers
  `norm_eps` and rejects unsupported biases and activations. The
  residual fusion only accepts an `EncoderNorm` with a known zero
  bias. Validate prefix lengths, RoPE limits and cumulative signed
  offsets before packing.
- [Transformers scales QK after the rotary operations and computes
  softmax in F32](https://github.com/huggingface/transformers/blob/v4.48.2/src/transformers/models/modernbert/modeling_modernbert.py#L346-L368).
  The old loader folded the scale into learned Q weights, changing
  an identity weight to 0.35355338 at head width eight. Change
  `45df587e0451` passes the scale to FlashAttention and scales eager
  logits directly. With orthogonal keys of length four at head width 64
  the correct logits are 2 and 0. A test checks both probabilities on
  each CUDA path. The stock F32 and BF16 checkpoint reports were
  unchanged at the power-of-two scale of 1/8.
- The eager CUDA half softmax widens the sum after rounding each
  exponential. In a 257-way control, 82 BF16 probabilities differed.
  Compute the entire eager softmax in F32, then cast once. FlashAttention
  has a separate online reduction. The loader also rejects unsupported
  [RoPE scaling modes](https://github.com/huggingface/transformers/blob/v4.48.2/src/transformers/models/modernbert/modeling_modernbert.py#L245-L258)
  instead of ignoring the declared frequency policy.

### Controls and results

The [old random-ID paths](benchmarks/cuda/attention-before.json) fell
to 0.250093 at width 129 and 0.442970 at packed width 96. Compare
[mask fix and rounding control](benchmarks/cuda/attention-roundtrip.json),
[F32 after both fixes](benchmarks/cuda/attention-strict64.json) and
[BF16 diagnostics](benchmarks/cuda/attention-half.json). The 22 F32
cases against CPU eager reached a minimum of 0.999999989. The BF16
FlashAttention vs BF16 eager minimum was 0.590626 for long uniform
random IDs. After [correcting the eager softmax](benchmarks/cuda/attention-eager-softmax.json),
the minimum was **0.435157** on a ragged batch crossing the local
window. The F32 threshold does not hold in that comparison.
Accumulated low-precision error is a risk even when every tested fused
primitive agrees with its immediate reference.

To isolate the discrepancy, replay that exact ragged batch at all
22 layers. Feed each pair the same normalized BF16 activations. Use
unpaired RoPE, an independently constructed rectangular mask and F32
QK, softmax and value reduction as the reference. Read the FlashAttention
context through an identity output matrix, then advance the model once
through the learned output projection. Across 1,072 valid positions per
layer, [the lowest context cosine](benchmarks/cuda/attention-layers.txt)
was 0.999997501 and the largest layer relative L2 error was 0.001828.
The thresholds are 0.999 and 0.01. Good one-layer agreement does not
guarantee that independent low-precision trajectories stay close.

A separate analytic test probes the **actual CUDA kernels** with zero
queries and keys, identity value and output projections, position
markers and large sentinel values in the padding. Uniform attention
gives a known fraction at every output channel. The test checks widths
1, 48, 64, 65, 66, 96, 128, 129, 130, 300 and 519 in BF16 and F16.
It allows 0.5% relative error on nonzero fractions and requires exact
zero on excluded channels. Restoring the old cutoff in a scratch build
failed both the CPU mask check and the GPU test at width 66. The latter
returned 0.0302734 where the correct result was 0.0307692.

| Model                | Old F32 minimum cosine | Corrected F32 minimum | Old BF16 minimum | Corrected BF16 minimum | BF16 max score error |
| -------------------- | ---------------------: | --------------------: | ---------------: | ---------------------: | -------------------: |
| GTE-ModernColBERT-v1 |               0.913585 |         >0.9999999999 |         0.913388 |               0.993974 |             0.014565 |
| ColBERT-Zero         |               0.964199 |         >0.9999999999 |         0.963608 |               0.999738 |             0.019957 |
| LateOn               |               0.980077 |         >0.9999999999 |         0.980026 |               0.999924 |             0.008226 |

Rows compare the public encoder with PyTorch F32. The score matrix
uses the mixed documents. The minimum also includes single-width and
ragged probes. Across all five stock checkpoints, F32 changed 0 of 25
top hits and had maximum score error 1.145e-5. The three BF16 runs
changed 0 of 15. Their old versions also passed top-1, despite the
mask defect. Read [before F32](benchmarks/cuda/reference-before-f32.jsonl),
[before BF16](benchmarks/cuda/reference-before-bf16.jsonl),
[window only F32](benchmarks/cuda/reference-window-f32.jsonl),
[window BF16](benchmarks/cuda/reference-window-bf16.jsonl) and
[strict F32](benchmarks/cuda/reference-strict-f32.jsonl).
The [F16 probes](benchmarks/cuda/reference-strict-f16.jsonl) were
finite on these texts, with maximum score error 0.003214. The old
overflow report did not reproduce here. F16 remains experimental.
The 12.9 and 13.2 runs produced identical per-batch JSON for all three
precisions on the stock ModernBERT cases before the scaling correction.
After the correction the [13.2 F16 errors](benchmarks/cuda/reference-scaled-f16.jsonl)
changed, with a maximum of 0.001802. F32 and BF16 stock summaries
remained identical. The longer expansion probes below changed in BF16.

The checkpoint runs exercise the **library** prompt settings.
`docbert-core` explicitly clears the query prompt, which affects
ColBERT-Zero. A stdio test independently indexes five documents
through the application and repeats the bread query around an
astronomy query. The packaged CPU and CUDA servers returned the
expected documents and identical repeated responses on each backend.

```bash
python scripts/check-encoder-reference.py "$snapshot" "$work" \
  check "$bin/encoder_reference" cuda-f32 --min-cos 0.9999
# Diagnostic limits calibrated on the three stock ModernBERT fixtures.
python scripts/check-encoder-reference.py "$snapshot" "$work" \
  check "$bin/encoder_reference" cuda-bf16 --min-cos 0.99 --max-score-delta 0.025
"$bin/attention_parity" --model "$gte" --dtype f32
"$bin/attention_parity" --model "$gte" --dtype bf16
DOCBERT_MODEL="$gte" cargo test --release -p docbert --features cuda \
  --test mcp_stdio -- --include-ignored --test-threads=1
```

The default score limit is 1e-4. The driver fails on any top-1 change.
As a negative control, using that F32 limit on GTE BF16 failed even
with a passing 0.99 cosine threshold. To stress expansion separately,
copy the GTE snapshot to two new directories. In each copy's
`config_sentence_transformers.json`, set `do_query_expansion` to true,
`attend_to_expansion_tokens` to false and `query_length` to 96 or 130.
Generate fresh oracles. The original F32 maximum score error was 1.1063
at 96 and the 130 case returned an error. Both now stay below 2.29e-5.
The expanded BF16 cases reached 0.17995 and 0.24047 with the first
window fix. With [corrected eager softmax](benchmarks/cuda/reference-expanded-bf16.jsonl),
the errors were 0.16898 and 0.29469. Both runs fail the stock BF16
score limit. They are stress configurations, outside the measured
stock workload.

## CUDA arithmetic against the originals

The reference for fusion is the unfused sequence in the **same** Candle
version, layout and dtype. Comparing two independently rounded 22-layer
trunks cannot isolate a changed operation. Compare outputs as bits and
assert the expected dispatch count to catch an accidental fallback. The
source locations below are relative to the Cargo registry sources in the
lockfile.

| Kernel                                      | Original computation                                                                                 | What the comparison covers                                                                                                                                                                                                                                                                                           |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `geglu.cu`                                  | `candle-kernels-0.11.1/src/unary.cu` GELU and `cuda_utils.cuh` BF16 `normcdfg`, followed by multiply | Round the normal CDF, GELU product and gate product separately. Keep signed zero. Scalar and paired loads cover all 65,280 finite BF16 patterns in shifted sweeps, special values, tails, odd offsets, strides, fallbacks and 4,133 × 1,152 model outputs. Reject a missing or unequal half before chunking.         |
| `rope_pair.cu`                              | `candle-nn-0.11.1/src/rotary_emb.rs` and `candle-kernels-0.11.1/src/reduce.cu` at `rope_thd`         | Rotate the two halves of each head. Round each BF16 product, then the subtraction or addition. Test Q and K separately, multiple batches, gathered tables, nonzero offsets, special values and the unaligned or unsupported fallback. Positions and angles are computed in F32 before casting sine and cosine.       |
| `residual_norm.cu`                          | Candle BF16 addition then `candle-nn` LayerNorm with a zero bias and `reduce.cu` at `layernorm`      | Round the residual before reduction. Match F32 sums, squared sums, XOR shuffle order, epsilon, reciprocal square root and final multiply-add. Compare both outputs. Exercise widths 1–1,024 including 31, 32, 33, 768 and 1,023, offsets, cancellation, constant rows, three epsilons, extreme values and fallbacks. |
| `cutlass_geglu.cu`                          | Full fused Wi projection with Candle/cuBLAS, then the checked GeGLU                                  | Alias the two Wi weight halves, accumulate in F32, round **each** projection to BF16 before gating. Check alignment, device, dtype, dimensions, bias, rank, reduced precision and toolkit fallback. Raw differential tests bypass dispatch explicitly.                                                               |
| `scaled_softmax.cu`                         | Candle F32 affine with zero bias, broadcast addition, then `softmax_last_dim` in `reduce.cu`         | Match every output bit at all 512 supported key widths. Check fully masked rows, separate scaling and addition, the exact reduction tree and the reciprocal.                                                                                                                                                         |
| `assign.cu`                                 | Candle F32 GEMM, affine scale, center norm addition and first-minimum L2 assignment                  | Preserve the separate scale and add. Select the lowest column on an exact tie, including when tied columns are in different lanes. See the PLAID section below.                                                                                                                                                      |
| `codec/pack.cu`                             | Scalar codec and previous Candle bucket count and packing                                            | 1, 2, 4 and 8 bits. Test exact boundaries, adjacent floats, duplicate cutoffs, last-byte padding, signed zero, subnormals and candidate offsets. Check IDs and every byte.                                                                                                                                           |
| `decode.cu`                                 | Previous Candle U32 LUT gather, F32 centroid addition and L2 normalization                           | Compare every byte value including 255, all bit widths, 1 to 1,536 dimensions, odd views, repeated and reordered documents and invalid IDs.                                                                                                                                                                          |
| `maxsim.cu`                                 | `reduce_on_host` over the same unpadded F32 GEMM                                                     | Check ordered maxima and F32 sum at 14 widths from 1 to 511 query tokens, empty and malformed segments, cancellation, overflow, offsets and nonwinning non-finite values.                                                                                                                                            |
| [`embedding/pack.cu`](#transfer-to-the-cpu) | Candle dense F32 readback and CPU validation of both tensors                                         | Check all elements for nonfinites, copy only valid vectors and the strict upper triangle. Compare exact Ward inputs from an independent dense walk and the final stores.                                                                                                                                             |

Five of the six local dual-GEMM headers match NVIDIA's
[example 45 at the pinned revision](https://github.com/NVIDIA/cutlass/tree/7d49e6c7e2f8896c47f586706e67e1fb215529dc/examples/45_dual_gemm).
The change in `threadblock/dual_epilogue.h` skips unused C loads when
neither projection needs a source. Both projections use `ScaleType::Nothing`.
The Rust wrapper checks the tensor layout and maintains device pointer
guards on Candle's stream. Only aligned contiguous rank-two BF16 inputs
with width 768, weight shape 2,304 × 768 and 2,048–16,384 rows can use
this path. The production guard also requires an RTX 3080 Ti, SM 86,
cuBLASLt 120901, 130401 or 130403, no learned bias and no
reduced-precision accumulation.

The isolated synthetic CUTLASS comparison used 25 row counts, three
weight matrices and both signs, totaling 150 projections and 721,370,880
outputs **per toolkit**. Both toolkits differed in 115 outputs at 31 rows
and nowhere else in this sweep. That shape stays on Candle. The first
tests checked 12.9 dispatch and 13.2 fallback. The 13.2 runs below
also check actual dispatch after widening the library guard.
A stale test had assumed that CPU BF16 matmul always returns an error.
It now checks the actual projection instead.

Compute Sanitizer 13.2 reported zero errors for memcheck, initcheck and
synccheck and zero hazards for racecheck on the isolated GeGLU, rotary
and residual tests, and on the 12.9 and 13.2 dual dispatch and fallback tests.
The initial 13.5 sanitizer failed to initialize its descriptor database
against the 12.9 binary. Only completed instrumented runs count. These
checks cover the tested launches, not every possible input or device.

```bash
cargo test --locked --release -p docbert-pylate --features cuda --lib -- \
  --ignored --test-threads=1 --skip measure_dual_geglu_document_batches \
  --skip every_eligible_dual --nocapture
# Set tests to the executable printed by cargo test --no-run.
for tool in memcheck initcheck synccheck racecheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 99 "$tests" \
    --ignored --test-threads=1 geglu_cuda:: rope_cuda:: residual_norm_cuda::
done
```

### Whole pipeline without the custom kernels

The [diagnostic patch](benchmarks/cuda/unfused.patch) targets
`b4d6c3e84a72`. Apply it in a disposable tree. It disables all nine
DocBERT CUDA translation units in that executable, including both the
centroid and document reductions in `maxsim.cu`. This test predates
`embedding/pack.cu`, the tenth file. The [subsequent comparison](#transfer-to-the-cpu)
uses these archived digests as an additional reference. The release
and reference use the same precision, corrected attention windows,
FlashAttention eligibility, pooling, storage format and search policy.

- The encoder copies contiguous Q, K and V tensors and runs separate
  Candle operations for rotary embedding, residual addition and
  normalization, GeGLU, scaling, masking and softmax.
- PLAID uses Candle for GEMM, distance arithmetic and packing. Rust
  checks finite distances and scans left to right for the first
  minimum. This avoids relying on a library's tie convention.
- The decoder widens bytes to U32 before looking up residuals with
  Candle. Both search paths keep the F32 dot products on the device.
  Rust reduces the centroid interactions and the document scores on
  the host, including the cached case.

The [reproduction steps](benchmarks/release/README.md#disable-the-custom-kernels)
check the executable, compare fresh stored vectors and codebooks, then
isolate query processing on one index. This is a differential test
against the original operations at fixed precision. It shares Candle,
cuBLAS, the model loader and the attention policy with the candidate.
Use the [independent encoder](#independent-encoder-reference) and
[CPU scorer](benchmarks/release/README.md#check-the-rankings-and-the-stored-scores)
to test the shared computations separately.

I checked all 13 PTX entry points and the dual projection wrapper in
both executables. All were present in the candidate and absent in the
control. With both BF16 and F32 encoding, the control built the same
SciFact index as the candidate at that precision. All 9,000 stored
embeddings, 5,183 document manifests and 9,000 ownership records
matched. Each pair of 29,481,468-byte PLAID files matched byte for
byte. The [recorded hashes](benchmarks/release/checks/unfused.json)
cover the full file and each logical table in cursor order.

I then ran both executables on the same candidate index. They scored
all 9,000 chunks for each of the 300 SciFact queries. Every returned
score, rank, snippet and metadata field agreed across all four alternating
pairs per precision. The table reports the medians of the four
process percentiles and the median paired p50 ratio.

| Encoder                                                 | Tool     |  Warm p50 ms |  Warm p95 ms | Paired speedup | Wins |
| ------------------------------------------------------- | -------- | -----------: | -----------: | -------------: | ---: |
| [BF16](benchmarks/release/scifact-bf16-unfused.json.gz) | Semantic | 19.84 → 3.96 | 31.25 → 4.62 |          4.98× |  4/4 |
| BF16                                                    | Hybrid   | 20.28 → 4.36 | 31.76 → 7.17 |          4.65× |  4/4 |
| [F32](benchmarks/release/scifact-f32-unfused.json.gz)   | Semantic | 23.76 → 6.23 | 40.98 → 7.50 |          3.76× |  4/4 |
| F32                                                     | Hybrid   | 27.70 → 6.38 | 48.25 → 7.75 |          4.34× |  4/4 |

This measures the cost of disabling the custom paths together,
including more transfers to the host. The historical package already
used some custom kernels. Timing varied more for F32. Median semantic
latency per process ranged from 20.90 to 33.46 ms in the diagnostic
build and 5.93 to 7.06 ms in the candidate.

I also compared the shortlist on the same prepared data. The
diagnostic package matched the candidate's full semantic and hybrid
response digests for all 300 SciFact queries at each precision and
all 1,000 SciDocs queries in BF16. These single replays check the
alternate search path separately from the timing pairs.

### F32 scaled and masked softmax

In `b4d6c3e84a72`, one warp keeps a row of attention scores in registers
through scaling, mask addition and normalization. The oracle is the
**corrected** eager path. Round the scaled QK result with a zero addend,
then round again when adding the mask. Use the same per-lane columns
and XOR reductions for the maximum and the sum. Keep `expf` and round
the double reciprocal to F32 before the final multiply. This preserves
the finite minimum used for blocked positions, including an entire
blocked row in query expansion.

Only contiguous CUDA F32 scores `[B,H,Q,K]` with a same-device contiguous
F32 mask `[B,1,Q,K]`, 1–512 keys and 1–2,147,483,647 score elements
qualify. Select 2, 4, 8 or 16 slots per lane. Keep Candle for other
layouts and longer inputs, including the 519-key ColBERT-Zero case.

[Checks and output digests](benchmarks/cuda/eager-checks.txt) cover
45 rows at each key width, with scales 1/8 and 1/√80. All 11,819,520
output values matched bit for bit. Inputs include subnormals, signed
zero, offset views bounded by NaNs, partial blocks, fully blocked
and partly blocked rows. Test the fallback separately. All 22 GTE
layers dispatched for documents and for queries. GTE, LateOn,
ColBERT-Zero and both expansion stress tests preserved F32 exports,
including padding and lengths. The full SciFact F32 export kept its
[reference digest](#full-corpus-test-on-scifact). See the
[paired timings](strata.md#fuse-eager-f32-attention-operations).

Run the ignored tests above with the GTE snapshot cached. To isolate
the synthetic and fallback tests under Compute Sanitizer, use the
same release test executable.

```bash
for tool in memcheck initcheck synccheck racecheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 99 "$tests" \
    --ignored --test-threads=1 softmax_cuda::tests::every_width \
    softmax_cuda::tests::keeps_the_general_path
done
```

All four tools completed with zero reported errors or hazards.

### Dual GEMM coverage and exclusion tests

[Raw counters and row lists](benchmarks/cuda/dual-comparisons.txt) come
from the same card with cuBLASLt 120901 (CUDA 12.9), 130401 (CUDA
13.2) and the Nix CUDA 13.2 libraries (130403). For the last check,
load the release test binary built with 13.2 against the merged Nix
CUDA library path first in `LD_LIBRARY_PATH`. Confirm `DUAL_DEVICE`
before using the result. Each runtime has separate dispatch counters.
The raw shapes, counts and differences matched across the three runs
and appear once in the file.

- Feed real GTE activations to the two projections at every layer.
  Vary repeated texts and batch sizes, then construct exact boundaries
  from document prefixes. Of 8,311,438,080 checked BF16 outputs
  over 2,332 layer calls and 104 distinct row counts, all 6,987,720,960
  outputs in 1,034 eligible calls matched. Forcing the operation on
  smaller shapes differed in 154 layers at 25, 43, 100, 115, 363,
  654 and 684 rows. At 684 alone, 6,781,929 values differed. Keep
  those shapes excluded.
- In a separate check (`78ebe24f78e3`), hold a deterministic stream of
  BF16 weights and inputs fixed and compare **every** row count from
  2,048 through 16,384 inclusive. All 14,337 shapes passed, totaling
  152,213,520,384 outputs per library. This exhausts the row interval
  for that stream. It does not exhaust possible weights or inputs.
- With normal dispatch on 120901, two document workloads took the
  optimized path 44 and 22 times. The short queries took it zero
  times. The original guards on 130401 and 130403 took it zero times
  for both documents and queries. Both batch sizes produced identical
  document and query bits with the optimization forced off.

[CUDA 12.9 timing samples](benchmarks/cuda/dual-120901.txt) compare
Candle and the guarded path on 64 GTE documents capped at 180 tokens.
Each run warms up three pairs then alternates 40 pairs with stream
synchronization and checks every output. At batch 16 the median time
reductions were 3.30% and 2.19% (38 and 31 wins). At batch 64 they
were 2.53% and 2.42% (34 and 33 wins). These timings include encoding
and exclude model loading, storage and PLAID. Do not infer performance
on a different toolkit from bit agreement alone.

### Verify the CUDA 13.2 library guard

At `31b17c2db4c4`, the default Nix library and the standalone 13.2
library also qualify on this card. The [130401 log](benchmarks/cuda/dual-130401.txt)
and [130403 log](benchmarks/cuda/dual-130403.txt) include counters, boundary
cases, a second full row sweep and all timing pairs. On **each** library
document batches 16 and 64 made 44 and 22 fused calls. Queries made
zero. Comparison with the bypass path found zero differences across
1,867,776 document values and 40,960 query values at each batch size.
Forcing the operation below the guard still failed at seven row counts.

Each of two sessions used the same 40-pair protocol twice per batch
size. The first session showed substantial interference. Seven of eight
medians improved and one batch-64 run took 0.78% longer. The second
session showed reductions of 1.94–3.79% in all eight medians. Separate
processes ran the full example binaries in 12 AB/BA pairs per workload.
Use the [timing commands](#timing-and-exact-comparisons) and the arguments
in each report. The tables below use the second session. Both sessions
are included in the files. A uses the previous 12.9-only guard and B
uses the new guard. All timed tensors and serialized outputs matched.

| cuBLASLt                                   | Workload                |   A ms |   B ms | Paired A/B |  Wins |
| ------------------------------------------ | ----------------------- | -----: | -----: | ---------: | ----: |
| [130401](benchmarks/cuda/dual-130401.json) | 128 documents, batch 16 | 124.74 | 121.04 |     1.035× | 11/12 |
| 130401                                     | 128 documents, batch 64 | 114.74 | 111.24 |     1.040× | 12/12 |
| 130401                                     | Same build, batch 64    | 110.18 | 111.40 |     0.993× |  3/12 |
| 130401                                     | Singleton query p50     |   2.06 |   2.08 |     0.997× |  6/12 |
| 130401                                     | 128-document index      | 343.70 | 341.34 |     1.000× |  6/12 |
| [130403](benchmarks/cuda/dual-130403.json) | 128 documents, batch 16 | 124.21 | 121.35 |     1.026× | 10/12 |
| 130403                                     | 128 documents, batch 64 | 117.19 | 112.23 |     1.038× | 11/12 |
| 130403                                     | Same build, batch 64    | 110.64 | 110.05 |     1.006× |  7/12 |
| 130403                                     | Singleton query p50     |   2.17 |   2.14 |     1.009× |  8/12 |
| 130403                                     | 128-document index      | 354.29 | 401.09 |     0.968× |  4/12 |

The 128-document Nix run slowed down even in the unchanged PLAID stage
(0.954×, 1/12). Repeat with 512 documents, five samples per process and
`TMPDIR` on tmpfs to reduce storage effects. That comparison took
1,261.68 and 1,262.60 ms (0.998×, 5/12). The same binary against
itself took 1,288.19 and 1,288.13 ms (1.005×, 7/12). The encoder
gain did not translate to a repeatable reduction in index build time.

```bash
cargo test --locked --release -p docbert-pylate --features cuda --lib \
  every_eligible_dual -- --ignored --test-threads=1 --nocapture
# Only on a configuration where the dispatch guard is enabled.
cargo test --locked --release -p docbert-pylate --features cuda --lib \
  measure_dual_geglu_document_batches -- --ignored --test-threads=1 --nocapture
```

### Recheck on the build with query replay and packed transfers

The [release checks](benchmarks/cuda/embedding/checks/validation.json)
include another comparison at all 14,337 eligible row counts on
cuBLASLt 130403. I also repeated the
[alternating test](../crates/docbert-pylate/src/cutlass_geglu.rs)
after a competing workload stopped. This uses 64 synthetic documents,
a maximum length of 180 and three warmups per side. Each timed call
encodes all 64 documents. A and B select Candle and the guarded dual
projection in the same binary. The dispatch counters and every output
bit had to agree with the expected path and reference. All 160 pairs
passed. The [raw observations](benchmarks/cuda/embedding/checks/dual.json)
give 40 calls per arm and row, so p99 selects the same observation as
p100. Times are **p50 / p99 / p100 in ms**.

| Batch | Run |                   Candle |          Dual projection | Paired speedup |  Wins |
| ----: | --: | -----------------------: | -----------------------: | -------------: | ----: |
|    16 |   1 | 53.812 / 56.635 / 56.635 | 52.417 / 54.503 / 54.503 |         1.024× | 37/40 |
|    64 |   1 | 49.133 / 57.267 / 57.267 | 46.807 / 60.266 / 60.266 |         1.035× | 36/40 |
|    16 |   2 | 58.323 / 82.044 / 82.044 | 56.747 / 79.530 / 79.530 |         1.021× | 30/40 |
|    64 |   2 | 50.652 / 55.209 / 55.209 | 49.244 / 54.612 / 54.612 |         1.029× | 26/40 |

This is a regression check on an existing feature. Both sides of the
new indexing comparisons use the same projection policy.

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

The first CUDA 13.2 run passed 123 PLAID library tests, including
assignment, tie and scalar pipeline cases under memcheck. The new
packing, decoding and MaxSim tests also passed memcheck, racecheck,
initcheck and synccheck. Use filters `codec::cuda::`, `search::cuda::`,
`search::maxsim::` and `search::centroid::` on the PLAID test executable. Check that each
filter selected tests. See [measured changes](strata.md#carry-the-packed-representation-through-scoring)
for paired results and what the tests protect.

At `3f952b036e76` the library passed 141 CUDA tests and 127 CPU tests.
The eight decoder, MaxSim and centroid tests passed all four sanitizer
tools, with zero errors or hazards. The [indirect MaxSim path](strata.md#score-large-shortlists-by-centroid-id-on-cuda)
uses the host F32 dots. Tests compare the exact output bits for negative
scores, subnormals, cancellation, duplicate and nonconsecutive IDs,
pruned rows, uneven segments and 1 to 257 query tokens. Negative controls
include invalid offsets and IDs, masked nonfinite input and sum overflow.

### Why the SciFact index changed

The old and corrected BF16 builds under the default GTE name stored
identical records for 9,000 embeddings, 9,000 chunk ownership lists and
5,183 document manifests. They produced different `plaid.idx` files.
To isolate the reason, hold those embeddings, row order, sample seed,
packing code and GPU fixed. Compute the old Candle argmin and the
corrected first minimum on every batch. For each disagreement, inspect
the complete F32 row, require equal scores and verify the new ID is the
first minimum. Run once using each choice for the next iteration.

Both [traces](benchmarks/cuda/assignment-trace.txt) agreed on three
differences in 2,185,491 decisions across 28 calls. At Lloyd iteration
19, row 55,461 had equal minima at columns 29 and 250. Candle chose 250. The last two disagreements occurred during encoding. Changing
only this choice reproduced **both full index files byte for byte**.
The two fits differ at centers 7 and 29, two bucket cutoffs and all
four bucket weights. The resulting files differ at 29 centroid IDs and
5,044 residual bytes. Stored codes changed for 4,212 token rows in
3,176 chunks. The effect of a training tie can spread beyond its row.

To reproduce, use a scratch tree and either prepared portable BF16
fixture. The [comparison patch](benchmarks/cuda/assignment-control.patch)
and `REPLAY_OLD` switch are for this diagnostic only. The input contains
the 8-byte big-endian chunk key followed by the complete value, in LMDB
key order. Its SHA-256 is
`8b62bad4c76f11b305939ba22d549d5ed8cc92bfae536663cbd61606d9c3d0b3`.

```bash
# Run from the repository root with Python lmdb available.
tmp=$(mktemp -d)
git archive 1a4081e1e434 | tar -x -C "$tmp"
git -C "$tmp" apply "$PWD/docs/benchmarks/cuda/assignment-control.patch"
python - "$root/data/embeddings.db" "$tmp/pool.bin" <<'PY'
import lmdb, sys
with lmdb.open(sys.argv[1], subdir=False, readonly=True, create=False, max_dbs=16) as db:
    with db.begin(db=db.open_db(b"embeddings", create=False)) as txn, open(sys.argv[2], "wb") as out:
        for key, value in txn.cursor():
            out.write(key + value)
PY
(
  cd "$tmp"
  export CARGO_TARGET_DIR="$tmp/target"
  cargo build --release --locked --features cuda -p docbert-plaid --example fixed_pool
  play=target/release/examples/fixed_pool
  REPLAY_OLD=1 "$play" pool.bin old.idx > old.txt
  env -u REPLAY_OLD "$play" pool.bin fixed.idx > fixed.txt
  cmp old.txt fixed.txt
  sha256sum pool.bin old.idx fixed.idx
)
```

The historical index SHA-256 starts with `b625de21a547`. The corrected
one starts with `ca58db549b95`. Compare the entire hashes to the MCP
reports. The identical embeddings here do not rule out the encoder
errors reproduced above on other shapes.

### Why the SciDocs index changed

The larger BF16 test has 25,657 document manifests, 37,567 chunk
ownership lists and 37,567 embeddings. All keys and values matched
between builds. I repeated the same fixed-pool experiment on the
3,026,227 pooled token rows. Choosing the tie rule alone reproduced
both complete [SciDocs indexes](benchmarks/release/scidocs-bf16-shared.json.gz)
byte for byte.

At Lloyd iteration six, row 62,802 had equal minima at columns 11
and 74. The two choices changed the centers used in the next step.
The historical fit had another tie at iteration 17. The corrected fit
had no further training ties that changed the selected center.
Each run compared 4,401,335 assignments in 45 calls.

| Choice carried forward                                        | Different choices during training | During encoding | Final index SHA-256 prefix |
| ------------------------------------------------------------- | --------------------------------: | --------------: | -------------------------- |
| [Candle argmin](benchmarks/cuda/scidocs-assignment-old.txt)   |                                 2 |               6 | `8e61e1ddc570`             |
| [First minimum](benchmarks/cuda/scidocs-assignment-first.txt) |                                 1 |               4 | `0045a4c820d2`             |

The final indexes differ in 108 of 256 centers, all three cutoffs,
all four residual weights, 18,808 centroid IDs and 2,018,711 residual
bytes. In total, 898,959 token rows across 37,180 chunks changed at
least one code. This is why the historical comparison needs fresh
indexes and separate relevance measurements.

To reproduce, use the preceding commands with `root` set to the
prepared SciDocs directory. The input SHA-256 is
`f75b2e5561d35d04c9f79d8d18955ae7968acaf7d4c74a9b76dec20713bb1e7b`.
Replace `cmp old.txt fixed.txt` with a comparison of each trace
against its respective file above. The traces diverge after the
first training disagreement.

### Isolate training from search

I kept both original BF16 indexes and ran the new server against them.
It used the shortlist on each. For all **2,600** semantic and hybrid
calls, the complete responses matched the historical executable,
including order, scores, snippets and structured fields. The
[shortlist check](benchmarks/release/checks/shortlist.json) records the
hashes and the counts of unchanged database records.

I then changed just the index used by the candidate, keeping the
shortlist. The table counts queries whose answers changed. A different
first hit or set also counts as a different ordered top ten.

| Corpus  | Tool     | Queries | First hit | Top-ten set | Top-ten order | Recall higher / same / lower |
| ------- | -------- | ------: | --------: | ----------: | ------------: | ---------------------------: |
| SciFact | Semantic |     300 |         0 |           2 |            14 |                  0 / 300 / 0 |
| SciFact | Hybrid   |     300 |         0 |           7 |            19 |                  0 / 300 / 0 |
| SciDocs | Semantic |   1,000 |        37 |         253 |           613 |                  4 / 995 / 1 |
| SciDocs | Hybrid   |   1,000 |        13 |         152 |           424 |                  2 / 994 / 4 |

On these fixtures this isolates the numerical effect of training
from the [change in candidate coverage](release-results.md#what-the-shortlist-misses).
Keeping the original index is a diagnostic control. See the
[upgrade instructions](release-results.md#upgrade) for existing stores.

### A tie below the semantic top ten

The pre-audit F32 server failed the repeated-response check on
[SciFact query 1088](benchmarks/release/f32-stability.md). Two documents
had exactly the same semantic score (`0x418527d9` in F32). After
mapping chunks to owners the old server sorted on score alone.
Hash table order decided which document ranked 25th. Reciprocal rank
fusion uses 100 candidates from each list, so this changed the hybrid
top ten while the visible semantic results stayed the same.

Changing only the secondary sort key in the old server reproduced
both observed digests. The release candidate uses ascending numeric
document ID in both semantic sorts. Require repeatable scores **and**
ordered results through the MCP boundary even when the GPU outputs
are bit-identical.

### Failure handling at the index boundary

Changes `5a2ef145d621` and `8708d7478528` reject mismatched lengths and
non-finite results. The old pipeline would clip a nine-token report to a
one-token tensor. It could also pass NaN to clustering or silently drop a
query contribution. Check host data already copied for pooling, BF16
rounding on write, existing values on read, codec data, query tokens and
MaxSim scores. Invalid batches abort their LMDB transaction. Tests include
an overflowing finite dot product, NaN, both infinities, BF16 overflow
and rollback of a valid first row when the second fails. A finite query
can also overflow before the final scorer. Change `5a7e16aa4a8f` rejects
infinite and NaN centroid dots and overflow in either direction during
approximate ranking. Use F32 or BF16
for the tested ModernBERT models. F16 remains an experimental override.

### Where the shortlist loses relevant documents

Use `retrieval_speed` (`cdd671e4d9ff`) on the SciFact inputs above. This
second test applies the production model manager, document batches of 64,
submission batches of 128, Ward pooling, BF16 storage, k-means with 256
centers and two-bit residuals. Each of the 5,183 document texts is one
chunk. Each of the 300 queries is encoded separately, as in interactive
search. Replay starts with the flat F32 query embedding and persisted
index, including all 671,228 pooled rows. Keep the [fixture hashes](benchmarks/cuda/retrieval-fixtures.json)
when comparing builds. The row count and score bits depend on this
particular model, corpus order, pooling and precision.

The original [Stanford scorer](https://github.com/stanford-futuredata/ColBERT/blob/cc4f3dc91c0b45d2d08c251d9d95178285c65f1c/colbert/search/index_storage.py#L111-L161)
uses a masked pass, refinement with all centroid scores, then residual
scoring. It [scales the number of centers with the pool](https://github.com/stanford-futuredata/ColBERT/blob/cc4f3dc91c0b45d2d08c251d9d95178285c65f1c/colbert/indexing/collection_indexer.py#L103-L108)
and [normalizes centers](https://github.com/stanford-futuredata/ColBERT/blob/cc4f3dc91c0b45d2d08c251d9d95178285c65f1c/colbert/indexing/collection_indexer.py#L300-L314).
[fast-plaid](https://github.com/lightonai/fast-plaid/blob/df2be46ee930d066507a813208e4cfd1117eac74/rust/search/search.rs#L817-L907)
also scores candidates in stages. DocBERT uses fixed-size coarse training,
unnormalized cluster means and squared distance for assignment. It also
applies the threshold at probe time. The same search parameters need
independent evaluation on this index.

Compare [BF16](benchmarks/cuda/retrieval-bf16-metrics.json) and
[F32](benchmarks/cuda/retrieval-f32-metrics.json) encoder runs. Both
store the same **format**. Each exhaustive reference scores every
document on its own compressed index. This isolates the cost of
candidate selection from the [uncompressed test](#full-corpus-test-on-scifact).

| Requested PLAID hits        | Documents decoded per query | BF16 Recall@10 | F32 Recall@10 | BF16 / F32 changed winners |
| --------------------------- | --------------------------: | -------------: | ------------: | -------------------------: |
| All, no pruning             |                       5,183 |       0.872889 |      0.872222 |                      0 / 0 |
| 10, direct library call     |                          64 |       0.497444 |      0.469778 |                  140 / 139 |
| 80, MCP semantic candidates |                         256 |       0.659500 |      0.619722 |                    76 / 81 |
| 800, MCP hybrid candidates  |                       1,024 |       0.785556 |      0.789889 |                    33 / 30 |

The MCP rows describe the original shortlist for the default limit of
ten. Semantic retrieval overfetches eightfold with a floor of 64.
Hybrid asks for 100 per retriever before fusion and also overfetches
semantic candidates eightfold. These measurements cover the semantic
leg alone, before collection filtering, owner lookup, chunk collapse
or reciprocal rank fusion. They cannot predict the final hybrid ranking.

The [BF16 trace](benchmarks/cuda/retrieval-bf16-trace.json) and
[F32 trace](benchmarks/cuda/retrieval-f32-trace.json) independently
reconstruct both shortlists from saved bytes and check that all returned
hits survived. With 80 requested hits, probes reached an average of
5,182.96 and 5,183 documents respectively. All judged positives and
exhaustive winners survived probing. All 256 centers cleared the mask
for every query. The first pass kept 1,024 candidates and dropped the
winner for 33 BF16 queries and 30 F32 queries. Cutting to 256 dropped
another 43 and 51. **Every changed winner was absent before final
scoring.** Different candidate matrices can also change GEMM rounding.
For the 80-hit case the maximum shared score difference was 7.63e-6 in
both precisions. Require identical scores at a fixed workload.

```bash
cargo build --release --locked --features cuda -p docbert-core --example retrieval_speed
play="$bin/retrieval_speed"
for precision in bf16 f32; do
  dir="$work/fixture-pack-$precision"
  DOCBERT_EMBEDDING_DTYPE="$precision" "$play" prepare "$snapshot" "$work/scifact/inputs.json" "$dir"
  for k in 10 80 100 800 all; do
    "$play" replay "$dir/$k.json" "$dir" "$k"
  done
  python scripts/scifact.py "$work/scifact/workload.json" "$dir/all.json" "$dir/10.json" \
    "$dir/100.json" --semantic "$dir/80.json" --hybrid "$dir/800.json"
  python scripts/trace-plaid.py "$work/scifact/workload.json" "$dir" "$dir/all.json" \
    "$dir/10.json" "$dir/80.json" "$dir/800.json"
done
python scripts/bench-cuda.py retrieval "$before/retrieval_speed" "$after/retrieval_speed" \
  12 "$work/fixture-pack-bf16" 80
```

Prepare requires a new output directory. Keep the v3 index, query tensors
and input texts outside version control. Reuse exactly the same fixture
for all paired replays. Each replay warms five queries, then measures
300 individual searches including synchronization. The paired driver
compares every ID and F32 score bit in order. The [unchanged executable](benchmarks/cuda/replay-control.json)
at ten hits gave 0.998× for total time. See [measured ports](strata.md)
for changes evaluated against these baselines.

## Overlapping document batches

The [document encoder](../crates/docbert-pylate/src/document_stream.rs)
pairs adjacent length-sorted batches without changing which rows
belong to each matrix product. It keeps the first batch on the
calling thread. The second has an explicit stream on the same GPU
with its own Candle device, cuBLAS handle, masks and position caches.
[NVIDIA's CUDA 13.2 guidance on reproducibility](https://docs.nvidia.com/cuda/archive/13.2.0/cublas/index.html#results-reproducibility)
describes how concurrent streams can affect workspace selection and
recommends one handle per stream as one solution.

The second stream waits for the original weights before copying
them on device. That keeps the exact rounded weights, including the
projection, even if a checkpoint file changes after loading. After
the second batch, the first stream waits on the second before copying
the result. The second stream waits for the copy before its allocation
can be reused. We restore input order only after joining the batches.
An explicit caller stream stays in control. Single batches and an
unpaired last batch use the same batch encoder directly.

A test encoder uses an explicit stream as the reference and a separate
encoder exercises the automatic path. We check that a single document
does not create a second copy, that the pair count increases, and that
query replay survives document encoding. We inject a driver allocation
failure after both batches have been padded. The retry checks the
original mask lengths, since the already padded widths would otherwise
make the short documents attend to padding. The test compares every
F32 bit and length, including a held result after dropping the encoder.
An illegal address and a message containing “out of memory” both fail
the test for a recoverable CUDA allocation error.

The [benchmarks](benchmarks/cuda/automatic/README.md#document-encoding)
compare the document tensors and indexes at the same precision. The
[order tests](../crates/docbert-pylate/src/model.rs) require a completed
pair at each tested size. The separate CUTLASS reference tests use
an explicit stream so a thread-local switch to Candle applies to all
batches in the reference run.

We also tested the opposite startup order in a [mixed workload](benchmarks/cuda/automatic/checks/interleave.json).
The query recording was live before the first pair. We switched the
encoder between the main thread, a new OS thread and the Rayon pool.
Each run compared 2,384 documents and 25 queries to an explicit-stream
encoder. It completed 28 document pairs. Raising the document limit to
650 at batch 32 took the budget above 19,200 tokens and the pair count
stayed fixed on that input. The checks passed at one and six Rayon
threads, including the first query held until after model destruction.

### What happens with little free GPU memory

To make the memory checks reject optimizations without consuming
the rest of the GPU's memory, a [test patch](benchmarks/cuda/automatic/headroom.patch)
raises only three free-memory thresholds. This is a simulation.
The GPU still has room to run the regular kernels. We never force a
different scoring policy. The [results](benchmarks/cuda/automatic/checks/headroom.json)
include the following checks.

- The recorder declined the first query once per server. Both servers
  used the general encoder throughout. The SciFact server streamed
  every row for 610 calls. The SciDocs server used the shortlist for
  2,010 calls. Those counts include five warmups per tool. Neither
  prepared a cached index. Across the 2,600 judged calls the complete
  response hashes matched the regular package.
- A fresh SciFact build completed zero document pairs, compared with
  70 on the regular package. The packed transfers, LMDB records and
  complete PLAID file matched.

This test checks selection before allocation. The separate injected
allocation failure checks the retry during a document pair. The
[reproduction guide](benchmarks/cuda/automatic/reproduce.md#exercise-the-low-memory-paths)
keeps the simulated build out of the timing runs.

## Query replay and the transfer to Ward pooling

Two changes follow the original audit. The numerical reference for
both is the corrected CUDA pipeline with the same model, dtype and
matrix shapes. Agreement here does not erase the BF16 differences
from upstream F32 measured above.

### Query replay

The [query worker](../crates/docbert-pylate/src/query_graph.rs) records
a single-query BF16 forward pass on one thread. Its matching
[attention path](../crates/docbert-pylate/src/modernbert.rs) requires
the local window to cover the full 48 positions. Keys start at zero in
a singleton batch. Only the end of that prefix changes. A fixed upper
bound of 48 and an updated device offset let FlashAttention ignore the
right padding. Keeping the padding as valid keys would change attention.
The original prototype handled full-length queries separately. The
[automatic encoder](benchmarks/cuda/automatic/README.md) sets the key
end to 48 in the same graph. The fixed upper bound never changes the
number of keys that a token can attend to.

The release example retains the results from an entire pass before it
reads them. Compare lengths and every F32 bit on two consecutive passes
and against the eager encoder. Across 1,300 distinct judged inputs,
3,065,216 components matched. This catches stale IDs, stale key counts
and output buffers overwritten by the next replay.

I also ran the [original F32 checkpoint](#independent-encoder-reference)
on CPU one query at a time in sorted judgment order. The
[query comparison](benchmarks/cuda/embedding/reference.py) checks each
BF16 CUDA dump against the measured digest, then checks lengths, shape
and normalization against the independently tokenized input. The
[error distributions](benchmarks/cuda/embedding/checks/reference.json)
use F64 for the comparison. Cosine distance is one minus token cosine.
Smaller values indicate closer agreement.

| Corpus  | Error                 | Observations |        p50 |        p99 |       p100 |
| ------- | --------------------- | -----------: | ---------: | ---------: | ---------: |
| SciFact | Absolute component    |      826,368 | 0.00038473 | 0.00209259 | 0.03272439 |
| SciDocs | Absolute component    |    2,238,848 | 0.00040877 | 0.00183778 | 0.03066056 |
| SciFact | Token cosine distance |        6,456 | 0.00002221 | 0.00015614 | 0.00971098 |
| SciDocs | Token cosine distance |       17,491 | 0.00002478 | 0.00007443 | 0.00536475 |

These errors apply equally to eager CUDA and replay. All 23,947 query
tokens had cosine above 0.9902. This comparison covers queries only.
The [full-corpus experiment](#full-corpus-test-on-scifact) includes
documents and found three changed BF16 first hits relative to CPU F32.

The tests change text at the same length, vary lengths up to truncation,
use Unicode, issue requests from different threads and read retained
outputs after dropping the model. They also force capture failure and
worker disconnection. The latter must retry the same query eagerly and
leave replay disabled. The capture check requires at least 256 MiB
free before recording. Actual memory use depends on the driver and
allocator.

The [original live MCP check](benchmarks/cuda/embedding/checks/reload.json) kept
eight requests in flight. It used two indexes of the same byte length
with different rankings, removed the index and restored it. All 2,400
successful responses matched the corresponding eager, streamed
reference. The two calls while the index was absent failed as expected.
There were 2,392 graph launches and eight full-width bypasses. The
outstanding requests exercise worker handoff and shared model access.
They do not measure parallel encoder throughput. Repeating the check
with the [installed CUDA package](benchmarks/cuda/embedding/checks/reload-installed.json)
produced the same counts, hashes and errors.

The [automatic build check](benchmarks/cuda/automatic/checks/reload.json)
uses fresh MCP processes as references for each index. Those responses
must also match the saved streamed digests from the original experiment.
The live process must replay all 2,400 successful calls, including the
eight full-width queries. This catches stale cached rows even if two
indexes have the same size and modification time.

The [score checker](../scripts/check-mcp-scores.py) ran the earlier
CUDA build with replay off and the candidate with replay requested.
It compared the complete exports byte for byte, including metadata,
query vectors, shortlist IDs and scores for every chunk. All 68,561,778
bytes on SciFact and 750,981,585 bytes on SciDocs matched. Hashing the
lengths and F32 vector components also reproduced the public encoder's
dump for each corpus. The export has no graph counter. The encoder and
[installed MCP runs](benchmarks/cuda/embedding/README.md#answers-and-cache-policy)
checked actual dispatch separately.

The independent CPU scorer above checked all 40,267,000 scores from
these BF16 indexes.
For both [SciFact](benchmarks/cuda/embedding/checks/scifact-scores.json)
and [SciDocs](benchmarks/cuda/embedding/checks/scidocs-scores.json),
absolute error at p50 / p99 / p100 was 0 / 0.000003815 / 0.000019074.
All 1,300 exhaustive top tens matched in order. The shortlist preserves
its own rankings. On the 24,000 SciFact and 80,000 SciDocs scores shared
with exhaustive CUDA, absolute errors at p50 / p99 / p100 were
0 / 0.000001907 / 0.000007629 and 0 / 0 / 0.000007629 respectively.
Ranking agreement here covers scoring with the same query vectors.
It does not establish equivalence across model precisions.

### One cross-device F32 ranking difference

The strict CPU versus CUDA comparison **failed** on the full SciDocs
set. We kept the test and its threshold. Both servers used the same
F32-built index, the same shortlist policy and their own query encoders.
The [per-document records](benchmarks/cuda/automatic/checks/scidocs-f32.json.gz)
come from the package **before** the automatic replay change. F32
queries never use the BF16 graph.

| Tool     | Top tens with identical members | Identical order | Scores that differ | Absolute error p50 / p99 / p100 |
| -------- | ------------------------------: | --------------: | -----------------: | ------------------------------: |
| Semantic |                     1,000/1,000 |     1,000/1,000 |       6,222/10,000 |     9.54e-7 / 3.81e-6 / 1.53e-5 |
| Hybrid   |                     1,000/1,000 |       999/1,000 |           4/10,000 |                 0 / 0 / 1.80e-4 |

All four hybrid differences exceed `1e-4`. The three affected queries
had the same BM25 results on both devices. Hybrid search combines the
first 100 results of each retriever. A close pair outside the semantic
top ten can therefore change a displayed hybrid score. Each ranking
contributes `1 / (60 + rank)`. For query `503f81cc…`, one paper was
28th on BM25. Its semantic rank moved from 29 to 28, so its hybrid
score rose from 0.02259959 to 0.02272727. This swapped positions 5
and 6. The [summary](benchmarks/cuda/automatic/checks/scidocs-f32-summary.json)
lists every affected query and paper.

To isolate the cause, we exported the query vectors as F32 bits and
ran each through both scorers. The [probe](benchmarks/cuda/automatic/tie.rs)
requested 800 chunks, the same number as hybrid search. We checked the
best score for each of the first 100 semantic documents against MCP.
The [independent calculation](benchmarks/cuda/automatic/margins.py) also
ran the original PyTorch model on CPU, decoded the six winning chunks
from the compressed file and evaluated normalization and MaxSim in F64.

These are [signed score differences](benchmarks/cuda/automatic/checks/scidocs-f32-margins.json)
in millionths, in CPU rank order. Each column names the query encoder
and scorer. A negative value favors the second paper.

| Query       | Semantic ranks | CPU / CPU | CPU / CUDA | CUDA / CPU | CUDA / CUDA | PyTorch / F64 |
| ----------- | -------------: | --------: | ---------: | ---------: | ----------: | ------------: |
| `2d52f69d…` |          17–18 |         0 |          0 |     −1.907 |      −1.907 |        −1.012 |
| `43d54730…` |          14–15 |         0 |     +1.907 |     −3.815 |      −3.815 |        −8.604 |
| `503f81cc…` |          28–29 |    +0.954 |     −0.954 |          0 |      −1.907 |        −1.493 |

Both encoding and scoring can affect the last bits. The native CUDA
order agreed with the F64 calculation for all three pairs, with all
three sets of query vectors. Across the 36 F32 scores, absolute error
against F64 at p50 / p99 / p100 was 8.60e-7 / 5.99e-6 / 5.99e-6.
This targeted check explains the differences on these six documents.
It cannot establish which backend is generally closer to the reference.

### Transfer to the CPU

The [kernel](../crates/docbert-core/src/embedding/pack.cu) reads every
element of the original F32 tensors. The [host](../crates/docbert-core/src/embedding/cuda.rs)
checks shape, layout, offset ranges and lengths. For valid length
`n` and `0 ≤ i < j < n`, the dot product goes to position
`i × (2n − i − 1) / 2 + (j − i − 1)` after the valid token vectors.
This is the same order as the nested loops that supplied Ward.
The CUDA code copies bits. The CPU still performs the distance
subtraction and clamp in F32 before converting to F64 for linkage.

The tests compare the transfer and pooled result against a separate
row walk using asymmetric matrices, nonzero storage offsets, zero
lengths, signed zero, subnormals and shapes up to 513 by 257. Special
values outside the view must be ignored. Inside it, all 108 injections
of NaN, positive infinity or negative infinity were rejected, including
in padding, on the diagonal and below it. Invalid lengths are errors.
Non-contiguous input takes the dense path. If allocation of either
temporary buffer reports insufficient CUDA memory, the implementation
also falls back to the dense transfer.

On the [full datasets](benchmarks/cuda/embedding/README.md#transfer-volume),
the probe hashed every valid F32 vector and upper-triangle element in
the order passed to Ward. It compared the two layouts before clustering.
The [fresh index checks](benchmarks/cuda/embedding/README.md#fresh-indexing)
compared the stored records and the complete PLAID file after clustering.

[Compute Sanitizer 13.2](benchmarks/cuda/embedding/checks/sanitizer.txt)
reported no memory or initialization errors in the four query tests or
the three transfer tests. The transfer tests also passed racecheck
and synccheck with no reported hazards. The worker failure diagnostic
in the log comes from the deliberate disconnection test. These checks
cover the fixtures above on one GPU.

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
cargo build --locked --release -p docbert-core --features cuda --example index_speed
python scripts/bench-cuda.py index "$before/index_speed" "$after/index_speed" \
  12 --model "$snapshot" --docs 128 --batch-size 64 --repeats 3
```

The index driver uses a warm model and fresh databases. It times
encoding through pooling and LMDB writes, then PLAID training, encoding
and persistence. It reloads the index outside the timer and compares
all BF16 rows, serialized index bytes and the ordered IDs and score bits
of three queries. It excludes file discovery, parsing, chunking,
Tantivy, process startup and MCP transport.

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

### Verify the development timings without a GPU

The [development archive](benchmarks/cuda) contains 66 paired stage
reports, 16 paired MCP reports and two paired sync reports. They include
unchanged controls and unsuccessful experiments. Keep them separate
from the [21 release reports](benchmarks/release/README.md).

From the repository root, this check recomputes all 303 timing summaries
from the 836 pairs and verifies the recorded AB/BA order. Comparing
output bytes again requires running the binaries.

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from statistics import median

def verify(summary, pairs):
    if "median_speedup" not in summary:
        return sum(verify(child, [{s: p[s][k] for s in p} for p in pairs])
                   for k, child in summary.items())
    a, b = ([p[s] for p in pairs] for s in "ab")
    suffix = "_seconds" if "a_seconds" in summary else ""
    assert summary["a" + suffix] == median(a)
    assert summary["b" + suffix] == median(b)
    assert summary["median_speedup"] == median(x / y for x, y in zip(a, b))
    assert summary["wins"] == sum(x > y for x, y in zip(a, b))
    return 1

reports = pairs = metrics = 0
for path in Path("docs/benchmarks/cuda").glob("*.json"):
    report = json.loads(path.read_text())
    if "summary" not in report or "pairs" not in report:
        continue
    rows = report["pairs"]
    assert rows and len(rows) % 2 == 0
    assert all("".join(p) == ("ab", "ba")[i % 2] for i, p in enumerate(rows))
    reports += 1
    pairs += len(rows)
    metrics += verify(report["summary"], rows)
assert (reports, pairs, metrics) == (84, 836, 303)
print(reports, pairs, metrics)
PY
```
