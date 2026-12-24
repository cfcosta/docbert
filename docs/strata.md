# Strata techniques for DocBERT

The first pass used [Niko1221/Strata at dcdffb052c29](https://github.com/Niko1221/Strata/tree/dcdffb052c29d7268b7ada8e3e761ba32f438170)
on 2026-12-22. The [December 23 update](#changes-through-b931c3063458)
covers the next 165 commits. The review covers the model families advertised in the
[model list](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/README.md#models),
the build targets and matching source paths. The timings below are from
DocBERT on one RTX 3080 Ti. Strata's generative models were inspected
at source level. Their token rates would measure a different workload.

See the [release results](release-results.md) for installed package
comparisons and the latency and retrieval quality of the default
configuration. The stage comparisons below use their own baselines.
The [December 23 encoder experiments](benchmarks/cuda/encoder/README.md)
led to [two changes in the CUDA package](benchmarks/cuda/embedding/README.md).
We measured those changes separately on the same GPU.
The [December 24 measurements](benchmarks/cuda/automatic/README.md)
cover automatic query replay, overlapping document batches and the
fixed CUDA scoring policy. They include the cost of the first call
and a [follow-up on the slowest requests](benchmarks/cuda/automatic/README.md#where-the-slowest-calls-occurred).

## How to accept a change

1. Establish the arithmetic against the original model and scalar code.
   The [CUDA audit](cuda-audit.md) records the earlier errors, raw results,
   toolchains, model revisions, and the differences between BF16, F16 and
   F32. Fix errors before timing. Use corrected code as the baseline.
2. Keep the weights, masks, lengths, valid rows, arithmetic precision and
   reduction order fixed. Include awkward shapes, same-score ties,
   offsets and a negative control. Assert the intended dispatch ran.
   Check custom memory access with Compute Sanitizer.
3. Compare the entire output at the **same precision**. Match all lengths,
   embedding bits, packed bytes, ordered IDs and score bits. The Python
   runner rejects mismatches before reporting a speedup. Document
   measurements check every repetition and query measurements retain
   each timed singleton. Readback for comparison happens after the timer.
   PLAID checks every sample, including all hits in exhaustive search.
4. Alternate AB and BA across processes. Report the median of each side,
   the median of paired A/B ratios and the number of pairs won by B.
   Measure an unchanged executable against itself. The desktop is shared.
   An isolated small gain inside that variation is insufficient.
   Retain individual timings and report pooled p50, p99 and p100
   with the call count. Earlier stage reports that retained only
   process summaries cannot establish the slowest individual call.
5. Keep local kernels only when a repeatable gain survives the output
   checks. Record higher-level timing separately. A faster stage may move
   total runtime very little. Never multiply results from different tests.

See [timing commands](cuda-audit.md#timing-and-exact-comparisons) for
reproduction or [verify the paired summaries offline](cuda-audit.md#verify-the-development-timings-without-a-gpu).
The stage reports include the arguments, executable hashes, workload,
output digest and every process pair. Build both versions with the
same examples and run them serially.

## What transfers from each Strata model

I matched the catalog to the [GGUF dispatcher](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/program/generate.cpp#L4229-L4239),
the [build options](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/CMakeLists.txt#L97-L128),
the [additional engines](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/CMakeLists.txt#L1270-L1425)
and the CUDA implementations. A model name alone misses several paths.
Core CUDA requires a build switch. Ling, the split engine, Hy4, NemoChonk
and Glimmer have distinct switches. Inkling's target defaults on.
Qwen4 also has a [standalone build](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/q4lite/CMakeLists.txt).
This is a review of model execution, memory management and verification.
It covers CUDA and its CPU handoffs at this revision, without validating
the HIP, SYCL or Metal implementations. The tree includes experiments
and code that the standard installer never selects.

### Text engines

- **Qwen3.8-Flash-Next**. The [packs and variants](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/MODELS.md#qwen38-flash-next)
  include Coder, Swift 1.5, Gyro, Unsloth, NVFP4 and OrcaRouter.
  A [loop adapter](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/LOOPED_ADAPTER.md) can repeat core blocks.
  Follow the qwen4exp dispatch into [recurrent Gated DeltaNet](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/fused_gdn.cu),
  [sparse block selection](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/qsa_select.cu#L102-L196),
  [prompt attention](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/qsa_prompt_attn.cu),
  [packed KV](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/kv_q4.cu#L72-L178)
  and [routed experts](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/native_moe.cu).
  The useful patterns are to skip selection when all rows qualify,
  define ties at the selection boundary, read packed bytes directly
  and gather only the rows needed. We use these in PLAID. Making
  encoder attention sparse would remove context the model was trained
  to see. QSA's causal windows and special tail key have no role here.
- **Qwen3.6-35B-A3B and Ornith-1.5**. These [share the qwen35moe route](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/MODELS.md#ornith-15-35b-a3b).
  Its [driver](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/qwen35/q36_engine.cu#L1-L15)
  groups rows to read expert weights once, fuses recurrent updates,
  merges split attention with log-sum-exp, and captures decode graphs.
  The [batch path](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/qwen35/q36_engine.cu#L1648-L1670)
  needs different kernels from a single-token step. Reuse DocBERT's
  dense weights over batches and test singleton queries separately.
  Splitting a softmax changes the order of addition. Keep the eager
  reference for cases where accuracy matters more than throughput.
- **Qwen4-35B-A3B**. Compact, Balanced, Ultra and GGUF choices use the
  [Q4 engine](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/q4lite/q4_engine.cu#L137-L155).
  Its three-kernel expert chain can beat fusion at one row, so fusion
  is opt-in there. [Graph segments](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/q4lite/q4_engine.cu#L284-L308)
  retain pointers to per-slot state, with host embedding staging, graph
  buckets and special Blackwell paths. This argues for narrow dispatch
  and a direct comparison of fused GeGLU with the stock library on each
  measured device, library and shape. A faster large batch says little
  about a query.
- **Meta Muse-Glimmer 1.5 30B**. This is the closest dense text stack.
  Compare its [architecture switches](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/glimmer/glimmer_engine.cu#L1389-L1429),
  [quantized feed-forward paths](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/glimmer/glimmer_engine.cu#L3399-L3700)
  and [attention preparation](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/glimmer/glimmer_engine.cu#L3877-L3910).
  It mixes full and sliding causal attention, normalizes Q/K, rotates
  heads and writes KV. Its fused SwiGLU can feed a quantized down
  projection. Reuse a projection layout, keep the model-specific
  window schedule, and avoid intermediate copies. ModernBERT requires
  bidirectional attention, LayerNorm and GeGLU. Substituting RMSNorm,
  SiLU, a soft cap or a quantized activation changes those values.
- **Mistral 5 NemoChonk**. The catalog lists Nano. The [coverage matrix](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/NEMOCHONK.md#architecture-coverage)
  and [engine](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/nemochonk/nc_engine.cu#L1-L12)
  also include Flash-422B. Fused GDP and sparse attention, three
  residual streams, shortcut experts, speculative heads and vision
  are architecture-specific. The [workspace and staging code](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/nemochonk/nc_engine.cu#L173-L314)
  and [larger engine](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/nemochonk/ncx/ncx_main.cu)
  use scratch reuse, overlapping copies and expert placement. For
  DocBERT, bound temporary decode memory per chunk and retain immutable
  data only when repeated access justifies the space.
- **Ling 3.2 Air**. The [Ling driver](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/ling32/ling32_engine.cu#L46-L149)
  combines KDA and latent attention with tiled low-bit experts, tiered
  placement, predictive loads and a multi-token drafter. It chooses
  inline or side-stream work by backend. This is relevant to overlapping
  PLAID transfers with scoring. Time through synchronization and check
  buffer lifetimes before adding streams. DocBERT has no expert routing
  to predict.
- **Inkling-2-Mini**. The [looped model](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/inkling2/ink_cpu_backend.cpp#L1-L10)
  shares 24 blocks over 48 visits. ShortConv, attention residuals,
  recurrent state and draft verification follow this execution order.
  The [CUDA planner](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/inkling2/cuda/ink_cuda_backend.cu#L124-L269)
  reserves working memory before allocating expert tiers. Its
  [allocation path](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/inkling2/cuda/ink_cuda_backend.cu#L793-L840)
  can shrink prefill work. Use a bounded cache and preserve an uncached
  path. Skipping a visit or sharing intermediate encoder states across
  documents would alter context.
- **Tencent Hy4-Flash**. Distinguish the [packed model loader](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/hy4flash/run/hy4_gpu_model.hip.h#L289-L395)
  from the [optional GGUF route](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/CMakeLists.txt#L1047),
  [forward pass](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/hy4flash_gguf/forward.cu),
  [attention](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/hy4flash_gguf/attention.cu),
  [Engram](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/hy4flash_gguf/engram_layer.cu) and
  [DFly](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/hy4flash_gguf/dfly.cu). Streaming, index
  pools and cached rows are useful patterns for large indexes. Hybrid
  latent attention, n-gram lookups, latent experts and drafting need
  corresponding trained weights. The original DeepSeek V4.1-Flash
  [was retired](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/DEEPSEEK41.md).
  See the separate 1214 implementation below.

### Vision, image conditioning and shared runtime

The [image setup](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/IMAGES.md#image-generation-qwen-image-21-turbo)
describes a separate stable-diffusion.cpp route. The tree also contains
a [native image runner](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/terminal/tools/image/sdcpp_native/qi21-native.cu),
a [ViT](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/terminal/tools/vision/own/vit_gpu.cu), the
[Qwen3-VL text encoder](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/image/te/qwen3vl_te.cu#L404-L465),
[diffusion transformer kernels](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/image/dit/qi21_kernels.cu#L299)
and a [VAE](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/image/vae/wan_vae.cu#L1-L14).
The conditioning encoder's combined projection, offset addressing and
chunked strided GEMMs are directly relevant. Its F16 operands, F32
residual accumulation inside GEMM, diffusion tiles and VAE convolutions
have different rounding or operations. See the measured QKV port below.

Four other patterns recur across these families.

1. **Keep data in place.** [Weight staging](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/prefill/gemm.cu#L1216),
   [scratch aliasing](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/PREFILL_HEAD_ALIAS.md),
   [expert caching](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/core/expert_cache.cpp) and
   [elastic VRAM](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/VRAM_ELASTIC.md) address bandwidth and
   peak memory. Retain centroids and the decode table during a query.
   Transfer one score per survivor. A [batched DMA trial](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/BATCHED_DMA.md#initial-measurement)
   cut submission overhead much more than total time. Avoid adding a
   driver dependency without a search-level win.
2. **Reduce launches where shapes repeat.** [CUDA graphs](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/core/graph.cpp#L47-L85)
   and [batch slots](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/BATCHING.md) benefit stable shapes and
   addresses. A credible encoder trial needs retained input, intermediate
   and output buffers per stream, graph keys for dtype, masks and lengths,
   and measured cache misses. Padding, regrouping rows or changing the
   GEMM batch to fit a graph can change exact outputs. The current
   variable-length path keeps valid rows and the original arithmetic.
3. **Separate reuse from generative shortcuts.** [Conversation snapshots](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/MESSAGE_BOUNDARY_CACHE.md),
   [draft policy](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/spec/draft_policy.cpp),
   [suffix prediction](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/spec/suffix_drafter.cpp) and
   multi-token verification exploit causal history. In a bidirectional
   encoder even the first token sees future text. Cache complete indexed
   rows with invalidation. Avoid reusing partial prompts. [Peer experts](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/core/peer_experts.cpp),
   [split execution](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/SPLIT_ENGINE.md) and [multiple GPUs](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/MULTI_GPU.md)
   target models that exceed a card. They add transfers and synchronization
   for the small encoders measured here.
4. **Name the reference.** Strata's [benchmark protocol](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/BENCHMARK_PROTOCOL.md#measurements),
   [determinism controls](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/DETERMINISTIC.md) and
   [batch comparisons](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/docs/BATCHING.md#exactness) distinguish
   fixed placement from adaptive defaults. Its [tensor-core scorer](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/qsa_select.cu#L201-L212)
   can change near ties. [V2](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/qsa_select.cu#L468-L475)
   targets the preceding tensor-core path. The [other precision variants](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/qsa_select.cu#L624-L636)
   and [split-product variant](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/qsa_select.cu#L947-L952)
   provide no guarantee against DocBERT's sequential F32 dots. Keep those
   dots intact and verify every score bit.

## Changes through b931c3063458

On December 23 I checked the [upstream change list](https://github.com/Niko1221/Strata/compare/dcdffb052c29d7268b7ada8e3e761ba32f438170...b931c30634583e5db46bb8ef95433b13d588c249).
Git reported 570 paths with `git diff --no-renames --name-status`,
including 293 under `engine/`. I checked the [updated model list](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/README.md#models)
and followed the changes relevant to CUDA inference, staging and
correctness. The original Q4Lite examples used for query replay and
row selection did not change.

- **DeepSeek-V4.1-Flash-1214** has a new [optional build target](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/CMakeLists.txt#L1441-L1446).
  Its [text engine](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/dsv41/ds4_model.cu#L807-L847) streams
  expert weights through a ring of slots and overlaps chunks using
  pinned buffers. GTE's weights fit on this card and there are no routed
  experts. Its [vision encoder](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/dsv41/ds4_vision.cu#L989-L1049)
  splits projections and attention into bounded tiles. The RMS
  normalization, SiLU gate and precision choices would change GTE's
  outputs. Even an apparently harmless change in projection shape
  [failed the embedding check](benchmarks/cuda/encoder/documents.md).
- **Glimmer** gained an optional BF16 vision path. It can [retain
  weights](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/glimmer/glimmer_vision_cuda.cu#L1283-L1366)
  or [alternate two buffers](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/glimmer/glimmer_vision_cuda.cu#L1566-L1623)
  and fence the copies with CUDA events. The [attention and MLP](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/glimmer/glimmer_vision_cuda.cu#L1634-L1729)
  use image positions, their own rounding boundaries and a different
  activation. The [SM 86 tiles](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/glimmer/glimmer_tiled_sm86.cuh#L1-L22)
  target quantized weights. Sharing the GPU architecture does not
  establish numerical equivalence. Its [batched output copy](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/glimmer/glimmer_engine.cu#L7843-L7898)
  groups results before a single wait. DocBERT now follows that
  principle in the transfer to pooling.
- **NemoChonk** [waits before overwriting a pinned embedding buffer](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/nemochonk/ncx/ncx_main.cu#L1380-L1390).
  To overlap
  readback with the next batch, each buffer needs separate ownership
  until both CUDA and the CPU consumer finish. The existing pipeline
  already overlaps CPU pooling and storage with the next encode.
  The [direct-copy comparison](benchmarks/cuda/embedding/README.md#is-the-extra-host-copy-the-whole-cost)
  puts the remaining packed transfer at roughly 1% of a fresh build
  on this machine. I would profile the encoder and CPU pooling inside
  a complete sync before adding another pinned buffer and CUDA events.
- **Shared runtime** fixes track [output state per captured graph](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/include/strata/core/verify_bitplane_state.hpp#L1-L12)
  and [scratch per device](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/include/strata/core/per_device_scratch.hpp#L1-L38).
  DocBERT binds a single graph to its model and worker and copies each
  result before reuse. Reusing a graph keyed only by sequence length
  across models could capture stale weight or output pointers.
  Intel [Qwen4 INT8 tests](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/sycl/src/prefill/qwen4_gguf_i8_parity.cpp),
  Metal paths and HIP dispatch changes give no CUDA BF16 timings.

## Query replay and document indexing

[Strata's graph replay](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/q4lite/q4_engine.cu#L2274-L2306)
applies to repeated single-query GTE embeddings in BF16. DocBERT keeps
the existing 48-row shape, updates the input IDs, mask and key length
in device buffers, and returns an independent result. The
[query prototype](benchmarks/cuda/encoder/README.md)
records warm p50, p99 and p100, first-call costs, controls and exact
output checks. In that prototype, replay improved p50 in 46/48 process
pairs. The slowest SciFact call took longer on both attempts.

The [public encoder](benchmarks/cuda/embedding/README.md#warm-queries)
repeats the experiment with a dedicated CUDA worker, including the
handoff and the copy to an independently owned result. All **48/48**
paired medians improved. The pooled p50 reduction was **11.5–12.8%**.
Pooled p99 and p100 improved in two runs and regressed in two. The
[MCP server](mcp.md#cuda-query-replay) now records eligible queries
automatically, including inputs that fill all 48 positions.
The [automatic build comparison](benchmarks/cuda/automatic/README.md)
separates first use, warm tool latency and memory. It also checks
the new package against the previous one on the same two indexes.

For documents, we applied the same principle as Strata's
[overlapping buffers](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/glimmer/glimmer_vision_cuda.cu#L1566-L1623).
We use CUDA events to coordinate two independent batches. The projection
shapes and arithmetic stay fixed. We [measured three designs](benchmarks/cuda/automatic/README.md#document-encoding)
with one model, a second model loaded at startup and a second copy
created on the GPU when there is enough work. The last design leaves
the primary stream available for query replay. A server that only
answers queries pays no memory cost for the second set of weights.
The [audit](cuda-audit.md#overlapping-document-batches) covers stream
ownership, failure recovery and the checks against single-stream output.

For 128 generated documents at the default batch setting of 64, the
previous and automatic encoders took **105.250 / 136.018 / 143.450 ms**
and **100.120 / 130.287 / 151.490 ms** at p50 / p99 / p100. All 12
paired medians improved. The first 128-document call included the
extra setup and produced the slowest sample. The [complete indexing
runs](benchmarks/cuda/automatic/README.md#fresh-indexes-at-batch-64)
include CPU work and show more variation.

For [document embedding](benchmarks/cuda/encoder/documents.md), keep
the current projection shape. Shrinking the projection changed 99,493
valid output components at batch 16 after passing at batch 64.
[Changing just the batch size](benchmarks/cuda/automatic/README.md#why-the-batch-size-stays-fixed)
from 64 to 16 on the unmodified projection changed 99,584 components.
Those are separate experiments. Register
reuse and rotary specialization preserved the checked outputs, but
their timing advantage was small relative to the controls. Only
2 of 141 SciFact batches and 6 of 587 SciDocs batches could reuse
an earlier graph under the [tested shape rule](benchmarks/cuda/encoder/shapes.md).
The [CUDA transfer kernel](../crates/docbert-core/src/embedding/pack.cu)
selects the values consumed by pooling after the unchanged matrix
products. It still checks every value for NaNs and infinities.

The [fresh indexing comparison](benchmarks/cuda/embedding/README.md#end-to-end-time)
isolated the transfer change in two installed CUDA builds. It saved
**19.5%** of median elapsed time on SciFact and **19.0%** on SciDocs.
All 16 pairs produced matching embedding records and PLAID files.
An [independent repeat](benchmarks/cuda/embedding/README.md#independent-repeat)
saved 18.5% and 15.4%, respectively, with the same output checks.
Packing won 23 of 24 pairs across both rounds. The unchanged matrix
shapes keep the rounding points that the earlier projection experiment
lost.

## Read Q, K and V from one projection

Strata's [Qwen3-VL conditioning encoder](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/image/te/qwen3vl_te.cu#L114-L146)
addresses each head inside a combined projection. The [calling loop](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/image/te/qwen3vl_te.cu#L436-L457)
also illustrates why porting the full kernel would be wrong here. It
uses per-head RMS normalization, FP16, grouped heads and causal attention.
ModernBERT has its own normalization, bidirectional windows and positions.

DocBERT already projected QKV in one GEMM. Narrowing that output before
reshaping forced three copies. In `b4f7beb4cd3a`, reshape the contiguous
projection first. Read Q and K with a two-hidden-width gap between
tokens and let FlashAttention read V with a stride. Keep all BF16
rounding points. Check the exact strides, storage offsets, dimensions
and maximum representable index. Other rotary layouts go to Candle.
Candle FlashAttention 0.11.1 accepts the leading strides when the
last dimension is contiguous. The F32 eager path is independent.

The new rotary test compares with Candle on dense and interleaved views,
nonzero and unaligned offsets, mixed layouts and all finite BF16 input
patterns. Memcheck, racecheck, initcheck and synccheck passed. The three
ModernBERT snapshots and both expansion stress variants matched the
prior BF16 and F16 outputs byte for byte. The full SciFact embedding
digests, including lengths and padding, matched the corrected reference
at all three CUDA precisions. This preserves the
[observed BF16 differences from PyTorch F32](cuda-audit.md#full-corpus-test-on-scifact).

Use the GTE snapshot, CUDA 13.2, cuBLASLt 130401, BF16, six Rayon threads
and default serial batches. Compare encoder code from `42088d809500` and
`b4f7beb4cd3a` with the measured-output checks of `0095d074ef8a`.
The document workload has 17,205 valid tokens in 128 varied-length inputs.
Each process measures five encodes after warmup. The query workload has
32 singleton calls after warmup. The separate index workload uses 128
generated chunks and three fresh databases per process.

| Workload                                                                | Previous ms | QKV views ms | Speedup |  Wins |
| ----------------------------------------------------------------------- | ----------: | -----------: | ------: | ----: |
| [Documents, batch 64](benchmarks/cuda/qkv2-d64.json)                    |     137.657 |      116.207 |  1.170× | 12/12 |
| [Documents, batch 16](benchmarks/cuda/qkv2-d16.json)                    |     149.300 |      129.429 |  1.145× | 12/12 |
| [Singleton query p50](benchmarks/cuda/qkv2-q.json)                      |       2.643 |        2.156 |  1.213× | 12/12 |
| [Singleton query p95](benchmarks/cuda/qkv2-q.json)                      |       3.288 |        2.709 |  1.225× | 10/12 |
| [Encoding, pooling and LMDB](benchmarks/cuda/qkv-index.json)            |     327.284 |      295.718 |  1.110× | 12/12 |
| [Same run through PLAID persistence](benchmarks/cuda/qkv-index.json)    |     384.387 |      352.113 |  1.088× | 12/12 |
| [Unchanged QKV executable, batch 64](benchmarks/cuda/qkv2-control.json) |     120.313 |      119.349 |  1.008× |  9/12 |

The original timing harness re-encoded the timed corpus for its parity
check. A repeat with the stricter harness above confirmed the gain.
Changing one output bit caused the exact check to fail. The index driver
already checked the rows, saved index and searches from each timed build.
For the singleton command, append `--docs 16 --batch-size 64 --repeats 1`
to the query example. These options control the preceding document work.

**Failed control during the next experiment.** A separate checkout used the
same Cargo target directory to rebuild the pre-QKV example. A subsequent
index binary embedded the old nine-argument PTX entry point alongside
a caller passing ten arguments. The CUDA launch succeeded but ignored
the row stride. The index comparison stopped in pair one. The first
mismatch was the first embedding component at byte offset 16, before
training or packing. Inspection of the embedded PTX confirmed that the
last parameter was 8 instead of 9 (zero based). Change `315c8ffc2547`
gives the new entry point and module distinct names. Keep target
directories separate per checkout and toolkit. Rebuilding restored the
entire 4,248,224-byte output, SHA-256
`50476de52b5a115c7b49eb2176601abb2be3482dfdcfe4f0e377f8d9432e9b99`.
No timings from the mismatched binary are included.

## Fuse eager F32 attention operations

The Qwen3.6 example above saves intermediate writes by fusing updates.
For DocBERT's F32 eager path, keep one complete score row in a warp
through scaling, mask addition and softmax. This saves two launches
and two intermediate tensors per attention layer. We still materialize
the QK matrix. Keeping the complete row preserves the original
reduction order. The [arithmetic tests](cuda-audit.md#f32-scaled-and-masked-softmax)
compare with the corrected eager implementation. BF16 FlashAttention
bypasses this kernel.

Compare the parent of `b4d6c3e84a72` with that change on CUDA 13.2,
cuBLASLt 130401 and six Rayon threads, using the same GTE snapshot
and [GeGLU guard](cuda-audit.md#verify-the-cuda-132-library-guard).
Set `DOCBERT_EMBEDDING_DTYPE=f32` for the index example and pass
`--dtype f32` to the encoder. Each document run encodes 64 inputs
with 8,363 valid tokens three times after warmup. The query example
measures 32 singletons. The index example builds three fresh databases
of 128 chunks with a batch size of 64. All timed outputs matched.

| Trial                                                                      |      A ms |    B ms | Paired A/B |  Wins |
| -------------------------------------------------------------------------- | --------: | ------: | ---------: | ----: |
| [F32 documents, batch 16](benchmarks/cuda/eager-d16.json)                  |   293.193 | 264.002 |     1.103× | 12/12 |
| [F32 documents, batch 64](benchmarks/cuda/eager-d64.json)                  |   439.327 | 383.415 |     1.159× | 12/12 |
| [F32 query p50](benchmarks/cuda/eager-q.json)                              |     4.557 |   4.410 |     1.026× |  9/12 |
| F32 query p95                                                              |     5.572 |   5.467 |     0.998× |  5/12 |
| [F32 encoding through index persistence](benchmarks/cuda/eager-index.json) | 1,102.665 | 983.439 |     1.121× | 12/12 |
| PLAID portion of that run                                                  |    53.522 |  53.976 |     0.992× |  4/12 |
| [Unchanged batch 64](benchmarks/cuda/eager-d64-control.json)               |   372.386 | 375.692 |     1.000× |  6/12 |
| [Unchanged query p50](benchmarks/cuda/eager-q-control.json)                |     4.180 |   4.171 |     0.986× |  4/12 |
| [BF16 bypass, 128 documents](benchmarks/cuda/eager-bypass.json)            |   107.626 | 109.320 |     0.990× |   3/8 |

The repeatable win here is F32 document encoding. The index measurement
includes pooling, LMDB, PLAID training and persistence. It excludes
parsing and keyword indexing. Query and BF16 results do not establish a
speedup. The two batch sizes pad to different lengths. The smaller
batch was faster on these particular inputs.

## Pack PLAID residuals directly

Strata [forms bytes before storing KV rows](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/kv_q4.cu#L72-L121)
and [gathers selected rows from packed storage](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/kv_q4.cu#L143-L178).
DocBERT can apply both ideas to its existing residual format. The learned
cutoffs, centroid IDs, per-bucket weights and byte order remain unchanged.
Strata's Q4 scales and KV layout are specific to its models.

Compare `c479aeb1c4a1` with `18d49c7ee41e`. The baseline uses the stable
assignment kernel and Candle to gather a full centroid matrix, subtract,
count cutoff hits, pad, shift and sum. The replacement writes one byte per
thread. It gathers just the required centroid channels, uses F32 subtraction
and counts equal cutoffs in the upper bucket. Four- and eight-bit codes use
a binary upper bound. Eight bits previously required 255 full-tile cutoff
comparisons. High unused slots in each last byte stay zero.

The tests use both scalar packing and the previous CUDA path. They include
every cutoff, adjacent representable values, repeated boundaries, signed
zero, subnormals, odd offsets, strided inputs and dimensions 1, 7, 13, 64,
128, 129 and 1,536. IDs are checked on device before dereference and on
host before return. Both new tests passed memcheck, racecheck, initcheck
and synccheck. A full build on SciFact with each implementation produced
identical query tensors and persisted index bytes.

The [PLAID command](cuda-audit.md#timing-and-exact-comparisons) takes
optional `ROWS CENTROIDS BITS` after the pair count. Each row measures
a resident F32 tile, including assignment, host checks, device state
setup and transfer of final IDs and bytes. The stricter driver checks
every sample, so compare sides within a row.

| Rows / centers / bits                             | Candle ms | Direct ms | Speedup |  Wins |
| ------------------------------------------------- | --------: | --------: | ------: | ----: |
| [65,536 / 256 / 1](benchmarks/cuda/pack1.json)    |     5.785 |     2.454 |   2.37× | 12/12 |
| [65,536 / 256 / 2](benchmarks/cuda/pack.json)     |     9.012 |     4.460 |   2.00× | 12/12 |
| [65,536 / 256 / 4](benchmarks/cuda/pack4.json)    |    16.231 |     6.700 |   2.43× | 12/12 |
| [8,192 / 128 / 8](benchmarks/cuda/pack8.json)     |    15.490 |     0.324 |  48.07× | 12/12 |
| [1,024 / 32 / 2](benchmarks/cuda/pack-small.json) |     0.134 |     0.064 |   2.08× | 12/12 |

[Same binary](benchmarks/cuda/tile-control.json) gave 1.018× for encoding.
[Reversing the two-bit comparison](benchmarks/cuda/pack-reversed.json)
reproduced the gain (4.464 vs 9.001 ms). The unchanged search stage
appeared 4% slower in the first comparison. It split 6/12 in the reverse
run. [Isolated retrieval on SciFact](benchmarks/cuda/replay-pack.json)
gave 1.005× on a fixed index. The [128-chunk build](benchmarks/cuda/pack-index.json)
took 356.95 vs 358.25 ms and the [reverse run](benchmarks/cuda/pack-index-reversed.json)
took 352.16 vs 351.98 ms. The local packing gain is repeatable. The small
build and search timings show no repeatable change.

## Carry the packed representation through scoring

Start from the same persisted index and query arrays for every replay.
The [quality audit](cuda-audit.md#where-the-shortlist-loses-relevant-documents)
separates the shortened lists from exhaustive scoring. Holding a
shortlist fixed is necessary to measure the implementation. It says
nothing about whether that shortlist contains the best documents.

1. **Decode**. Compare the packed encoder's original search with
   `2ab826fba700`. The previous CUDA path widened bytes to U32 and used
   a sequence of gathers, views and additions. A naive U8
   `index_select` would be wrong. In Candle 0.11.1,
   `candle-kernels/src/indexing.cu` treats the largest unsigned index
   as padding. A stored 0xff must reconstruct a real residual. The new
   kernel indexes the 256-entry table directly, adds an F32 centroid
   component and ignores unused slots. Keep centers and table on the
   device across chunks. Borrow consecutive index slices and gather
   scattered candidates in their original order. Keep the same row
   normalization and F32 GEMM shapes.
2. **MaxSim**. Compare that decoder with `db2ce5697ffa`. Give each
   document one warp. A lane walks a query token's column in document
   order and keeps the first maximum. Broadcast maxima in query order,
   including the tail after a group of 32, and add with round-to-nearest.
   A tree sum would round differently under cancellation. Transfer one
   value per document. NaN flags a non-finite similarity, even when it
   lost the comparison. Infinity flags overflow in the sum. Empty
   segments score zero.
3. **Probes**. Compare that reducer with `bb2db2b16391`. Apply the
   [full-selection shortcut](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/qsa_select.cu#L102-L116)
   on the host and reuse the F32 dots for selection. Visit a posting list
   only once. Select a prefix by score and then original index, sorting
   just the winners. When no centroid was pruned, the smaller shortlist
   is exactly a prefix of the larger ranking. Take it directly. A zero
   candidate limit still returns no hits. `5a7e16aa4a8f` additionally
   rejects overflow in dots and approximate scores before ranking.

Synthetic rows report search time, including exhaustive decoding.
SciFact reports the median across processes of each process's median
query time. The [replay command](cuda-audit.md#where-the-shortlist-loses-relevant-documents)
uses 300 individual GPU searches per side with BF16 encoder inputs.
The 80- and 800-hit requests represent the semantic candidates for
ordinary MCP semantic and hybrid searches at limit ten. The all-documents
case returns 1,554,900 scored hits per process. No encoder or fusion
time is included. The drivers also record total and p95 retrieval time.

| Change | Workload                                        | A (ms) | B (ms) | Paired A/B |  Wins |
| ------ | ----------------------------------------------- | -----: | -----: | ---------: | ----: |
| Decode | [65,536 rows](benchmarks/cuda/decode.json)      |  3.319 |  2.455 |     1.341× | 12/12 |
| Decode | [1,024 rows](benchmarks/cuda/decode-small.json) |  0.135 |  0.114 |     1.178× | 12/12 |
| Decode | [SciFact 80](benchmarks/cuda/decode-80.json)    | 11.029 | 10.569 |     1.046× | 11/12 |
| Decode | [SciFact all](benchmarks/cuda/decode-all.json)  | 33.248 | 25.305 |     1.327× |   6/6 |
| MaxSim | [65,536 rows](benchmarks/cuda/maxsim.json)      |  2.447 |  1.692 |     1.447× | 12/12 |
| MaxSim | [1,024 rows](benchmarks/cuda/maxsim-small.json) |  0.114 |  0.105 |     1.092× | 12/12 |
| MaxSim | [SciFact 80](benchmarks/cuda/maxsim-80.json)    | 10.494 | 10.057 |     1.044× | 12/12 |
| MaxSim | [SciFact all](benchmarks/cuda/maxsim-all.json)  | 25.921 | 13.482 |     1.950× |   6/6 |
| Probes | [65,536 rows](benchmarks/cuda/probes.json)      |  1.674 |  1.683 |     0.996× |  2/12 |
| Probes | [1,024 rows](benchmarks/cuda/probes-small.json) |  0.106 |  0.081 |     1.300× | 12/12 |
| Probes | [SciFact 80](benchmarks/cuda/probes-80.json)    |  9.891 |  8.044 |     1.229× | 12/12 |
| Probes | [SciFact 800](benchmarks/cuda/probes-800.json)  | 15.440 |  9.730 |     1.577× | 12/12 |

The 65,536-row synthetic exhaustive case bypasses centroid interaction.
Its 0.5% regression in median times after changing probes and the near-flat
paired ratio show no gain at that size. The SciFact gains come primarily
from avoiding duplicate work on large shortlists. Replays on the F32
encoder fixture also preserved ordered IDs and score bits. Separate
coverage for receiving a nonempty pruning mask is essential because
none of the SciFact queries exercises that case at these thresholds.

## Read adjacent query scores together

The [QSA selector](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/kernels/cuda/qsa_select.cu#L201-L212)
reuses the same bank across many queries. In PLAID a document's token
selects one center, shared across every query token. Store center-major
scores, test the mask once and update all query maxima from a contiguous
row. The F32 dots, document order within each maximum and final query
sum are unchanged. At this point the stage ran on the host even in a
CUDA build.

Both trials use `5a7e16aa4a8f` as A. The first, rejected trial used
`if score > *max { *max = score }`. Inspecting the release executable
with `objdump -d` showed scalar conditional updates in the inner loop.
Changing only the assignment to `*max = if score > *max { score } else { *max }`
enabled packed `maxps` instructions. This was the version kept in
`65db6734279b`. The test compares 3,072 cases with a scalar query-first
loop, including empty, repeated and fully masked inputs. A separate
case changes the winner when a centroid falls just below the threshold.

| Change      | Workload                                        | A (ms) | B (ms) | Paired A/B |  Wins |
| ----------- | ----------------------------------------------- | -----: | -----: | ---------: | ----: |
| Conditional | [65,536 rows](benchmarks/cuda/trans.json)       |  1.683 |  1.693 |     0.995× |  5/12 |
| Conditional | [1,024 rows](benchmarks/cuda/trans-small.json)  |  0.081 |  0.081 |     1.010× |  7/12 |
| Conditional | [SciFact 80](benchmarks/cuda/trans-80.json)     |  8.103 |  8.858 |     0.914× |  0/12 |
| Conditional | [SciFact 800](benchmarks/cuda/trans-800.json)   |  9.937 | 10.613 |     0.942× |  0/12 |
| Packed      | [65,536 rows](benchmarks/cuda/trans2.json)      |  1.686 |  1.678 |     1.005× |  9/12 |
| Packed      | [1,024 rows](benchmarks/cuda/trans2-small.json) |  0.083 |  0.083 |     1.002× |  7/12 |
| Packed      | [SciFact 80](benchmarks/cuda/trans2-80.json)    |  7.974 |  4.077 |     1.942× | 12/12 |
| Packed      | [SciFact 800](benchmarks/cuda/trans2-800.json)  |  9.710 |  5.614 |     1.723× | 12/12 |

Neither exhaustive synthetic workload runs this stage. The two 80-hit
versions changed p95 from 13.27 to 13.09 ms and 13.07 to 5.33 ms
respectively. The median regression in **all** pairs rejected the first
version. Checking p95 alone would have missed it.

### Score large shortlists by centroid ID on CUDA

At `3f952b036e76` the table is small enough to send once per pass. A
warp reads consecutive query scores from each selected row, using a
checked centroid ID. The selector still computes exactly the same dots,
prunes at the same threshold, sums in query order and breaks ties on the
host. This applies Strata's indexed access pattern without changing the
candidate set. Transfer only IDs and segment offsets. A pruned center
maps to a row of negative infinities **after** checking the unmasked
table for nonfinite values. An invalid ID fails the entire search even
when another token already won.

The host handles fewer than eight query tokens, fewer than 256 candidates,
fewer than 65,536 candidate token rows or a score table above 16 MiB.
Group up to 4,194,304 IDs per pass, keeping an oversized document intact.
The following measurements use the one-chunk-per-document replay. A
uses the host loop in `024999c0af18`, B uses the GPU dispatcher. The
GEMM dispatch experiment was present on both sides and plays no role
in replay of precomputed embeddings.

| Workload                                                            | A p50 (ms) | B p50 (ms) | Paired A/B |  Wins |
| ------------------------------------------------------------------- | ---------: | ---------: | ---------: | ----: |
| [SciFact 10](benchmarks/cuda/centroidgpu-10.json)                   |      3.027 |      1.526 |     2.128× | 12/12 |
| [SciFact 80](benchmarks/cuda/centroidgpu-80.json)                   |      4.268 |      2.620 |     1.632× | 12/12 |
| [SciFact 800](benchmarks/cuda/centroidgpu-800.json)                 |      6.254 |      4.555 |     1.374× | 12/12 |
| [Unchanged 80](benchmarks/cuda/centroidctl-80.json)                 |      2.694 |      2.652 |     1.011× |  8/12 |
| [Every document, streamed](benchmarks/cuda/centroidgpu-all.json)    |     12.229 |     12.050 |     1.017× |   6/6 |
| [Every document, cached](benchmarks/cuda/centroidgpu-resident.json) |      1.438 |      1.437 |     1.001× |   5/8 |

The last two cases bypass centroid interaction, as do the synthetic
[65,536-row](benchmarks/cuda/centroidgpu.json) and
[1,024-row](benchmarks/cuda/centroidgpu-small.json) controls (1.000×
and 0.991×). There is no evidence of a meaningful exhaustive speedup.
Both the BF16-derived and F32-derived fixtures preserved every ordered
ID and score bit for all 300 queries at 10, 80 and 800 requested hits.

### Vectorize the query to centroid comparison on the host

At `1a4081e1e434`, transpose up to 16 query vectors at a time. This
lets the compiler process independent dots in parallel, with the same
sequence of F32 multiplies and adds within each dot. Disassembly on
the Ryzen 9 7950X3D showed four packed multiply and add pairs. Preserve
the old scalar path below eight queries or eight centers. Neither path
changes the precision or uses an approximate probe score. An exhaustive
search bypasses this table entirely.

Compare to the parent revision. Use the BF16 one-chunk fixture and
`bench-cuda.py retrieval` as above. For CPU, put `--cpu-replay` before
`retrieval`, omit `--features cuda` from both builds and use eight pairs.
For MCP, use the local-path fixtures and `--baseline "$old"` with
`--mode shortlist --pairs 6` with the archived harness on SciFact or `--pairs 4` on SciDocs.
Controls compare B to itself. Tables give warm median ms per query.

| Workload                                                               |  A p50 |  B p50 | Paired p50 A/B | Wins |
| ---------------------------------------------------------------------- | -----: | -----: | -------------: | ---: |
| [CPU 10](benchmarks/cuda/dot16cpu-10.json)                             |  5.235 |  4.957 |         1.053× |  8/8 |
| [CPU 80](benchmarks/cuda/dot16cpu-80.json)                             | 13.537 | 13.330 |         1.014× |  7/8 |
| [CPU control 10](benchmarks/cuda/dot16cpuctl-10.json)                  |  4.874 |  4.833 |         1.012× |  5/8 |
| [CPU control 80](benchmarks/cuda/dot16cpuctl-80.json)                  | 13.470 | 13.418 |         1.004× |  4/8 |
| [CUDA 10](benchmarks/cuda/dot16-10.json)                               |  1.384 |  1.381 |         1.000× | 6/12 |
| [CUDA 80](benchmarks/cuda/dot16-80.json)                               |  2.629 |  2.609 |         1.004× | 7/12 |
| [CUDA 800](benchmarks/cuda/dot16-800.json)                             |  4.658 |  4.630 |         1.012× | 8/12 |
| [CUDA control 80](benchmarks/cuda/dot16ctl-80.json)                    |  2.649 |  2.659 |         1.002× | 7/12 |
| [SciFact MCP semantic](benchmarks/cuda/mcp-dot16.json)                 |  4.666 |  4.369 |         1.059× |  6/6 |
| SciFact MCP hybrid                                                     |  6.463 |  6.327 |         1.016× |  5/6 |
| [SciDocs MCP semantic](benchmarks/cuda/mcp-scidocs-dot16.json)         |  6.329 |  6.103 |         1.029× |  4/4 |
| SciDocs MCP hybrid                                                     |  8.267 |  8.016 |         1.027× |  4/4 |
| [SciFact MCP control semantic](benchmarks/cuda/mcp-dot16-control.json) |  4.086 |  4.144 |         1.028× |  5/6 |
| SciFact MCP control hybrid                                             |  5.878 |  5.970 |         0.991× |  2/6 |

The CPU 10-hit replay and the SciFact semantic MCP run showed the
clearest gains. The CUDA replay alone was nearly flat. In particular,
the small SciDocs ratios are similar in size to the SciFact semantic
control. Retain the independent-lane calculation for shortlist
work without promising the same gain in every configuration. The Rust
tests compare 240 matrices to scalar dots, including tail lanes, and
include a case where contracting a multiply and add changes the result.
Every pair checked all ordered ID and score bits or the full MCP output.

## Keep a bounded decoded index on CUDA

Strata's [text-encoder memory modes](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/image/te/qwen3vl_te.cu#L200-L211)
and [Inkling memory plan](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/inkling2/cuda/ink_cuda_backend.cu#L124-L162)
use available capacity to avoid repeated work. The natural unit of
reuse for DocBERT is an immutable index version. At `5b4018b7ae5a`,
`ResidentIndex` retains normalized F32 rows and U32 segment boundaries
for nonempty chunks. Each query uses the ordinary chunk sequence,
GEMM shapes, reduction, tie-break and truncation. The GPU concatenates
the scores for one synchronized transfer. No candidate is pruned.

Unlike the preceding timing rows, this compares **two modes of one
executable**. Use the replay harness at `7e869336f1d6` and the saved
[fixtures](cuda-audit.md#where-the-shortlist-loses-relevant-documents).

```bash
python scripts/bench-cuda.py retrieval "$play" "$play" 12 "$bf16" all resident
python scripts/bench-cuda.py retrieval "$play" "$play" 6 "$f32" all resident
python scripts/bench-cuda.py retrieval "$play" "$play" 8 "$bf16" resident
```

Each side runs a fresh process. A loads the index and decodes all rows
on every search. B loads it and decodes once. The driver checks that B
actually retained device memory. The control runs B on both sides.
Each timed process returned exactly 1,554,900 ordered IDs and score bits.
Both fixture dumps also matched the pre-optimization exhaustive replay.

| Fixture                                               | A median ms | B median ms | A p95 ms | B p95 ms | Paired median A/B |  Wins |
| ----------------------------------------------------- | ----------: | ----------: | -------: | -------: | ----------------: | ----: |
| [BF16](benchmarks/cuda/resident.json)                 |      11.091 |       1.331 |   11.647 |    1.631 |            8.324× | 12/12 |
| [F32](benchmarks/cuda/resident-f32.json)              |      11.131 |       1.344 |   11.720 |    1.645 |            8.304× |   6/6 |
| [BF16 control](benchmarks/cuda/resident-control.json) |       1.340 |       1.340 |    1.641 |    1.643 |            0.997× |   3/8 |

For BF16, preparation took a median **24.93 ms**. Including preparation,
the first search after loading took 62.78 ms vs 64.71 ms streamed.
The first query also initializes GPU libraries. The warm speedup applies
to repeated searches. Both fixtures retained 343,689,572 bytes (327.8
MiB) for 671,228 rows plus offsets. Allow additional space for the
encoder, score matrices, allocator and workspace. Timings exclude
startup, loading the index, encoding queries and document retrieval.

`search::resident::` and `search::maxsim::` together passed five tests
under each of memcheck, racecheck, initcheck and synccheck. Tests force
small and oversized chunks, duplicate scores, nonmonotonic IDs, empty
documents, invalid IDs and offsets, query widths across warp boundaries
and a budget one byte too small. A separate four-thread test verifies
sharing and eviction when a file changes. The published file and a live
GPU snapshot can safely have different lifetimes.

### Select a prefix after scoring every chunk

The 80 and 800 chunk limits matter even when the full index fits.
At `8b211998c25d`, select the prefix under the same score and numeric
chunk ID ordering, then sort just those winners. This saves a host
sort. It never skips a MaxSim score. Retain the stable full sort when
all hits are requested or a negative zero could make ties on repeated
IDs distinguishable. A test compares the returned bits against a full
stable sort in both input orders.

Use the parent revision as A and the same build with prefix selection
as B. Run the [one-chunk fixture](cuda-audit.md#where-the-shortlist-loses-relevant-documents)
with `resident-80` or `resident-800` in place of `resident`. Each process
scores 5,183 documents per query. For the MCP comparison use the
9,000-chunk default-name BF16 fixture and `--default-model --pairs 8
--baseline "$old"` on replay. These runs include both the same
GeGLU guard and the same encoder code on each side. The F32 softmax
experiment has no effect on BF16. All results matched.

| Trial                                         | A p50 ms | B p50 ms | A p95 ms | B p95 ms | Paired p50 A/B |  Wins |
| --------------------------------------------- | -------: | -------: | -------: | -------: | -------------: | ----: |
| [Resident 80](benchmarks/cuda/rank-80.json)   |    1.406 |    1.186 |    1.857 |    1.723 |         1.189× | 12/12 |
| [Resident 800](benchmarks/cuda/rank-800.json) |    1.406 |    1.236 |    1.829 |    1.794 |         1.139× | 12/12 |
| [Unchanged 80](benchmarks/cuda/rankctl.json)  |    1.223 |    1.228 |    1.829 |    1.789 |         0.993× |  5/12 |
| [MCP semantic](benchmarks/cuda/mcp-rank.json) |     4.73 |     4.21 |     5.42 |     4.96 |         1.109× |   8/8 |
| MCP hybrid                                    |     4.98 |     4.67 |     7.35 |     7.44 |         1.056× |   8/8 |

Hybrid p95 improved in only 3/8 pairs. The lower median applies to
typical warm requests. The isolated replay excludes encoding and file
reads, so use the MCP rows for application latency.

## Measure the stdio server

The [one-chunk experiment](cuda-audit.md#where-the-shortlist-loses-relevant-documents)
isolates PLAID. To measure the actual MCP tools, use a second fixture.
With [the pinned SciFact archive](cuda-audit.md#full-corpus-test-on-scifact),
write each title and abstract to a separate Markdown file. Use a local
GTE snapshot so the chunker reads the 300-token document limit. Run
`collection add` and `sync` in an isolated data directory. The
[BF16 build](benchmarks/cuda/mcp-bf16-prepared.json) has 5,183 documents,
9,000 chunks and 812,287 pooled rows of width 128. The on-disk index
is 29,481,468 bytes. Its normalized CUDA copy and 32 batches of offsets
use 415,927,072 bytes (396.66 MiB) plus allocator overhead.

The stage measurements in this section used the absolute snapshot path
as the model name. That string enters each chunk identifier. Even with
the same weights, a different model name can reorder the rows used to
train PLAID and change the rankings. Use `--default-model` on both
preparation and replay for the portable release fixture. Compare the
index digest before comparing runs across machines.

These historical builds used a harness with controls for streaming
and shortlist scoring. Run its pinned revision to reproduce them.
The current [bench-mcp.py](../scripts/bench-mcp.py) compares automatic
dispatch across builds. Use a fresh directory for each new fixture.
Use `51a6e3bed841` for `old` and `a3f200d96f72` for `bin` in the display ID
test. Reuse `bin` for both sides of the cache comparison and control.
Set the same six Rayon threads, offline model path and CUDA environment
as the [encoder experiment](#how-to-accept-a-change).

```bash
mkdir -p "$work/harness"
git archive c6322d5fa026 scripts | tar -xf - -C "$work/harness"
bench="$work/harness/scripts/bench-mcp.py"
root="$work/stdio-bf16"
archive="$work/scifact/scifact.zip"
python "$bench" prepare "$bin" "$snapshot" "$archive" "$root" --dtype bf16
python "$bench" replay "$bin" "$snapshot" "$archive" "$root" --pairs 6 --baseline "$old"
python "$bench" replay "$bin" "$snapshot" "$archive" "$root" --pairs 6 --baseline-mode stream
python "$bench" replay "$bin" "$snapshot" "$archive" "$root" --pairs 6
python "$bench" replay "$bin" "$snapshot" "$archive" "$root" --mode shortlist
```

Each arm starts a fresh stdio process. Verify CUDA with `doctor`, check
the document count via `status` and verify the selected scorer in the
debug log. Run `semantic_search` then `search`, each with five warmups
followed by the 300 test queries in sorted ID order. The limit is ten
with the usual snippets. Time the client round trip from request encoding
through response parsing. This includes query encoding, index access,
scoring, owner lookup, hybrid fusion when applicable, display IDs, titles,
snippet reads and transport. Digest the entire canonical JSON result,
including text and structured fields. Check all repeated warmups against
the measured responses. Server startup and digesting are outside the
timer. Each tool returned 3,000 hits in each measured run.

### Ranking change

The [MCP policy](mcp.md#semantic-search-settings) introduced at
`c83f551201fd` switches the default for this index. These runs use the
same compressed bytes and encoder. Recall@10 is the mean fraction of
each query's relevant papers returned. nDCG@10 uses binary relevance.
The semantic scorer passes at most 80 or 800 chunk hits respectively
to owner lookup before collapse and fusion.

| Tool              | [Shortlist](benchmarks/cuda/mcp-shortlist.json) Recall@10 | [All chunks](benchmarks/cuda/mcp-stream.json) Recall@10 | Shortlist nDCG@10 | All chunks nDCG@10 |
| ----------------- | --------------------------------------------------------: | ------------------------------------------------------: | ----------------: | -----------------: |
| `semantic_search` |                                                  0.588500 |                                                0.872222 |          0.540287 |           0.755983 |
| `search`          |                                                  0.727944 |                                                0.855278 |          0.641219 |           0.742608 |

These figures measure one corpus and its test judgments. Scores and
order can change. Use the forced shortlist to compare a rollout at the
old selection policy. Reaching the 512 MiB budget depends on pooled
token count, dimension and chunk count. Free memory affects reuse only.

### Changes that preserved responses

At `51a6e3bed841`, a tie between documents 3 and 4 had yielded both
`[7, 4, 3, 9]` and `[7, 3, 4, 9]`. Rank tied owners by ascending numeric
ID before truncation or fusion. Keep that correction in both arms.
For display IDs the previous logic recomputed every document hash for
each hit. A shared prefix is a contiguous interval of the big-endian
numeric metadata keys. Checking both immediate neighbors gives the
longest shared prefix, including when the target is missing. The new
algorithm assumes the normal metadata key derived from collection and
relative path. Unit tests compare to a full scan and resolve display IDs
back to their source documents.

Both arms of the display ID comparison use exhaustive cached scoring.
The cache trial fixes the display ID code and compares streamed
exhaustive scoring with reuse. The control runs cached scoring twice.
All three experiments returned the same two tool digests. Latencies in
milliseconds are medians of process statistics over six alternating
pairs.

| Change                                         | Tool     | A p50 | B p50 | A p95 | B p95 | Paired p50 A/B | Wins |
| ---------------------------------------------- | -------- | ----: | ----: | ----: | ----: | -------------: | ---: |
| [Display IDs](benchmarks/cuda/mcp-prefix.json) | semantic | 55.13 |  4.68 | 63.83 |  5.30 |        11.895× |  6/6 |
| Display IDs                                    | hybrid   | 61.05 |  9.18 | 71.50 | 12.82 |         6.481× |  6/6 |
| [CUDA reuse](benchmarks/cuda/mcp-stream.json)  | semantic | 16.98 |  5.04 | 18.94 |  5.95 |         3.373× |  6/6 |
| CUDA reuse                                     | hybrid   | 20.53 |  9.99 | 25.34 | 15.08 |         2.113× |  6/6 |
| [Unchanged](benchmarks/cuda/mcp-control.json)  | semantic |  4.77 |  4.86 |  5.53 |  5.54 |         0.988× |  1/6 |
| Unchanged                                      | hybrid   |  9.30 |  9.73 | 12.72 | 13.31 |         0.966× |  0/6 |

The first semantic request after initialization includes loading the
model and index. In the cache trial this took 860.75 ms streamed and
861.89 ms cached. The first hybrid request already has a warm encoder
and index. The ratios above apply only to repeated requests in a live
process. The unchanged hybrid result also shows why a small effect can
look consistent on a shared machine.

### Shortlist performance through MCP

The [SciDocs archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scidocs.zip)
from [BEIR](https://github.com/beir-cellar/beir/wiki/Datasets-available)
has 25,657 documents and 4,928 positive judgments for 1,000 test queries.
Only positive labels count. The harness verifies the SHA-256 of the ZIP
and checks the input files against the archive on every run. The BF16
index contains 37,567 chunks and 3,026,227 pooled rows. Its cache bound
of 1,549,728,760 bytes exceeds 512 MiB, so automatic scoring uses the
shortlist. On SciFact the archived harness forced the shortlist on both sides.
Use the same two builds as in the centroid experiment above.

```bash
docs="$work/scidocs.zip"
curl -fL https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scidocs.zip -o "$docs"
python "$bench" replay "$bin" "$snapshot" "$archive" "$root" --mode shortlist --baseline "$old" --pairs 6
large=("$bin" "$snapshot" "$docs" "$work/stdio-scidocs" --dataset scidocs)
python "$bench" prepare "${large[@]}"
python "$bench" replay "${large[@]}" --baseline "$old" --pairs 4
python "$bench" replay "${large[@]}" --baseline-mode shortlist --pairs 2
```

Median process statistics in ms, with the complete JSON response
identical in every pair. Each SciDocs process delivered 10,000 hits per
tool across the judged queries. The control compares forced shortlist with automatic
selection on the same executable.

| Dataset                                                 | Tool     | A p50 | B p50 | A p95 | B p95 | Paired p50 A/B | Wins |
| ------------------------------------------------------- | -------- | ----: | ----: | ----: | ----: | -------------: | ---: |
| [SciFact](benchmarks/cuda/mcp-center-shortlist.json)    | semantic |  7.01 |  4.74 |  9.11 |  5.88 |         1.467× |  6/6 |
| SciFact                                                 | hybrid   | 13.43 | 10.77 | 18.30 | 14.69 |         1.248× |  6/6 |
| [SciDocs](benchmarks/cuda/mcp-scidocs-center.json)      | semantic | 14.40 |  6.97 | 18.61 |  8.82 |         2.087× |  4/4 |
| SciDocs                                                 | hybrid   | 22.62 | 14.58 | 29.37 | 18.22 |         1.551× |  4/4 |
| [SciDocs control](benchmarks/cuda/mcp-scidocs-ctl.json) | semantic |  6.66 |  6.58 |  8.58 |  8.12 |         1.012× |  1/2 |
| SciDocs control                                         | hybrid   | 14.64 | 14.01 | 18.66 | 17.63 |         1.045× |  2/2 |

On SciDocs the semantic shortlist obtained Recall@10 of 0.065083 and
nDCG@10 of 0.071273. Hybrid obtained 0.108967 and 0.105494 respectively.
The speedup preserved these rankings. Corpus choice and the retrieval
policy matter when interpreting the much higher SciFact values.

### Overlap keyword search and limit owner reads

First compare `fd8547b11761` and `a72433963328`. When the encoder is
already on CUDA, run Tantivy on a scoped worker and keep inference on
the caller. Join before reciprocal rank fusion. Check serial and
concurrent results, thread ownership and error precedence. Cold
queries and CPU requests take the serial path. Semantic-only timings
serve as an additional control.

Then compare `a72433963328` and `b83818d35a48`. A single LMDB read
transaction keeps chunk owners and metadata consistent during a
concurrent sync. Visit chunks in score order. Count only distinct
eligible documents and read every tie at the cutoff. A full scan
agreed in 224 cases including shared chunks, stale owners and filters.
The CLI's semantic `--all` still checks every returned chunk.

Use the same local BF16 indexes as above, automatic scoring, and
`--baseline "$old" --pairs N` on replay. Use `--tools search` for
the SciDocs overlap run and the overlap control. Only the controls
omit `--baseline`. Both tools ran for all other comparisons. Each
pair checked the complete responses. Times are in ms.

| Change                                                      | Dataset | Tool     | A p50 | B p50 | A p95 | B p95 | Paired p50 A/B | Wins |
| ----------------------------------------------------------- | ------- | -------- | ----: | ----: | ----: | ----: | -------------: | ---: |
| [Overlap](benchmarks/cuda/mcp-overlap.json)                 | SciFact | hybrid   |  9.64 |  6.02 | 13.84 |  8.29 |         1.623× |  7/8 |
| Overlap                                                     | SciFact | semantic |  4.95 |  5.07 |  5.79 |  5.91 |         0.993× |  3/8 |
| [Overlap](benchmarks/cuda/mcp-scidocs-overlap.json)         | SciDocs | hybrid   | 16.70 | 11.17 | 24.49 | 19.30 |         1.469× |  4/4 |
| [Overlap control](benchmarks/cuda/mcp-overlap-control.json) | SciFact | hybrid   |  5.84 |  5.76 |  7.89 |  7.73 |         1.014× |  2/4 |
| [Owners](benchmarks/cuda/mcp-owners.json)                   | SciFact | semantic |  4.91 |  4.71 |  5.66 |  5.40 |         1.050× |  8/8 |
| Owners                                                      | SciFact | hybrid   |  5.58 |  4.98 |  7.28 |  7.38 |         1.118× |  8/8 |
| [Owners](benchmarks/cuda/mcp-scidocs-owners.json)           | SciDocs | semantic |  6.60 |  6.38 |  7.90 |  7.62 |         1.028× |  4/4 |
| Owners                                                      | SciDocs | hybrid   |  9.32 |  8.28 | 11.80 |  9.95 |         1.135× |  4/4 |
| [Owners control](benchmarks/cuda/mcp-owners-control.json)   | SciFact | semantic |  4.76 |  4.75 |  5.40 |  5.44 |         0.997× |  3/6 |
| Owners control                                              | SciFact | hybrid   |  5.14 |  5.02 |  7.51 |  7.33 |         1.017× |  5/6 |

The hybrid p95 improved in only 2/4 SciDocs overlap pairs and 4/8
SciFact owner pairs. The medians support lower typical latency on this
host. Tail latency needs a separate controlled run.

## Fresh indexing on local storage

The GPU benchmark for indexing in memory omits durable writes. Timing a
real `docbert sync` revealed a separate cost. Each document used to
commit its own LMDB manifest and reverse owners. At `ee70947b45e8` the
indexer commits all manifests and ownership updates from a loaded batch
in one transaction, after successful embedding. This keeps the same
durability settings. It does not make the whole sync atomic. Tests cover
repeated and shared chunks, replacement, and rollback after a later
manifest fails.

Use `a3f200d96f72` as A and `ee70947b45e8` as B. Each process starts
with an empty data directory on local NVMe storage. Register the exact
same source directory on both sides so paths and mtimes agree. Time the
sync command including process start, model load, chunking, embedding,
lexical and semantic indexing and persistence. Exclude collection
registration and verification. Use BF16, the GTE snapshot and six Rayon
threads as for the MCP comparison. The [runner](../scripts/bench-sync.py)
uses Python 3.13 and `lmdb==3.0.0`.

```bash
# root/scifact contains the Markdown files created by bench-mcp.py prepare.
mkdir -p "$work/nvme-tmp"
TMPDIR="$work/nvme-tmp" python scripts/bench-sync.py "$old" "$bin" \
  "$snapshot" "$archive" "$root/scifact" --pairs 4
```

| Session                                                     | A median (s) | B median (s) | Paired A/B | Wins |
| ----------------------------------------------------------- | -----------: | -----------: | ---------: | ---: |
| [During other builds](benchmarks/cuda/sync-io.json)         |        88.07 |        32.57 |     3.068× |  4/4 |
| [Repeat with less disk activity](benchmarks/cuda/sync.json) |        43.72 |        18.38 |     2.392× |  4/4 |

One baseline process in the first session took 220.78 s. Keep that
session visible but use the second run when describing typical latency
on this machine. These are independent medians and the median of paired
ratios. Write latency depends on storage and other activity.

All sixteen syncs matched on the full `plaid.idx` file and serialized
key/value records for every named LMDB table, including 5,183 documents,
5,183 manifests, 9,000 chunk ownership records and 9,000 embeddings.
The checker hashes record lengths and contents in key order, ignoring
physical page layout and transaction IDs. Tantivy segment bytes are
outside this comparison. The MCP measurements check lexical results
through hybrid search.
