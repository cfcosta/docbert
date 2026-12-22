# Strata techniques for DocBERT

This review uses [Niko1221/Strata at dcdffb052c29](https://github.com/Niko1221/Strata/tree/dcdffb052c29d7268b7ada8e3e761ba32f438170)
on 2026-12-22. The review covers the model families advertised in the
[model list](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/README.md#models),
the build targets and matching source paths. The timings below are from
DocBERT on one RTX 3080 Ti. Strata's generative models were inspected
at source level. Their token rates would measure a different workload.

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
5. Keep local kernels only when a repeatable gain survives the output
   checks. Record higher-level timing separately. A faster stage may move
   total runtime very little. Never multiply results from different tests.

See [timing commands](cuda-audit.md#timing-and-exact-comparisons) for
reproduction. Each linked JSON file includes the exact arguments,
executable hashes, workload and output digest, and every process pair.
Build both versions with the same examples and run them serially.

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
