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
