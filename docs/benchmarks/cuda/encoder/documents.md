# GTE document encoder trials, 2026-12-23

Keep the current BF16 document path. Packing the final projection
failed the output check. The remaining candidates matched, but their
small gains varied by batch size and trial. The [singleton graph](README.md)
has more evidence for integration. The [fresh-index shape analysis](shapes.md)
explains why that result does not generalize to bulk documents.

## Controlled comparisons

Each cell shows **stock → trial** in milliseconds for an entire
128-document encode, pooling 240 warmed calls per arm. The input has
17,205 valid tokens of varied lengths. It is the deterministic
[`encode_speed` corpus](../../../../crates/docbert-pylate/examples/encode_speed.rs),
separate from the BEIR indexing workload. The batch parameter sets
the token budget. It is not the number of documents timed per call.

Use the median for p50, one-based rank 238 for p99 and the single
slowest call for p100. The paired ratio uses the median of twelve
stock/trial ratios of process medians. Wins count the faster trial
processes. A `base` row compares the unchanged binary against itself.
Each trial runs its own stock arm on the same shared desktop. Compare
across a row, as clock rates and background activity vary.

| Batch | Trial    |          p50 ms |          p99 ms |         p100 ms | Paired |  Wins |
| ----: | -------- | --------------: | --------------: | --------------: | -----: | ----: |
|    64 | base     | 104.65 → 104.54 | 111.77 → 113.08 | 112.73 → 120.67 | 1.004× |  8/12 |
|    64 | edges    | 108.89 → 106.89 | 116.25 → 128.79 | 119.47 → 131.52 | 1.017× | 11/12 |
|    64 | regs     | 109.14 → 108.60 | 116.37 → 115.97 | 117.98 → 117.53 | 1.005× |  7/12 |
|    64 | rot      | 109.47 → 108.99 | 118.83 → 117.06 | 119.71 → 123.91 | 1.009× |  8/12 |
|    64 | combined | 105.95 → 105.14 | 133.50 → 133.88 | 138.22 → 143.97 | 1.007× |  8/12 |
|    64 | warps    | 106.38 → 104.30 | 133.21 → 130.35 | 135.89 → 138.26 | 1.024× |  9/12 |
|    16 | base     | 119.06 → 130.83 | 176.74 → 166.17 | 187.56 → 201.51 | 0.969× |  1/12 |
|    16 | edges    | 116.27 → 115.37 | 129.53 → 156.06 | 140.78 → 161.78 | 1.011× |  9/12 |
|    16 | regs     | 121.02 → 119.74 | 129.72 → 128.62 | 130.82 → 129.53 | 1.018× |  8/12 |
|    16 | rot      | 120.26 → 120.53 | 157.03 → 152.08 | 159.40 → 157.59 | 0.992× |  5/12 |
|    16 | combined | 115.01 → 114.89 | 126.17 → 121.00 | 127.15 → 122.30 | 1.001× |  7/12 |
|    16 | warps    | 120.72 → 119.38 | 128.93 → 127.36 | 135.36 → 129.29 | 1.016× |  9/12 |

The four-warp variant gave the strongest paired median result across
both batch settings, 1.024× and 1.016×. It won 9/12 process pairs at
each size. Its earlier five-repeat trials gave 1.012× and 1.002×.
At batch 64 its slowest call took longer. Packing just the IDs
(`edges`) lowered both medians but raised the observed p99 and p100
at both sizes. Neither result justifies a default change.

The desktop was in use. CPU builds, tests and other background work
overlapped portions of the measurements. The batch-16 control ran last
under heavier load and the same binary differed by about 3% on the
paired metric. Its pooled p50s diverged further. This control shows
how easily run conditions can overwhelm the small differences here.
It does not estimate a confidence interval for the other trials.

## What changed

These are small adaptations of individual techniques in
[Niko1221/Strata at dcdffb052c29](https://github.com/Niko1221/Strata/tree/dcdffb052c29d7268b7ada8e3e761ba32f438170).
The linked patches are **archived experiments for disposable trees**.
They make narrow assumptions about this model and some deliberately
fail parity. None is compiled into the package.

- [`edges`](trials/edges.patch) gathers valid token IDs before
  embedding lookup and restores padding before the final projection.
  [Strata's selective output projection](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/q4lite/q4_engine.cu#L1778-L1796)
  motivated testing where we can safely omit work. GTE must return
  every real token. Its transformer layers already run on packed rows.
- [`regs`](trials/regs.patch) retains rounded residuals in registers
  for LayerNorm at width 768. Each of the 32 threads keeps 24 floats.
  It preserves BF16 addition and the existing F32 reduction order.
  See [Strata's fused normalization](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/ling32/ling32_layers.cu#L1531-L1564)
  and [register reuse](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/nemochonk/nc_kernels.cu#L225-L241).
  [`warps`](trials/warps.patch) also groups four independent rows per
  block, retaining one warp per row.
- [`rot`](trials/rot.patch) specializes the existing paired rotary
  kernel for a packed sequence with 12 heads of width 64, one warp
  per head. See [Strata's head addressing](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/image/te/qwen3vl_te.cu#L114-L146).
  `combined` applies both `regs` and `rot`.

## Why two shortcuts failed

**Dropping padded rows from the projection.** At batch 64 the token
budget splits this corpus into 79 × 241 and 49 × 102 rows. Dense
projection therefore processes 24,037 rows, 6,832 of them padding.
Both [projecting only real tokens](trials/head.patch) and
[keeping both ends packed](trials/packed.patch) passed the first
output check at that size. At batch 16, both changed 99,493 valid
F32 components across all 778 tokens of the last 18 documents. The
maximum absolute error was 0.001909316. Their identical incorrect
dump has SHA-256
`932d40e53f860cf7b8a4491a61638451c1945b918f362c3eb12b7e7f3c2dac07`.

The [projection diagnostic](trials/inspect.patch) compares the same
hidden rows projected with and without padding. The first four
measured batches matched. The last batch shrank from 1,080 rows to
778, changing 22,724 projected components before L2 normalization.
Normalizing gathered stock projections alone produced zero differences.
Normalizing the changed projection reproduced all 99,493 discrepancies.
The diagnostic's returned stock output matched the baseline. This
isolates the numerical change to the smaller projection operation.
The test does not identify a specific internal cuBLAS algorithm.

**Trimming singleton queries.** [Skipping padding](trials/trim.patch)
changed all 43,520 components in 340 valid rows across 32 synthetic
queries, with maximum absolute error 0.004057042. The same failure
persisted after [forcing the variable-length path](trials/vartrim.patch).
The stock and trimmed dump digests are
`6e690d22ea92031eb76df30b55e507d94b4c0aa17a82490dd8c969f229053e86`
and `a5fdd27e7eab26009099d848297d0dfdcda67660de023ff16b42772dd6d650fe`.
The graph experiment keeps all 48 rows through the model.

## Evidence and reproduction

Use the [query trial environment](README.md#correctness-and-sampling)
and stock `649894a86cb5`. Each process warms up with 64 documents.
The timer includes tokenization, encoding and synchronization. Readback
and comparison follow each measurement. Reject changes to lengths,
shapes, embedding bits or zero padding. Every timed comparison uses
12 alternating AB/BA process pairs. This is a CUDA BF16 GTE test on
one RTX 3080 Ti. Agreement here is only a first check for a port.

- [Recorded measurements](trials/documents.json.gz) contain arguments,
  executable hashes, runtime, output digests and process pairs. The
  `full` group retains all **5,760** individual calls at 20 repetitions
  per process. The `pilot` group has 13 comparisons at five repetitions,
  including the initial batch-64 checks of `head` and `packed`. The
  older runner retained only process medians. We exclude that group
  from the percentile table and from release claims.
- The four CUDA kernel variants also matched the synthetic query dump
  and both document dumps. The combined and four-warp builds passed
  five Candle comparison tests each, including special values, views
  and fallback layouts. Compute Sanitizer 13.2 reported zero errors
  or hazards in memcheck, initcheck, racecheck and synccheck for
  those tests. The trials used compute_80 PTX, the stock Nix release
  dependencies and the same `encode_speed` example source in both arms.
- [The offline check](verify_documents.py) recalculates each process
  median, paired result and pooled percentile in the full comparison.
  It checks the pilot summaries, pair order, runtime, binary identities
  and recorded output digests. Re-running the binaries is necessary
  to check the actual output bytes.

```bash
python3 -B docs/benchmarks/cuda/encoder/verify_documents.py
```

To repeat a comparison, use the [local snapshot and build setup](README.md#reproduction).
The Cargo recipe below builds the same source in temporary directories.
The executable hashes can differ. Run serially with the same driver,
toolkit, dtype, checkpoint and thread count. Use the current runner with
the pinned examples. The older example already prints every document
timing. The current runner also retains them in the paired report.

```bash
set -euo pipefail
p="$PWD/docs/benchmarks/cuda/encoder"
tmp=$(mktemp -d)
export HF_HUB_OFFLINE=1 RAYON_NUM_THREADS=6 CUDA_COMPUTE_CAP=80 CUDAFORGE_THREADS=4
if [ -d /run/opengl-driver/lib ]; then
  export LD_LIBRARY_PATH="/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
build_trial() {
  local variant=$1
  local tree="$tmp/$variant"
  mkdir "$tree"
  git archive 649894a86cb5 | tar -xf - -C "$tree"
  local parts=("$variant")
  case "$variant" in
    base) parts=() ;;
    combined) parts=(regs rot) ;;
    vartrim) parts=(trim vartrim) ;;
  esac
  for part in "${parts[@]}"; do
    patch -s -p1 --fuzz=0 -d "$tree" < "$p/trials/$part.patch"
  done
  CARGO_TARGET_DIR="$tree/target" nix develop -c cargo build --locked --release \
    --manifest-path "$tree/Cargo.toml" -p docbert-pylate --features cuda --example encode_speed
  ln -s "$tree/target/release/examples/encode_speed" "$tree/bench"
}
build_trial base
git archive c6322d5fa026 scripts | tar -xf - -C "$tmp"
for v in base edges regs rot combined warps; do
  if [ "$v" != base ]; then build_trial "$v"; fi
  for b in 64 16; do
    python3 -B "$tmp/scripts/bench-cuda.py" documents "$tmp/base/bench" "$tmp/$v/bench" 12 \
      --model "$snapshot" --docs 128 --batch-size "$b" --repeats 20 > "$tmp/d$b-$v.json"
  done
done
```

To reproduce the failures, build `head`, `packed`, `inspect`, `trim` or
`vartrim` using the function above. Run the example directly. Use
`--docs 128 --batch-size 16` for documents and
`--docs 16 --batch-size 64 --queries` for the 32 singleton queries.
Add `--model "$snapshot" --repeats 1 --timed-corpus --dump FILE` to
each invocation. Compare the two files with `cmp`. The
[`Dump` format](../../../../crates/docbert-pylate/examples/encode_speed.rs)
stores three little-endian u64 dimensions, a u32 length per item
and the complete padded F32 tensor. The diagnostic writes counts
to stderr for the warmup followed by the measured corpus.
