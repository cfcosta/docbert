# CUDA encoder experiments, 2026-12-23

These are isolated experiments on the BF16 GTE encoder. No change here
affects the installed MCP server. See the [release measurements](../../../release-results.md)
for that package and the [Strata review](../../../strata.md) for earlier work.
For bulk encoding, see the [document kernel trials](documents.md)
and [batch shapes in fresh indexes](shapes.md).

## One graph for padded singleton queries

The next change worth integrating is CUDA graph replay for a warm
single-query encoder. It reduced p50 and p99 on both corpora. The
slowest SciFact call took longer with replay. Capturing the graph also
made the first call slower in every trial.

### Warm latency

Each cell shows **stock → replay** in milliseconds, pooling all individual
calls in the second pass. For controls, both sides use stock. The timer
includes tokenization, GPU work, independent output storage and
synchronization. It excludes model loading, readback for comparison,
retrieval and MCP.

| Test queries                               | Calls per arm |           p50 |           p99 |           p100 |
| ------------------------------------------ | ------------: | ------------: | ------------: | -------------: |
| [SciFact](scifact-graph.json.gz)           |         3,600 | 2.000 → 1.758 | 2.401 → 2.213 |  3.094 → 6.013 |
| [SciDocs](scidocs-graph.json.gz)           |        12,000 | 1.994 → 1.758 | 2.602 → 2.348 | 24.666 → 4.232 |
| [SciFact control](scifact-control.json.gz) |         3,600 | 2.078 → 2.012 | 4.345 → 2.470 |  8.846 → 8.304 |
| [SciDocs control](scidocs-control.json.gz) |        12,000 | 1.965 → 1.964 | 2.378 → 2.401 |  3.046 → 2.771 |

Replay saved about 0.24 ms per median query. In each corpus, 12/12
process pairs improved at p50 and 11/12 at p99. Paired p50 speedups
were 1.145× and 1.134×, against 1.010× and 1.001× in the two controls.
The control arms had different outliers even with identical code.
The p100 in each column is an observation on a shared desktop.
It establishes no upper bound on future requests.

### Capture cost

The first call after the stock warmup includes capture in the replay arm.
Each arm has 12 first calls, so p99 and p100 select the same observation.

| First call, ms |           p50 |           p99 |          p100 | Sustained lead, median (range) |
| -------------- | ------------: | ------------: | ------------: | -----------------------------: |
| SciFact        | 2.137 → 5.970 | 2.496 → 7.695 | 2.496 → 7.695 |              14 queries (7–29) |
| SciDocs        | 2.112 → 6.109 | 2.505 → 7.478 | 2.505 → 7.478 |             16 queries (8–592) |

Both sides warm the stock encoder once before timing. The first graph
call includes warming constant parameters, capturing, instantiating and
launching the graph. For each pair, sum the timed calls in query order.
The sustained lead starts at the first prefix from which the graph stays
ahead for the rest of that pass. One SciDocs pair took 592 queries.
This is sensitive to desktop activity and query order. The reports retain
the entire initial pass and the warm pass separately.

### Why this works

Strata's [Q4 engine](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/q4lite/q4_engine.cu#L2274-L2306)
captures repeated GPU work and reuses addresses for
[each slot](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/q4lite/q4_engine.cu#L304-L332).
Our [experiment](replay.rs) keeps GTE's 48 query positions, 22 layers,
bidirectional attention and BF16 rounding. It refreshes the token IDs,
mask and key end offset on the GPU for each request. One sequence starts
at row zero, so the key and value strides stay fixed. FlashAttention reads
the true prefix length. At this width GTE's local window covers every
key. The unmasked 48-token case keeps the stock path, once per corpus.
Each replay copies the output into independent storage before trimming.

This uses one per-thread stream and one model in one process. A trial
on a separate explicit stream hit `CUDA_ERROR_STREAM_CAPTURE_ISOLATION`.
A production port needs ownership of the stream, buffers and model for
the graph lifetime, a fallback when capture fails, and tests for model
reloads, concurrent requests and memory pressure. Measure the impact on
the MCP cache budget and full tool latency before enabling it. The probe
fails immediately on an unsupported configuration or driver error.

### Correctness and sampling

- Use the [pinned machine and model](../../release/builds.json), CUDA 13.2,
  cuBLASLt 130403, RTX 3080 Ti, six Rayon threads and code at
  `649894a86cb5`. The encoder matches `b4d6c3e84a72`. We used the Nix
  build's release dependencies and compiled the probe with Rust 1.100.0
  at optimization level 3. The disposable Cargo build below is an
  alternative way to run the same source. Its executable hash can differ.
- Read each BEIR test set by sorted query ID. The pinned tokenizer
  independently reproduced all 6,456 SciFact tokens (36 lengths) and
  17,491 SciDocs tokens (39 lengths). Process each query separately.
- Run 12 alternating AB/BA pairs per corpus plus 12 A/A pairs. Each
  process measures two full passes. Check the 32-bit length and every
  F32 component of every returned row, retaining all outputs until the
  pass ends. All 124,800 timed calls across both comparisons and controls
  passed. The runner checks the eight checkpoint files, archive hash,
  graph dispatch, corpus lengths, byte count and output digest.
- For each arm and pass, pool individual call times. Report the median
  (p50), nearest-rank p99 (one-based rank `ceil(0.99 × n)`) and slowest
  observed call (p100). For pair counts and speedups, compare the same
  statistic within each process pair and take the median of the twelve
  A/B ratios. The JSON also retains the earlier per-process summaries.
- An extra 104 inputs covered every output length from 3 to 48, including
  repeated lengths, Unicode, blank and overlong text. Compute Sanitizer
  13.2 memcheck found zero errors. Deliberately omitting the input ID
  refresh changed the digest, even with the mask and lengths refreshed.
  This catches a graph that keeps encoding an earlier query.

### Reproduction

Run from the repository root. The offline command recalculates the
summaries and verifies the recorded dispatch, counts, order, digests
and sustained leads. Recomputing embeddings requires the GPU run.

```bash
p=docs/benchmarks/cuda/encoder
python3 -B "$p/measure.py" verify "$p"/*.json.gz
```

Prepare a local GTE `snapshot` as in the [release setup](../../release/README.md#build-and-prepare).
Use Python 3.11 or newer and the [CUDA build environment](../../../cuda-audit.md#test-environment).
Use a disposable tree so the example can call the encoder's private
operations without changing the public API. Run one GPU process at a time.

```bash
p="$PWD/docs/benchmarks/cuda/encoder"
work=$(mktemp -d)
mkdir "$work/tree"
git archive 649894a86cb5 | tar -xf - -C "$work/tree"
crate="$work/tree/crates/docbert-pylate"
cp "$p/replay.rs" "$crate/src/replay.rs"
printf '\n#[path = "replay.rs"]\npub mod replay;\n' >> "$crate/src/modernbert.rs"
echo 'fn main() { docbert_pylate::modernbert::replay::run() }' > "$crate/examples/replay.rs"
export CARGO_TARGET_DIR="$work/target" CUDA_COMPUTE_CAP=80 CUDAFORGE_THREADS=4
export HF_HUB_OFFLINE=1 RAYON_NUM_THREADS=6
if [ -d /run/opengl-driver/lib ]; then
  export LD_LIBRARY_PATH="/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
nix develop -c cargo build --release --locked --features cuda -p docbert-pylate \
  --manifest-path "$work/tree/Cargo.toml" --example replay
bin="$work/target/release/examples/replay"
for set in scifact scidocs; do
  curl -fL "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$set.zip" \
    -o "$work/$set.zip"
  run=(python3 -B "$p/measure.py" run "$bin" "$snapshot" "$set" "$work/$set.zip")
  "${run[@]}" "$work/$set-graph.json.gz"
  "${run[@]}" "$work/$set-control.json.gz" --control
done
python3 -B "$p/measure.py" verify "$work"/*.json.gz
```
