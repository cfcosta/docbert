# CUDA encoder experiments, 2026-12-23

These are the original isolated experiments on the BF16 GTE encoder.
For the subsequent implementation, see [query replay and indexing](../embedding/README.md).
See the [release measurements](../../../release-results.md) for the installed
packages and the [Strata review](../../../strata.md) for earlier work.
For bulk encoding, see the [document kernel trials](documents.md)
and [batch shapes in fresh indexes](shapes.md).

## One graph for padded singleton queries

In the prototype, CUDA graph replay lowered the warm single-query
encoder p50 in **46 of 48** process pairs across two
corpora and two rounds. It saved 0.18–0.25 ms per median query. The
slowest SciFact call took longer with replay in both rounds, and the
first call usually cost more. These results motivated the
[automatic replay path](../../../mcp.md#cuda-query-replay).

### Warm latency in the first round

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
Each p100 is an observation on a shared desktop.
It establishes no upper bound on future requests.

### Warm repeat under heavier host load

We repeated both comparisons after the document tests, in reverse
corpus order, with the same executable and sorted query inputs. The
one-minute Linux load average on this 32-thread host went from 42.03
to 89.99 over SciDocs and from 89.99 to 69.73 over SciFact. These
are boundary readings. We did not control the other workloads.

| Test queries                      | Calls per arm |        p50 ms |          p99 ms |         p100 ms |
| --------------------------------- | ------------: | ------------: | --------------: | --------------: |
| [SciFact](scifact-repeat.json.gz) |         3,600 | 2.057 → 1.806 |   5.570 → 6.136 | 14.371 → 17.559 |
| [SciDocs](scidocs-repeat.json.gz) |        12,000 | 2.054 → 1.871 | 12.868 → 10.310 | 46.896 → 35.909 |

At p50, replay won 11/12 pairs on each dataset. Median paired ratios
were 1.136× on SciFact and 1.122× on SciDocs. At p99, replay won 8/12
and 6/12 respectively. The pooled SciFact p99 rose despite the majority
of individual process pairs improving. **Do not claim faster tail
latency** from these results.

### Capture cost

The first call after the stock warmup includes capture in the replay arm.
Each arm has 12 first calls, so p99 and p100 select the same observation.

| First call, ms |           p50 |             p99 |            p100 | Sustained lead, median (range) |
| -------------- | ------------: | --------------: | --------------: | -----------------------------: |
| SciFact        | 2.137 → 5.970 |   2.496 → 7.695 |   2.496 → 7.695 |              14 queries (7–29) |
| SciDocs        | 2.112 → 6.109 |   2.505 → 7.478 |   2.505 → 7.478 |             16 queries (8–592) |
| SciFact repeat | 2.278 → 6.932 |  2.469 → 16.095 |  2.469 → 16.095 |           18.5 queries (4–179) |
| SciDocs repeat | 2.511 → 7.348 | 13.496 → 16.462 | 13.496 → 16.462 |     11/12 pairs led by the end |

Both sides warm the stock encoder once before timing. The first graph
call includes warming constant parameters, capturing, instantiating and
launching the graph. For each pair, sum the timed calls in query order.
The sustained lead starts at the first prefix from which the graph stays
ahead for the rest of that pass. One SciDocs pair took 592 queries.
In the repeat, one pair took 701 queries and another did not end ahead.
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
The probe fails immediately on an unsupported configuration or driver
error. The [implementation](../../../../crates/docbert-pylate/src/query_graph.rs)
keeps the stream, buffers and model references on one worker and retries
the original request eagerly on failure. Its performance and error
handling need separate measurements.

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
- Run 12 alternating AB/BA pairs per corpus twice, plus 12 A/A pairs
  per corpus in the first round. Each process measures two full passes.
  Check the 32-bit length and every F32 component of every returned row,
  retaining all outputs until the pass ends. All **187,200** timed
  calls across comparisons and controls passed, including 62,400 in
  the repeat. The runner checks the eight checkpoint files, archive
  hash, graph dispatch, corpus lengths, byte count and output digest.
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
mkdir "$work/tree" "$work/prototype"
git archive c6322d5fa026 scripts docs/benchmarks/cuda/encoder/measure.py \
  docs/benchmarks/release/builds.json | tar -xf - -C "$work/prototype"
meter="$work/prototype/docs/benchmarks/cuda/encoder/measure.py"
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
  run=(python3 -B "$meter" run "$bin" "$snapshot" "$set" "$work/$set.zip")
  "${run[@]}" "$work/$set-graph.json.gz"
  "${run[@]}" "$work/$set-control.json.gz" --control
done
for set in scidocs scifact; do
  python3 -B "$meter" run "$bin" "$snapshot" "$set" "$work/$set.zip" \
    "$work/$set-repeat.json.gz"
done
python3 -B "$p/measure.py" verify "$work"/*.json.gz
```
