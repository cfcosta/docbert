# Reproduce the automatic CUDA comparison

Use Bash from the repository root. The offline check reads the pinned
BEIR archives and the raw samples committed alongside this guide. It
does not load a model or require an accelerator.

```bash
set -euo pipefail
export LC_COLLATE=C
study="$PWD/docs/benchmarks/cuda/automatic"
work=$(mktemp -d)
base=https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets
for ds in scifact scidocs; do
  curl -fL "$base/$ds.zip" -o "$work/$ds.zip"
done
(cd "$study" && sha256sum --check SHA256SUMS)
python3 -B "$study/verify.py" "$work" --pooled "$work/pooled.csv" > "$work/latency.csv"
cmp "$work/latency.csv" "$study/latency.csv"
cmp "$work/pooled.csv" "$study/pooled.csv"
python3 -B docs/benchmarks/figure.py automatic "$work/pooled.csv" > "$work/automatic.svg"
cmp "$work/automatic.svg" "$study/automatic.svg"
python3 -B docs/benchmarks/figure.py documents "$work/latency.csv" > "$work/documents.svg"
cmp "$work/documents.svg" "$study/documents.svg"
for ds in scifact scidocs; do
  more=()
  if [[ "$ds" == scifact ]]; then
    more=("$study/release/scifact-bf16-history-repeat.json.gz")
  fi
  python3 -B scripts/check-mcp-results.py --csv "$work/$ds.zip" \
    "$study/release/$ds-bf16-history.json.gz" "${more[@]}" > "$work/$ds.csv"
  cmp "$work/$ds.csv" "$study/release/$ds.csv"
done
python3 -B docs/benchmarks/figure.py scifact "$work/scifact.csv" > "$work/scifact.svg"
cmp "$work/scifact.svg" "$study/release/scifact.svg"
```

The verifier checks process ordering, individual samples, executable
digests, launch counts, vector and score digests, and both fresh indexes.
It recomputes recall and nDCG from saved rankings and BEIR judgments.
The pooled CSV combines individual warm calls from both A/B rounds.
The source column uses Bash brace expansion to name both input files.
Each `lower_p*` column counts the process pairs in which that arm had
a strictly lower value at the given percentile. A tie counts for neither arm.
The last three columns count calls strictly above that arm's pooled
p99, give the largest count from any one process and identify the
first such process. Process numbers start at one and continue across
both rounds.
The other CSV keeps each round and control separate.
The verifier cannot reconstruct a complete MCP response or CUDA vector from a
digest. The following steps exercise those paths on hardware.

### Test the verifier

Run the [negative controls](check_failures.py) on the published data.
The script first requires the original evidence to pass. It then changes
one field at a time in memory and checks for the corresponding failure.
The 32 cases include a substituted binary, skipped launches, incorrect
response digests, a missing timing and a changed p100. A separate check
replaces the second warm round with a copy of the first. The pooled
calculation must reject the duplicate. The files stay unchanged.

```bash
python3 -B "$study/check_failures.py" "$work"
```

## Prepare the builds

We used the [recorded environment](builds.json). The CUDA development
shell supplies the compiler and libraries. Set `snapshot` to the local
GTE-ModernColBERT-v1 snapshot directory with revision
`25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639` as its basename. Use Python
3.12 or newer, `lmdb==3.0.0` for sync and CPU PyTorch for the independent
scorer. Allow space for two release builds and both score exports.

A is the preceding release candidate. B is the automatic implementation.
Use the B revision from the manifest for a historical replay. The
earlier packaged binary came from `ff91a022c1eb`, which has the same Rust
sources and locked dependencies as `c6322d5fa026`. The pre-audit
build uses the earlier sources from `13d1a8e144da` with the same build
concurrency limit in `flake.nix`. Use that build for the full release
comparison and the replacement index.

```bash
export CUDA_COMPUTE_CAP=80 CUDAFORGE_THREADS=4 CARGO_BUILD_JOBS=7
export RAYON_NUM_THREADS=6 HF_HUB_OFFLINE=1
unset DOCBERT_MODEL DOCBERT_EMBEDDING_DTYPE DOCBERT_EMBEDDING_BATCH_SIZE
unset DOCBERT_CUDA_QUERY_GRAPH DOCBERT_PLAID_SEARCH DOCBERT_PLAID_CACHE_MIB
out="$work/results"
mkdir -p "$out"/{adjacent,checks,documents,encoder,mcp,release}
mkdir -p "$work"/{base,historical}
git archive c6322d5fa026 | tar -x -C "$work/base"
git archive 13d1a8e144da | tar -x -C "$work/historical"
cp "$work/base/flake.nix" "$work/historical/"
build_package() {
  nix build "$1" --max-jobs 2 --cores 4 --out-link "$work/$2"
  sha256sum "$work/$2/bin/docbert"
}
build_package "path:$work/base#docbert-cuda" previous
build_package "path:$work/base#docbert" cpu-a
build_package "path:$work/historical#docbert-cuda" history
build_package .#docbert-cuda current
build_package .#docbert cpu-b
old="$work/previous/bin/docbert"
new="$work/current/bin/docbert"
"$new" doctor --json
```

For the separate two-model indexing trial, make a disposable copy
of A with its document worker enabled at model load. Only this copy
and A's original encoder example can request the old implementation.
Keep this package out of all query tests.

```bash
mkdir "$work/worker-probe"
git archive c6322d5fa026 | tar -x -C "$work/worker-probe"
loader=crates/docbert-core/src/model_manager.rs
sed -i '/\.with_batch_size(embedding_batch_size)$/a\                .with_parallel_cuda_batches(true)' \
  "$work/worker-probe/$loader"
test "$(grep -cF '.with_parallel_cuda_batches(true)' "$work/worker-probe/$loader")" -eq 1
build_package "path:$work/worker-probe#docbert-cuda" worker-package
trial="$work/worker-package/bin/docbert"
```

For the on-demand pilot, build the intermediate revision with the
old switch removed. Apply the [trial patch](overlap.patch) only in
that disposable copy. It targets the pinned GTE checkpoint. B also
handles allocation failures and checks for explicit caller streams.

```bash
mkdir "$work/pilot-source"
git archive c28a29e0395a | tar -x -C "$work/pilot-source"
build_package "path:$work/pilot-source#docbert-cuda" single
(cd "$work/pilot-source" && git apply "$study/overlap.patch")
build_package "path:$work/pilot-source#docbert-cuda" pilot
```

The two Cargo builds use the same singleton driver. Copy it into the
old tree **after** building the old package. This removes the driver's
own feature selection. Leave the model code untouched. Use separate
Cargo targets or clean the four workspace crates between builds to
prevent stale executables.

```bash
driver=crates/docbert-pylate/examples/query_replay.rs
cp "$driver" "$work/base/$driver"
for side in a b; do
  tree=$PWD
  if [[ "$side" == a ]]; then tree="$work/base"; fi
  CARGO_TARGET_DIR="$work/target-$side" nix develop -c cargo build \
    --release --locked --features cuda --manifest-path "$tree/Cargo.toml" \
    -p docbert-core -p docbert-pylate --example query_replay \
    --example mcp_scores --example encode_speed
done
a="$work/target-a/release/examples"
b="$work/target-b/release/examples"
sha256sum "$a"/{query_replay,mcp_scores,encode_speed} "$b"/{query_replay,mcp_scores,encode_speed}
```

Run the remaining commands with the CUDA libraries on the runtime
linker path. On NixOS include `/run/opengl-driver/lib`. On the measured
host both builds used the same pinned CUDA 13.2 libraries. Verify the
package selects CUDA and keep the GPU free of other compute work.

## Prepare the fixtures

Use the same absolute source paths throughout a comparison. The
prepared indexes stay read-only during replay. The sync runner uses a
new, empty data directory for every process.

```bash
bench=(python3 -B scripts/bench-mcp.py)
prior=(python3 -B "$work/base/scripts/bench-mcp.py")
declare -A historical=([scifact]="$work/old" [scidocs]="$work/old-large")
declare -A indexes=([scifact]="$work/bf16" [scidocs]="$work/large")
for ds in scifact scidocs; do
  common=("$snapshot" "$work/$ds.zip")
  flags=(--dataset "$ds" --default-model)
  "${bench[@]}" prepare "$old" "${common[@]}" "${indexes[$ds]}" "${flags[@]}"
  "${bench[@]}" prepare "$old" "${common[@]}" "$work/f32-$ds" "${flags[@]}" --dtype f32
  "${bench[@]}" prepare "$work/history/bin/docbert" "${common[@]}" "${historical[$ds]}" "${flags[@]}"
  "${bench[@]}" prepare "$new" "${common[@]}" "$work/fresh-$ds" "${flags[@]}"
done
```

## Record paired measurements

Run each command serially. Keep all observations, including the slowest.
The control compares B with itself. Each command writes one recording.
Pair order alternates AB and BA. `workers.py` must run in the archived
tree because only the archived driver understands the two-model trial.
Its four extra pairs sample GPU memory by process ID outside timing.

```bash
meter=docs/benchmarks/cuda/encoder/measure.py
for size in 64 32 16; do
  (cd "$work/base" && python3 -B "$study/workers.py" "$a/encode_speed" "$snapshot" "$size") \
    | gzip -n -9 > "$out/documents/workers-$size.json.gz"
  python3 -B scripts/bench-cuda.py documents "$a/encode_speed" "$b/encode_speed" 12 \
    --model "$snapshot" --docs 128 --batch-size "$size" --repeats 10 \
    | gzip -n -9 > "$out/documents/encoder-$size.json.gz"
  python3 -B scripts/bench-cuda.py documents "$b/encode_speed" "$b/encode_speed" 4 \
    --model "$snapshot" --docs 128 --batch-size "$size" --repeats 10 \
    | gzip -n -9 > "$out/documents/control-$size.json.gz"
done
python3 -B "$meter" run "$b/query_replay" "$snapshot" scifact-prefixes \
  "$work/scifact.zip" "$out/encoder/scifact-prefixes.json.gz" \
  --baseline "$a/query_replay" --pairs 4
for ds in scifact scidocs; do
  corpus=("$snapshot" "$ds" "$work/$ds.zip")
  python3 -B "$meter" run "$b/query_replay" "${corpus[@]}" \
    "$out/encoder/$ds.json.gz" --baseline "$a/query_replay" --pairs 12
  python3 -B "$meter" run "$b/query_replay" "${corpus[@]}" \
    "$out/encoder/$ds-control.json.gz" --pairs 4
  dir=${indexes[$ds]}
  common=("$snapshot" "$work/$ds.zip" "$dir" --dataset "$ds" --default-model --samples)
  "${bench[@]}" replay "$new" "${common[@]}" --baseline "$old" --pairs 8 \
    | gzip -n -9 > "$out/mcp/$ds.json.gz"
  "${bench[@]}" replay "$new" "${common[@]}" --pairs 4 \
    | gzip -n -9 > "$out/mcp/$ds-control.json.gz"
  sync_args=("$snapshot" "$work/$ds.zip" "$dir/$ds" --dataset "$ds" --default-model --pairs 4)
  python3 -B scripts/bench-sync.py "$old" "$trial" "${sync_args[@]}" \
    | gzip -n -9 > "$out/documents/$ds-workers-sync.json.gz"
  python3 -B scripts/bench-sync.py "$work/single/bin/docbert" "$work/pilot/bin/docbert" "${sync_args[@]}" \
    | gzip -n -9 > "$out/documents/$ds-pilot-sync.json.gz"
  python3 -B scripts/bench-sync.py "$old" "$new" "${sync_args[@]}" \
    | gzip -n -9 > "$out/documents/$ds-sync.json.gz"
  python3 -B scripts/bench-sync.py "$new" "$new" "${sync_args[@]}" \
    | gzip -n -9 > "$out/documents/$ds-control-sync.json.gz"
done
```

After the first SciFact unchanged-binary control moved by more than
the measured gain, we added an independent repeat. Use eight A/B
pairs, reverse the order of the datasets and run the four B/B
control pairs before each comparison.

```bash
for ds in scidocs scifact; do
  sync_args=("$snapshot" "$work/$ds.zip" "${indexes[$ds]}/$ds" --dataset "$ds" --default-model)
  python3 -B scripts/bench-sync.py "$new" "$new" "${sync_args[@]}" --pairs 4 \
    | gzip -n -9 > "$out/documents/$ds-control-repeat-sync.json.gz"
  python3 -B scripts/bench-sync.py "$old" "$new" "${sync_args[@]}" --pairs 8 \
    | gzip -n -9 > "$out/documents/$ds-repeat-sync.json.gz"
done
```

We repeated the warm measurements after the first round showed
variation in the slowest calls, including on the same executable.
Keep the same number of pairs as the first round. Run the controls
first, again reversing the dataset order.

```bash
for ds in scidocs scifact; do
  corpus=("$snapshot" "$ds" "$work/$ds.zip")
  python3 -B "$meter" run "$b/query_replay" "${corpus[@]}" \
    "$out/encoder/$ds-control-repeat.json.gz" --pairs 4
  python3 -B "$meter" run "$b/query_replay" "${corpus[@]}" \
    "$out/encoder/$ds-repeat.json.gz" --baseline "$a/query_replay" --pairs 12
done
for ds in scidocs scifact; do
  common=("$snapshot" "$work/$ds.zip" "${indexes[$ds]}" --dataset "$ds" --default-model --samples)
  "${bench[@]}" replay "$new" "${common[@]}" --pairs 4 \
    | gzip -n -9 > "$out/mcp/$ds-control-repeat.json.gz"
  "${bench[@]}" replay "$new" "${common[@]}" --baseline "$old" --pairs 8 \
    | gzip -n -9 > "$out/mcp/$ds-repeat.json.gz"
done
```

The full release comparison uses a different index for each package.
Run eight pairs on SciFact and four on SciDocs. This comparison cannot
isolate the effect of query replay. The largest cost is the original
SciDocs server, which reads document metadata for each request.
We repeated SciFact with eight more pairs after the host-load monitor
missed two intervals in the first run. The MCP timer ran independently.
Keep the two runs separate and include both in the CSV.

```bash
for ds in scifact scidocs; do
  pairs=8
  if [[ "$ds" == scidocs ]]; then pairs=4; fi
  report="$out/release/$ds-bf16-history.json.gz"
  "${bench[@]}" release "$new" "$snapshot" "$work/$ds.zip" "$work/fresh-$ds" \
    --dataset "$ds" --default-model --samples --pairs "$pairs" \
    --baseline "$work/history/bin/docbert" --baseline-directory "${historical[$ds]}" \
    | gzip -n -9 > "$report"
done
"${bench[@]}" release "$new" "$snapshot" "$work/scifact.zip" "$work/fresh-scifact" \
  --dataset scifact --default-model --samples --pairs 8 \
  --baseline "$work/history/bin/docbert" --baseline-directory "${historical[scifact]}" \
  | gzip -n -9 > "$out/release/scifact-bf16-history-repeat.json.gz"
python3 -B scripts/check-mcp-results.py --csv "$work/scifact.zip" \
  "$out/release/scifact-bf16-history.json.gz" \
  "$out/release/scifact-bf16-history-repeat.json.gz" > "$out/release/scifact.csv"
python3 -B scripts/check-mcp-results.py --csv "$work/scidocs.zip" \
  "$out/release/scidocs-bf16-history.json.gz" > "$out/release/scidocs.csv"
python3 -B docs/benchmarks/figure.py scifact "$out/release/scifact.csv" > "$out/release/scifact.svg"
```

### Compare consecutive requests

The slowest calls clustered in a few processes. To investigate, keep
two MCP servers resident and send the same request to each in turn.
This changes GPU memory use and context switching. Keep these diagnostic
times separate from the single-server measurements. The control uses
the automatic package for both servers. Each pair starts two fresh
servers. The harness checks all responses against the first round.

```bash
for ds in scidocs scifact; do
  fixture=("$snapshot" "$work/$ds.zip" "${indexes[$ds]}" "$out/mcp/$ds.json.gz")
  python3 -B "$study/adjacent.py" "$new" "$new" "${fixture[@]}" \
    | gzip -n -9 > "$out/adjacent/$ds-control.json.gz"
  python3 -B "$study/adjacent.py" "$old" "$new" "${fixture[@]}" \
    | gzip -n -9 > "$out/adjacent/$ds.json.gz"
done
```

## Check outputs and memory independently

Poll the GPU allocation for each encoder process in a separate run.
The probe captures another four pairs of processes per batch size.
It verifies that each process still emitted the same document tensor.

```bash
python3 -B "$study/footprint.py" "$a/encode_speed" "$b/encode_speed" "$snapshot" \
  > "$out/checks/document-memory.json"
```

To isolate changes caused by moving the batch boundaries, compare
the same documents at three batch sizes. For each size the dump
digest must also match the separate memory and timing processes.
The [recorded counts](checks/batches.json) include every valid F32
component. The [script](shapes.py) checks lengths and padding, then
counts differences by document, token and component.

```bash
mkdir "$work/batches"
for size in 64 32 16; do
  "$b/encode_speed" --model "$snapshot" --docs 128 --batch-size "$size" \
    --repeats 5 --timed-corpus --dump "$work/batches/$size.bin" > "$work/batches/$size.json"
done
python3 -B "$study/shapes.py" "$work/batches" > "$out/checks/batches.json"
cmp "$out/checks/batches.json" "$study/checks/batches.json"
```

Both score lists are needed to check the CPU oracle. Only the archived
build can produce the alternate ranking on demand. Its SciFact shortlist
and SciDocs streamed results are correctness references. All measurements
of B use automatic selection. For F32, compare the two CUDA builds to
one another and the two CPU builds to one another. CPU and CUDA use
different candidate sets on the smaller index.

```bash
for ds in scifact scidocs; do
  dir=${indexes[$ds]}
  common=("$snapshot" "$work/$ds.zip" "$dir" --dataset "$ds" --default-model --samples)
  "${prior[@]}" replay "$old" "${common[@]}" --memory | gzip -n -9 > "$out/mcp/$ds-stock.json.gz"
  "${bench[@]}" replay "$new" "${common[@]}" --memory | gzip -n -9 > "$out/mcp/$ds-memory.json.gz"
  mode=shortlist
  if [[ "$ds" == scidocs ]]; then mode=stream; fi
  "${prior[@]}" replay "$old" "${common[@]}" --mode "$mode" \
    | gzip -n -9 > "$out/mcp/$ds-$mode.json.gz"
  for side in a b; do
    exe=$old
    if [[ "$side" == b ]]; then exe=$new; fi
    fixture=("$snapshot" "$work/$ds.zip" "$work/f32-$ds" --dataset "$ds" --default-model --dtype f32)
    "${bench[@]}" replay "$exe" "${fixture[@]}" --samples | gzip -n -9 > "$out/mcp/$ds-f32-$side.json.gz"
    "${bench[@]}" cpu-policy "$work/cpu-$side/bin/docbert" "${fixture[@]}" \
      > "$out/checks/$ds-cpu-$side.json"
  done
  short="$out/mcp/$ds-shortlist.json.gz"
  all="$out/mcp/$ds-memory.json.gz"
  if [[ "$ds" == scidocs ]]; then short=$all; all="$out/mcp/$ds-stream.json.gz"; fi
  OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
    python3 -B scripts/check-mcp-scores.py "$b/mcp_scores" "$work/$ds.zip" \
    "$dir" "$short" "$all" --compare-eager "$a/mcp_scores" > "$out/checks/$ds-scores.json"
done
DOCBERT_CUDA_QUERY_GRAPH=0 DOCBERT_PLAID_SEARCH=shortlist DOCBERT_PLAID_CACHE_MIB=0 \
  python3 -B scripts/check-mcp-reload.py "$new" "$snapshot" "$work/scifact.zip" \
    "$work/bf16" "$work/old" --queued > "$out/checks/reload.json"
```

The last command sets obsolete values deliberately. The server must use
the cached index, replay every eligible query and return an error while
the file is missing. A server that still honors those values fails.

### Exercise the low-memory paths

Use a disposable copy of B for this correctness check. The
[patch](headroom.patch) raises only the three free-memory thresholds
to the maximum unsigned machine word. It leaves the cache size budget,
matrix shapes, kernels and choice of candidates unchanged. This
simulates failing the memory checks without actually exhausting
the GPU. Use the regular binary for every timing comparison.

```bash
mkdir "$work/thresholds"
git archive 16f41575f34a | tar -x -C "$work/thresholds"
(cd "$work/thresholds" && git apply "$study/headroom.patch")
build_package "path:$work/thresholds#docbert-cuda" pressure
python3 -B "$study/headroom.py" "$work/pressure/bin/docbert" "$snapshot" "$work" "$out" \
  > "$out/checks/headroom.json"
```

The [probe](headroom.py) compares full MCP response digests for both
datasets, requires one failed recording per server and checks every
subsequent dispatch. On SciFact it also performs a fresh sync. The
number of paired batches must be zero, and all table digests, transfer
counts and index bytes must match B.

## Check stale launch settings and F32 near ties

The migration test calls the packaged server with old settings that
would have prohibited replay, forced a shortlist on SciFact and forced
exhaustive scoring on SciDocs. The normal benchmark removes those
variables for historical builds, so this test uses the replay function
directly. Check the [stored launch counts and digests](checks/stale.json).

```bash
python3 -B "$study/stale.py" "$new" "$snapshot" "$work" > "$out/checks/stale.json"
python3 -B "$study/cross.py" "$work/cpu-a/bin/docbert" "$old" "$snapshot" \
  "$work/scidocs.zip" "$work/f32-scidocs" "$out" \
  | gzip -n -9 > "$out/checks/scidocs-f32.json.gz"
```

The strict cross-device check below is expected to **fail** on this
hardware with F32 at query `503f81cce1…`. It compares independent
encoders and scoring implementations. This is separate from comparing
two builds on the same device. The diagnostic above checks membership,
records both scores in CPU rank order and retains the CUDA ranks. Each
capture must match the corresponding package's digest.

```bash
if "${bench[@]}" cpu-policy "$work/cpu-a/bin/docbert" "$snapshot" \
    "$work/scidocs.zip" "$work/f32-scidocs" --default-model --dataset scidocs \
    --dtype f32 --compare-cuda "$old" 2>"$work/cross.log"; then
  echo "The cross-device mismatch did not reproduce" >&2
  exit 1
fi
grep -F 'different rankings or metadata for 503f81cce1' "$work/cross.log"
```

Use the [original model environment](../../../cuda-audit.md#independent-encoder-reference)
for `margins.py` and `reference.py`. We used Python 3.13.5, PyTorch 2.6.0+cpu,
Transformers 4.48.2, tokenizers 0.21.4, NumPy 2.2.6 and safetensors 0.8.0.
Keep CUDA visible to the standalone Rust CUDA program. Append this probe
only in the disposable archived tree. Only opaque IDs and numeric results
go into the release archive.

```bash
cp "$study/tie.rs" "$work/base/crates/docbert-core/examples/tie.rs"
for device in cpu cuda; do
  features=()
  if [[ "$device" == cuda ]]; then features=(--features cuda); fi
  CARGO_TARGET_DIR="$work/target-a" nix develop -c cargo build --locked \
    --release --manifest-path "$work/base/Cargo.toml" -p docbert-core \
    --example tie "${features[@]}"
  cp "$a/tie" "$work/tie-$device"
done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 -B "$study/margins.py" "$work/cpu-a/bin/docbert" "$old" \
  "$work/tie-cpu" "$work/tie-cuda" "$snapshot" "$work/scidocs.zip" \
  "$work/f32-scidocs" "$out/checks/scidocs-f32-summary.json" \
  > "$out/checks/scidocs-f32-margins.json"
```

## Compare with the original encoder

Keep the two passes in each driver. The second checks that every output
still matches the first pass. Save the resulting bytes from both builds
for the original checkpoint comparison.

```bash
for ds in scifact scidocs; do
  PYTHONPATH=scripts python3 -B - "$work" "$ds" <<'PY'
import json, sys
from pathlib import Path
from scifact import read_archive

work, ds = Path(sys.argv[1]), sys.argv[2]
_, queries, judgments = read_archive(work / f"{ds}.zip", ds)
(work / f"{ds}-texts.json").write_text(json.dumps([queries[k] for k in sorted(judgments)]))
PY
  "$a/query_replay" "$snapshot" "$work/$ds-texts.json" "$work/$ds-eager.bin" > "$work/$ds-a.json"
  "$b/query_replay" "$snapshot" "$work/$ds-texts.json" "$work/$ds-graph.bin" > "$work/$ds-b.json"
  cmp "$work/$ds-eager.bin" "$work/$ds-graph.bin"
done
CUDA_VISIBLE_DEVICES="" python3 -B "$study/../embedding/reference.py" "$snapshot" "$work" \
  > "$out/checks/reference.json"
```

### Check full-width inputs and document order

For a targeted check of the width change use the first 512 SciFact
papers with at least 640 characters. Interleave the first 300 prefixes
with the judged queries to vary the valid key count on every request.
The [recorded digests](checks/widths.json) include lengths and every
returned F32 row. The driver compares two complete passes.

```bash
PYTHONPATH=scripts python3 -B - "$work" <<'PY'
import json, sys
from pathlib import Path
from scifact import read_archive

work = Path(sys.argv[1])
docs, queries, judged = read_archive(work / "scifact.zip", "scifact")
wide = [docs[k][:640] for k in sorted(docs) if len(docs[k]) >= 640][:512]
mixed = [s for pair in zip(wide, (queries[k] for k in sorted(judged))) for s in pair]
for name, texts in (("wide", wide), ("mixed", mixed)):
    (work / f"{name}.json").write_text(json.dumps(texts))
PY
for set in wide mixed; do
  "$a/query_replay" "$snapshot" "$work/$set.json" "$work/$set-a.bin" > "$work/$set-a.json"
  "$b/query_replay" "$snapshot" "$work/$set.json" "$work/$set-b.bin" > "$work/$set-b.json"
  cmp "$work/$set-a.bin" "$work/$set-b.bin"
done
PYTHONPATH=scripts python3 -B - "$work" "$a" "$b" <<'PY' > "$out/checks/widths.json"
import json, sys
from pathlib import Path
from bench_fixture import digest, read_report

work, a, b = map(Path, sys.argv[1:])
checks = {"archive": digest(work / "scifact.zip"),
          "binaries": {"a": digest(a / "query_replay"), "b": digest(b / "query_replay")}}
for name in ("wide", "mixed"):
    x, y = (read_report(work / f"{name}-{side}.json") for side in "ab")
    assert x["lengths"] == y["lengths"] and x["launches"] == 0
    lengths = y["lengths"]
    dump = work / f"{name}-b.bin"
    checks[name] = {"queries": len(lengths), "width_48": lengths.count(48),
                    "tokens": sum(lengths), "launches": y["launches"],
                    "bytes": dump.stat().st_size, "dump_sha256": digest(dump)}
print(json.dumps(checks, indent=2))
PY
```

To check the remaining precision choices, compare the example
dumps at fixed precision. Use 65 documents at batch 31 for a partial
last batch. The driver runs each document case twice and checks
finiteness, lengths, padding and each returned bit. The query case
captures 32 single calls after warmup. The [nine hashes](checks/compatibility.txt)
cover the shape, lengths and full F32 data including padding.

```bash
mkdir -p "$work/compatibility"
(
  cd "$work/compatibility"
  for dtype in bf16 f32 f16; do
    for input in varied uniform queries; do
      name="$dtype-$input"
      flags=(--docs 65 --batch-size 31)
      if [[ "$input" == queries ]]; then flags=(--docs 3 --queries); fi
      if [[ "$input" == uniform ]]; then flags+=(--uniform); fi
      args=(--model "$snapshot" --dtype "$dtype" --repeats 2 --timed-corpus)
      "$a/encode_speed" "${args[@]}" "${flags[@]}" --dump a.bin > "$name-a.json"
      "$b/encode_speed" "${args[@]}" "${flags[@]}" --dump "$name.bin" > "$name-b.json"
      cmp a.bin "$name.bin"
      sha256sum "$name.bin"
    done
  done
) > "$out/checks/compatibility.txt"
cmp "$out/checks/compatibility.txt" "$study/checks/compatibility.txt"
```

Use the package's own tests for graph lifetime, failures, prompt handling
and restoration of caller order. The document cases encode 129 inputs in
both orders. They check lengths, every component, nonempty valid rows
and zero padding. Run each document size in its own process for
`initcheck` so the tool releases its tracking memory between cases.
Check both the test count and the sanitizer's error count. The sanitizer
can print zero errors when a test has failed during allocation.

```bash
pt=$(CARGO_TARGET_DIR="$work/target-b" nix develop -c cargo test \
  -p docbert-pylate --locked --release --features cuda --lib --no-run --message-format=json \
  | python3 -c 'import json,sys
print(next(r["executable"] for r in map(json.loads,sys.stdin) if r.get("executable")))')
DOCBERT_MODEL="$snapshot" compute-sanitizer --tool memcheck --error-exitcode 99 \
  "$pt" query_graph sorted_batches document_stream --include-ignored --test-threads=1
for tool in initcheck synccheck; do
  for group in sorted_batches::batch_{16,32,64} query_graph::tests document_stream::tests; do
    DOCBERT_MODEL="$snapshot" compute-sanitizer --tool "$tool" --error-exitcode 99 \
      "$pt" "$group" --include-ignored --test-threads=1
  done
done
```

### Alternate queries and documents on several threads

Run the [mixed workload](interleave.rs) with one and six Rayon
threads. The same model records a query before the first pair of
document batches. It then moves between the caller, a new OS
thread and a Rayon pool, using six different input shapes.
One exceeds the token budget for parallel execution.
The probe compares each output to an independent encoder on an
explicit CUDA stream. It keeps the first output alive past the last
call and checks it again after dropping the encoder.

```bash
mkdir "$work/interleave"
git archive 16f41575f34a | tar -x -C "$work/interleave"
cp "$study/interleave.rs" "$work/interleave/crates/docbert-pylate/examples/"
CARGO_TARGET_DIR="$work/target-mix" nix develop -c cargo build --release --locked \
  --manifest-path "$work/interleave/Cargo.toml" -p docbert-pylate --features cuda --example interleave
for n in 1 6; do
  RAYON_NUM_THREADS="$n" "$work/target-mix/release/examples/interleave" "$snapshot" > "$work/mix-$n.json"
done
python3 -B - "$work" <<'PY' > "$out/checks/interleave.json"
import json, sys
from pathlib import Path
print(json.dumps([json.loads(Path(sys.argv[1], f"mix-{n}.json").read_text()) for n in (1, 6)], indent=2))
PY
```

### Check the application and the benchmark tools

The [test counts](checks/validation.json) exclude repeated tests
under [Compute Sanitizer](checks/sanitizer.txt) and installed packages.
For a full run, cache all integration-test models first, including
`lightonai/answerai-colbert-small-v1` at
`e507cd12947a2b4b52201d150967df3c19a90590`. Run that test separately
with `DOCBERT_MODEL` unset. The published CPU total combines the
default suite with eleven normally ignored tests. The following
commands combine the first ten of those with the default suite.
For the Python tests, run the last command in an environment with
PyTorch. The default Python on the development shell's path lacks
that dependency on the measurement host.

```bash
for backend in cpu cuda; do
  options=(--locked --workspace)
  if [[ "$backend" == cuda ]]; then
    options+=(--features cuda --release)
    export CARGO_TARGET_DIR="$work/target-b"
  else
    export CARGO_TARGET_DIR="$work/target-cpu"
  fi
  nix develop -c cargo clippy "${options[@]}" --all-targets -- -D warnings
  DOCBERT_MODEL="$snapshot" nix develop -c cargo test "${options[@]}" -- \
    --include-ignored --test-threads=1 --skip answerai_colbert_small_v1_test
  nix develop -c cargo test "${options[@]}" -- \
    answerai_colbert_small_v1_test --ignored --test-threads=1
done
nix develop -c cargo test --workspace --locked --release --features cuda --examples
CUDA_VISIBLE_DEVICES="" python3 -B -m unittest discover -s scripts -p 'test_*.py'
```

For installed smoke tests we passed the absolute package path in
`CARGO_BIN_EXE_docbert` to the
compiled `cli_smoke` and `mcp_stdio` test executables. Run the latter
with `DOCBERT_MODEL="$snapshot"` and `--include-ignored`. Keep
`DOCBERT_MODEL` unset for `cli_smoke`. We tested the CPU package, the
CUDA package at BF16 and F32, and the CUDA package with
`CUDA_VISIBLE_DEVICES=""`. In all four cases we set
`DOCBERT_PLAID_SEARCH=shortlist`, `DOCBERT_PLAID_CACHE_MIB=0` and
`DOCBERT_CUDA_QUERY_GRAPH=0` to check upgrades.

## Verify fresh measurements

Build a separate manifest from the local executables. This checks the
snapshot and both archives against the published hashes, then writes
only the fields needed to validate a new recording. Keep the
[original machine and toolchain details](builds.json) with the original
results. Record your own if publishing new measurements. The verifier
requires the same reference package and the same output digests. A
changed compiler, library or model can invalidate the comparison.

```bash
PYTHONPATH=scripts python3 -B - "$work" "$out" "$a" "$b" "$snapshot" "$study" <<'PY'
import json, sys
from pathlib import Path
from bench_fixture import digest, read_report

work, out, a, b, model, study = map(Path, sys.argv[1:])
previous = read_report(study / "builds.json")
manifest = {"model": previous["model"], "archives": previous["archives"]}
assert model.name == manifest["model"]["model"]
for path, sha in manifest["model"]["model_files"].items():
    assert digest(model / path) == sha
for ds, sha in manifest["archives"].items():
    assert digest(work / f"{ds}.zip") == sha
for arm, pkg, examples in (("a", "previous", a), ("b", "current", b)):
    manifest[arm] = {
        "docbert": digest(work / pkg / "bin/docbert"),
        "cpu": digest(work / f"cpu-{arm}/bin/docbert"),
        **{name: digest(examples / name) for name in ("query_replay", "encode_speed", "mcp_scores")},
    }
for item in ("history", "single", "pilot", "pressure"):
    manifest[item] = digest(work / item / "bin/docbert")
manifest["sources"] = {"overlap_patch_sha256": digest(study / "overlap.patch"),
                       "interleave_sha256": digest(study / "interleave.rs")}
manifest["two_model_trial"] = {"docbert": digest(work / "worker-package/bin/docbert")}
(out / "builds.json").write_text(json.dumps(manifest, indent=2) + "\n")
PY
python3 -B "$study/verify.py" "$work" --root "$out" --pooled "$out/pooled.csv" > "$out/latency.csv"
python3 -B docs/benchmarks/figure.py automatic "$out/pooled.csv" > "$out/automatic.svg"
python3 -B docs/benchmarks/figure.py documents "$out/latency.csv" > "$out/documents.svg"
```
