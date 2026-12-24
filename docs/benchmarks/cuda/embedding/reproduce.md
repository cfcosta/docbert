# Reproduce the embedding and indexing measurements

Run from the repository root with Bash. The [study](README.md) describes
the workloads, which comparisons support release claims and where they
fall short. The [manifest](builds.json) identifies the binaries used for
the recorded runs. A new build can have a different hash.

## Check the evidence without a GPU

Use the two original BEIR archives. The verifier checks the hashes, sizes
and judgments from [scifact.py](../../../../scripts/scifact.py). It reads
the per-call observations, recomputes percentiles and compares digests
against the preceding encoder and [packaged MCP results](../../release/README.md).
The check uses the Python standard library. It does not run inference.
We used Python 3.13.5 for the reports. The scoring script uses
`itertools.batched` and needs Python 3.12 or newer.

```bash
set -euo pipefail
export LC_COLLATE=C
study="$PWD/docs/benchmarks/cuda/embedding"
work=$(mktemp -d)
base=https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets
for ds in scifact scidocs; do
  curl -fL "$base/$ds.zip" -o "$work/$ds.zip"
done
(cd "$study" && sha256sum --check SHA256SUMS)
python3 -B "$study/report.py" "$work" > "$work/latency.csv"
cmp "$work/latency.csv" "$study/latency.csv"
python3 -B docs/benchmarks/figure.py embedding "$work/latency.csv" > "$work/embedding.svg"
cmp "$work/embedding.svg" "$study/embedding.svg"
for ds in scifact scidocs; do
  python3 -B "$study/transfer.py" "$ds" "$study/index/$ds"-transfer*.json.gz
done
python3 -B "$study/../encoder/measure.py" verify "$study/encoder/"*.json.gz
```

The [latency CSV](latency.csv) uses milliseconds throughout, including
for the complete syncs reported in seconds in the study. A is the
reference and B is the candidate unless the filename contains
`control`, when both use the reference. In the transfer probes the
measurement column names both methods in order. The individual MCP
memory runs have one arm. The first call is part of the initial
encoder pass or the MCP warmups. The SciDocs rows labeled `search`
with a query ID select one specific request from each hybrid pass
in sorted judgment order. This lets us revisit the slowest request
from the initial replay run. These observations also appear in the
full distributions. Avoid counting them twice.

Count only the named measurements to reproduce the warm-call totals.
This includes both arms, the unchanged-build controls and the single
MCP memory and policy checks. Repeating a query adds timing samples
but does not add relevance judgments.

```bash
python3 -B - "$work/latency.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as stream:
    rows = list(csv.DictReader(stream))
def calls(*metrics):
    return sum(int(r["samples"]) for r in rows if r["measurement"] in metrics)
assert calls("encoder warm") == 93600
assert calls("semantic_search", "search") == 126200
PY
```

### Check that the verifier catches changes

We changed copies of the reports in memory one field at a time. On
each corpus the verifier rejected a missing packed submission, a missing
flag byte, fewer embedding records, an altered p100 with p50 untouched,
the same executable on both sides of a packing comparison, a missing
score in the error histogram and a graph run marked as eager. These
checks exercise the measurement code separately from CUDA. On the
batch 64 document run we also changed the checkpoint ID, reduced
the number of verified repetitions and deleted one timed observation
in three separate trials. The verifier rejected all three.

For example, change only the slowest reported time. The verifier should
still be able to recompute every timing from the individual pairs and
reject the altered summary.

```bash
PYTHONPATH="$study" python3 -B - <<'PY'
from report import HERE, RELEASE, read_report, shapes, sync_samples
for ds in shapes:
    run = read_report(HERE / f"index/{ds}-sync.json.gz")
    ref = read_report(RELEASE / f"{ds}-bf16-history.json.gz")
    list(sync_samples(run, ref, shapes[ds]))
    run["summary"]["latency"]["b"]["p100_ms"] -= 1
    try:
        list(sync_samples(run, ref, shapes[ds]))
    except ValueError as e:
        assert str(e) == "sync timings"
    else:
        raise RuntimeError(f"accepted a changed p100 on {ds}")
PY
```

### Host activity

Run the programs serially. The [host samples](checks/load.csv.gz)
identify each workload by its recording path. Times are relative to
the command, including setup and output checks. The first two encoder
comparisons, first two transfer probes and preliminary Cargo sync have
only one-minute load averages from `uptime` at the beginning and end.
Those measurements overlapped host build activity. Empty columns
mean no sample was taken for that field.

For the other measurements we took a sample before starting the
command, approximately every five seconds while it ran and at the
end. These commands read the same counters on Linux. Use the one-minute
load average and the 60-second `some` average for CPU pressure.
Starting with the resumed SciFact sync control, we also recorded
the 60-second I/O pressure average to track storage contention.
GPU 0 figures cover the whole board. They cannot attribute a delay to
a particular program. The separate MCP memory probes use the server PID.

```bash
cut -d' ' -f1 /proc/loadavg
awk '/^some / {print $3}' /proc/pressure/cpu
awk '/^some / {print $3}' /proc/pressure/io
nvidia-smi -i 0 \
  --query-gpu=memory.used,power.draw,utilization.gpu,temperature.gpu,clocks.sm \
  --format=csv,nounits,noheader
```

When an interactive GPU workload started, we stopped our measurements
and discarded incomplete runs. Repeat a stopped command in full,
including warmup and controls. Retain all outliers from completed runs.

## Build isolated executables

These comparisons used a build that could select either implementation
at runtime. The current server chooses automatically. Use the archived
drivers below to reproduce the original comparison, including the
controls and forced search modes.

Use the [release setup](../../release/README.md#build-and-prepare) for the
Nix environment, local `snapshot` and driver. Use the GTE snapshot directory
named `25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639`. Keep the two ZIPs and
the same `work` and `study` from the first block. Use Python with
`lmdb==3.0.0` for fresh syncs. The score check also needs NumPy and CPU
PyTorch. Run a single GPU workload at a time.

Use separate source trees for the three versions. Keep separate Cargo
targets or clean the four workspace crates when switching source trees.
Reusing the same workspace package artifacts can silently compare an
executable with itself. The recorded runs used release builds, compute 80,
six Rayon threads, the default BF16 encoder and the toolkit pinned in the
flake. To repeat with a warm Cargo cache, add `--offline` to Cargo.

```bash
export CUDA_COMPUTE_CAP=80 CUDAFORGE_THREADS=4 CARGO_BUILD_JOBS=7
export HF_HUB_OFFLINE=1 RAYON_NUM_THREADS=6
unset DOCBERT_MODEL DOCBERT_EMBEDDING_DTYPE DOCBERT_EMBEDDING_BATCH_SIZE
unset DOCBERT_CUDA_QUERY_GRAPH DOCBERT_PLAID_CACHE_MIB DOCBERT_PLAID_SEARCH
if [ -d /run/opengl-driver/lib ]; then
  export LD_LIBRARY_PATH="/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
out="$work/results"
mkdir -p "$out"/{encoder,index,mcp,checks}
for spec in base:001cbd71101d graph:f74070b71395 packed:ff91a022c1eb; do
  name=${spec%:*}
  tree="$work/$name"
  mkdir -p "$tree"
  git archive "${spec#*:}" | tar -xf - -C "$tree"
  nix build "path:$tree#docbert-cuda" --max-jobs 2 --cores 4 \
    --no-link --print-out-paths > "$work/$name.path"
  exe=$(cat "$work/$name.path")/bin/docbert
  "$exe" doctor --json
  sha256sum "$exe"
  extra=()
  if [ "$name" != base ]; then extra=(--example query_replay); fi
  CARGO_TARGET_DIR="$tree/target" nix develop -c cargo build \
    --manifest-path "$tree/Cargo.toml" --locked --release --features cuda \
    -p docbert -p docbert-pylate -p docbert-core --bin docbert \
    --example encode_speed --example index_speed --example mcp_scores "${extra[@]}"
done
plain="$work/base/target/release"
dense="$work/graph/target/release"
candidate="$work/packed/target/release"
prior=$(cat "$work/graph.path")/bin/docbert
current=$(cat "$work/packed.path")/bin/docbert
```

## Prepare the exact workloads

Use the same path for both arms of each sync comparison. The literal
default model ID enters chunk IDs. `prepare` creates a symlink to the
snapshot, checks the archive and writes a manifest with the index hash.
The older pre-audit package used only for index replacement is available
from the [release recipe](../../release/README.md#build-and-prepare) as `old`.
The replacement check also accepts a Cargo build of that source revision.

```bash
declare -A roots=([scifact]="$work/bf16" [scidocs]="$work/large")
harness="$work/harness"
mkdir -p "$harness"
git archive c6322d5fa026 scripts docs/benchmarks/cuda/encoder/measure.py \
  docs/benchmarks/release/builds.json | tar -xf - -C "$harness"
bench=(python3 -B "$harness/scripts/bench-mcp.py")
for ds in scifact scidocs; do
  "${bench[@]}" prepare "$plain/docbert" "$snapshot" "$work/$ds.zip" \
    "${roots[$ds]}" --dataset "$ds" --default-model > "$work/$ds-prepare.json"
done
"${bench[@]}" prepare "$old" "$snapshot" "$work/scifact.zip" \
  "$work/old" --default-model > "$work/old-prepare.json"
python3 -B "$harness/scripts/check-mcp-reload.py" "$candidate/docbert" "$snapshot" \
  "$work/scifact.zip" "$work/bf16" "$work/old" --query-graph --queued \
  > "$out/checks/reload.json"
python3 -B "$harness/scripts/check-mcp-reload.py" "$current" "$snapshot" \
  "$work/scifact.zip" "$work/bf16" "$work/old" --query-graph --queued \
  > "$out/checks/reload-installed.json"
```

## Measure the public query encoder

Run the release example from the candidate. Each of 12 paired processes
per arm makes two passes. The identical-code control leaves replay off on
both sides. Compare all runs with the recorded baseline for the same text.
The earlier [private prototype](../encoder/README.md) has its own timings.

```bash
meter="$harness/docs/benchmarks/cuda/encoder/measure.py"
for task in scifact-replay scidocs-replay scidocs-control scifact-control \
            scidocs-repeat scifact-repeat; do
  ds=${task%%-*}
  extra=()
  if [[ $task = *control ]]; then extra=(--control); fi
  dest="$out/encoder/$task.json.gz"
  python3 -B "$meter" run "$candidate/examples/query_replay" \
    "$snapshot" "$ds" "$work/$ds.zip" "$dest" "${extra[@]}"
  python3 -B "$meter" verify "$dest" "$study/../encoder/$ds-graph.json.gz"
done
```

## Compare query vectors with the original model

The timing harness checks the dump hash and removes its temporary files.
To retain a copy, export the same sorted singleton inputs and use the
release example directly. Use the [CPU oracle environment](../../../cuda-audit.md#independent-encoder-reference)
with PyTorch 2.6.0+cpu, Transformers 4.48.2, tokenizers 0.21.4,
NumPy 2.2.6 and safetensors 0.8.0. Run the checkpoint in eager F32
once per query with no other text in its batch. The script checks
the snapshot fingerprint, both CUDA dumps and every valid token
length. The CPU reference includes its own tokenizer and projection.
Different CPU libraries can change low bits.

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
  for mode in eager graph; do
    "$candidate/examples/query_replay" "$snapshot" "$work/$ds-texts.json" \
      "$mode" "$work/$ds-$mode.bin" > "$work/$ds-$mode.json"
  done
done
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  TOKENIZERS_PARALLELISM=false python3 -B "$study/reference.py" "$snapshot" "$work" \
  > "$out/checks/reference.json"
```

## Time transfers on real tensors

The [test-only probe](transfer.rs) needs access to private methods.
Add it to the disposable candidate source after building the applications
above. Run its single ignored test directly or through Cargo. It uses the
same document preparation, ordering and deduplication as a fresh sync.
The second pass adds a direct dense copy for comparison.

```bash
tree="$work/packed"
src="$tree/crates/docbert-core/src"
cp "$study/transfer.rs" "$src/transfer_probe.rs"
printf '\n#[cfg(all(test, feature = "cuda"))]\n#[path = "transfer_probe.rs"]\nmod transfer_probe;\n' \
  >> "$src/embedding.rs"
for ds in scifact scidocs; do
  PYTHONPATH=scripts python3 -B - "$work" "$ds" <<'PY'
import json, sys
from pathlib import Path
from scifact import read_archive

work, ds = Path(sys.argv[1]), sys.argv[2]
corpus, _, _ = read_archive(work / f"{ds}.zip", ds)
(work / f"{ds}-papers.json").write_text(json.dumps({k + ".md": v for k, v in corpus.items()}))
PY
done
for pass in 0 1; do
  suffix=""
  if [ "$pass" = 1 ]; then suffix=-direct; fi
  for ds in scifact scidocs; do
    CARGO_TARGET_DIR="$tree/target" DOCBERT_MODEL="$snapshot" \
      DOCBERT_BENCH_PAPERS="$work/$ds-papers.json" \
      DOCBERT_BENCH_OUT="$out/index/$ds-transfer$suffix.json" \
      DOCBERT_EMBEDDING_DTYPE=bf16 DOCBERT_BENCH_DIRECT="$pass" \
      nix develop -c cargo test --release --features cuda --locked \
        --manifest-path "$tree/Cargo.toml" -p docbert-core --lib -- \
        --exact embedding::transfer_probe::measure_ward_transfer --ignored --test-threads=1
    python3 -B "$study/transfer.py" "$ds" "$out/index/$ds"-transfer*.json
  done
done
```

Each transfer submission stores four observations in ABBA or BAAB order.
To check the estimate for remaining work against the archived full
syncs, take the mean of each submission's two packed observations.
Use the first dense comparison, the repeat and the comparison against
the direct copy. Discard no observations.

```bash
PYTHONPATH="$study" python3 -B - <<'PY'
from report import HERE, read_report, shapes
root = HERE / "index"
for ds in shapes:
    sync = read_report(root / f"{ds}-sync.json.gz")["summary"]["b_seconds"]
    for suffix, key in [("", "packed_ns"), ("-direct", "packed_ns"), ("-direct", "direct_ns")]:
        rows = read_report(root / f"{ds}-transfer{suffix}.json.gz")
        total = 0
        for i, row in enumerate(rows):
            a, b, c, d = row[key]
            total += (a + d if i % 2 else b + c) / 2
        print(ds, suffix, key, f"{total / 1e9 / sync:.2%}")
PY
```

## Check two 128-document workloads at two encoder batch sizes

Each process warms up, then measures ten repeats. `documents` calls the
encoder only. `index` starts with text, writes an embedding store, builds
PLAID and checks the saved vectors, file bytes and sample search results.
The [encoder](../../../../crates/docbert-pylate/examples/encode_speed.rs)
and [index](../../../../crates/docbert-core/examples/index_speed.rs)
examples generate different texts. Within an example each process sees
the same corpus. Do not subtract the two examples' times to estimate
pooling cost.
Check the two encoder digests against the [previous document experiment](../encoder/verify_documents.py).
At batch 64 the index output must also match the previous
[QKV experiment](../qkv-index.json), which used the same corpus
and checkpoint with three repetitions.

```bash
batch=(python3 -B "$harness/scripts/bench-cuda.py")
for size in 64 16; do
  flags=(--model "$snapshot" --docs 128 --batch-size "$size" --repeats 10)
  "${batch[@]}" documents "$plain/examples/encode_speed" \
    "$candidate/examples/encode_speed" 12 "${flags[@]}" \
    > "$out/index/batch$size-documents.json"
  "${batch[@]}" index "$dense/examples/index_speed" \
    "$candidate/examples/index_speed" 12 "${flags[@]}" \
    > "$out/index/batch$size-index.json"
  "${batch[@]}" index "$dense/examples/index_speed" \
    "$dense/examples/index_speed" 12 "${flags[@]}" \
    > "$out/index/batch$size-control.json"
done
```

To repeat the existing dual projection check, run the two tests in the
[audit](../../../cuda-audit.md#verify-the-cuda-132-library-guard) on the
current code. In the timing test each `DUAL_TIMING_SAMPLES` line lists
the Candle and fused times in ms for 40 alternating pairs, with the
reference always first in the saved tuple. The four arrays in
[dual.json](checks/dual.json) preserve the order and full precision
of that output.

## Rebuild complete indexes

For each fresh `sync` the harness adds the collection outside the timer
and uses a new data directory. The first executable knows how to run
query graphs but still transfers both dense tensors. The second has the
new transfer. Both leave query replay off. Require positive proof that
each new submission ran the kernel and that the baseline ran none. The
identical-code control uses the dense build twice. File digests for
path-dependent configuration may change with the working directory.
Within a comparison the paths must be identical.

```bash
sync_bench=(python3 -B "$harness/scripts/bench-sync.py")
for ds in scifact scidocs; do
  common=("$snapshot" "$work/$ds.zip" "${roots[$ds]}/$ds" --default-model --dataset "$ds")
  "${sync_bench[@]}" "$prior" "$current" "${common[@]}" --pairs 8 --require-packed \
    > "$out/index/$ds-sync.json"
  "${sync_bench[@]}" "$prior" "$prior" "${common[@]}" --pairs 4 \
    > "$out/index/$ds-sync-control.json"
done
```

As a precision check, run two more pairs on the F32 SciFact fixture.
The script requires the full F32 index to match its own earlier digest.
These pairs do not enter the BF16 comparison.

```bash
"${bench[@]}" prepare "$prior" "$snapshot" "$work/scifact.zip" \
  "$work/f32" --default-model --dtype f32 > "$work/f32-prepare.json"
"${sync_bench[@]}" "$prior" "$current" "$snapshot" "$work/scifact.zip" \
  "$work/f32/scifact" --default-model --dtype f32 --pairs 2 --require-packed \
  > "$out/index/scifact-f32-sync.json"
cpu=$(nix build .#docbert --no-link --print-out-paths)/bin/docbert
"${bench[@]}" cpu-policy "$cpu" "$snapshot" "$work/scifact.zip" "$work/f32" \
  --default-model --dtype f32 --compare-cuda "$current" > "$out/checks/cpu-policy.json"
```

The initial two-pair SciFact smoke test used `"$dense/docbert"`
and `"$candidate/docbert"` in place of the Nix executables. The release
comparison uses the eight Nix pairs, with the smoke test kept separate.

After a large difference within one identical-code SciDocs pair,
repeat both datasets with four new process pairs per comparison.
Run the controls first in this round. Keep the original and repeat
separate, including the slow run.

```bash
for ds in scifact scidocs; do
  common=("$snapshot" "$work/$ds.zip" "${roots[$ds]}/$ds" --default-model --dataset "$ds")
  "${sync_bench[@]}" "$prior" "$prior" "${common[@]}" --pairs 4 \
    > "$out/index/$ds-sync-control-repeat.json"
  "${sync_bench[@]}" "$prior" "$current" "${common[@]}" --pairs 4 --require-packed \
    > "$out/index/$ds-sync-repeat.json"
done
```

Take one more fingerprint from each prepared directory. This lets the
[report verifier](report.py) compare the fresh syncs with an index made
outside the timing harness on the same files. The BF16 fixtures used the
build before both changes. The F32 fixture used the dense build with
replay off. The fingerprints include collection paths and timestamps.
Use your own previously prepared directories when comparing locally.

```bash
PYTHONPATH=scripts python3 -B - "$work" > "$out/checks/fixtures.json" <<'PY'
import json, runpy, sys
from pathlib import Path
from bench_fixture import read_report, digest

tables = runpy.run_path("scripts/bench-sync.py")["tables"]
fixtures = {}
for name in ("bf16", "large", "f32"):
    root = Path(sys.argv[1]) / name
    manifest = read_report(root / "fixture.json")
    data = root / "data"
    outputs = {
        "config": tables(data / "config.db"),
        "embedding": tables(data / "embeddings.db"),
        "index": digest(data / "plaid.idx"),
    }
    assert outputs["index"] == manifest["index"]
    key = manifest["collection"] + "-" + manifest["dtype"]
    fixtures[key] = {"prepared_by": manifest["prepared_by"], "outputs": outputs}
print(json.dumps(fixtures, indent=2))
PY
```

## Replay search requests through stdio MCP

Use the same installed binary and the same index on both sides.
In the archived harness, `--query-graph` enabled replay only for B.
The harness checks debug logs on both arms. It collects GPU memory
in separate single-process runs. The last two single runs force
the other policy so we can check the same vectors and search scores.

```bash
declare -A pairs=([scifact]=12 [scidocs]=8)
declare -A controls=([scifact]=8 [scidocs]=4)
for ds in scifact scidocs; do
  replay=("${bench[@]}" replay "$current" "$snapshot" "$work/$ds.zip" \
          "${roots[$ds]}" --default-model --dataset "$ds" --samples)
  "${replay[@]}" --memory > "$out/mcp/$ds-stock.json"
  "${replay[@]}" --memory --query-graph > "$out/mcp/$ds-memory.json"
  "${replay[@]}" --pairs "${pairs[$ds]}" --query-graph > "$out/mcp/$ds-replay.json"
  "${replay[@]}" --pairs "${controls[$ds]}" > "$out/mcp/$ds-control.json"
  mode=shortlist
  if [ "$ds" = scidocs ]; then mode=stream; fi
  "${replay[@]}" --memory --query-graph --mode "$mode" > "$out/mcp/$ds-$mode.json"
  python3 -B scripts/check-mcp-results.py "$work/$ds.zip" "$out/mcp/$ds-"*.json
done
for ds in scidocs scifact; do
  "${bench[@]}" replay "$current" "$snapshot" "$work/$ds.zip" "${roots[$ds]}" \
    --default-model --dataset "$ds" --samples --pairs "${pairs[$ds]}" --query-graph \
    > "$out/mcp/$ds-repeat.json"
  python3 -B scripts/check-mcp-results.py "$work/$ds.zip" "$out/mcp/$ds-repeat.json"
done
```

For an extra policy check, set the budget just below and just above
the calculated cache bound. Use `--memory` on these diagnostic runs.
Compare both full response hashes and ordered IDs to the corresponding
single-process run above. The [boundary report](checks/cache-boundaries.json)
retains the memory readings and matching hashes.

```bash
for spec in scifact:396:shortlist scifact:397:memory scidocs:1477:memory scidocs:1478:stream; do
  IFS=: read -r ds mib ref <<< "$spec"
  data="$work/$ds-$mib.json"
  "${bench[@]}" replay "$current" "$snapshot" "$work/$ds.zip" "${roots[$ds]}" \
    --dataset "$ds" --default-model --samples --query-graph --memory \
    --cache-mib "$mib" > "$data"
  python3 -B scripts/check-mcp-results.py "$work/$ds.zip" "$data"
  python3 -B - "$data" "$out/mcp/$ds-$ref.json" <<'PY'
import json, sys
from pathlib import Path

data, reference = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert data["index"] == reference["index"] and data["query_graph"] == reference["query_graph"]
fits = data["layout"]["cache_bound_bytes"] <= data["auto_cache_mib"] << 20
for tool, row in data["responses"].items():
    assert all(row[k] == reference["responses"][tool][k] for k in ("ranked", "digest"))
    assert fits == (row["memory"]["retained_index_bytes"] > 0)
PY
done
```

Use the [independent score checker](../../../../scripts/check-mcp-scores.py).
The CUDA example exports embeddings and scores. Python separately
decodes the index, evaluates MaxSim with CPU PyTorch, resolves owners
and verifies the reported retrieval order. The Python process leaves
CUDA visible to its Rust child. We used PyTorch 2.13.0+cu130 with NumPy
2.5.1 for scoring, separate from the CPU encoder reference above.
Pass the original eager executable to `--compare-eager`. The checker
runs that build with replay off, requests replay on the candidate and
compares every byte of the two exports. Allow space for both temporary
files. It also hashes the query vectors in the same length-prefixed
format as `query_replay`. This export has no dispatch counter. The public
encoder and MCP measurements above check dispatch separately.
The report stores an exact frequency table of absolute errors so the
percentiles can be checked without storing every score.

```bash
scorer="$candidate/examples/mcp_scores"
(
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
  python3 -B "$harness/scripts/check-mcp-scores.py" "$scorer" "$work/scifact.zip" "$work/bf16" \
    "$out/mcp/scifact-shortlist.json" "$out/mcp/scifact-memory.json" \
    --compare-eager "$plain/examples/mcp_scores" \
    > "$out/checks/scifact-scores.json"
  python3 -B "$harness/scripts/check-mcp-scores.py" "$scorer" "$work/scidocs.zip" "$work/large" \
    "$out/mcp/scidocs-memory.json" "$out/mcp/scidocs-stream.json" \
    --compare-eager "$plain/examples/mcp_scores" \
    > "$out/checks/scidocs-scores.json"
)
```

## Save the new observations

Keep each sequence in its measured order. Sorting JSON keys would
discard the alternating process order. Leave the checked-in samples
intact and write a separate CSV for the new host.

```bash
python3 -B - "$out" <<'PY'
import gzip, json, sys
from pathlib import Path

for name in ("index", "mcp"):
    for path in (Path(sys.argv[1]) / name).glob("*.json"):
        raw = json.loads(path.read_text())
        data = json.dumps(raw, allow_nan=False, separators=(",", ":")).encode()
        path.with_suffix(".json.gz").write_bytes(gzip.compress(data, mtime=0))
PY
python3 -B "$study/report.py" "$work" --root "$out" > "$out/latency.csv"
```

## Run integration and memory checks

For each local package, set `CARGO_BIN_EXE_docbert` to the installed
binary when invoking the CLI and MCP test executables directly.
`--include-ignored` includes the semantic refresh test with the local
checkpoint. The [workspace tests](../../release/README.md#check-the-linux-and-library-packages)
also exercise non-CUDA paths. Force a CPU fallback by setting
`CUDA_VISIBLE_DEVICES=""` on a separate invocation.

Run `cargo test --no-run` in the candidate tree and use the two library
test executables printed by Cargo as `pylate_tests` and `core_tests`.
Use Compute Sanitizer from the same CUDA toolkit as the build. Capture
stderr as well as stdout. Check the test count along with the tool
summary, since filtering out every test can return success.

```bash
CARGO_TARGET_DIR="$tree/target" nix develop -c cargo test --no-run \
  --release --locked --features cuda --manifest-path "$tree/Cargo.toml" \
  --lib -p docbert-core -p docbert-pylate
export DOCBERT_MODEL="$snapshot"
for tool in memcheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 \
    "$pylate_tests" query_graph --include-ignored --test-threads=1 --nocapture
done
for tool in memcheck initcheck racecheck synccheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 \
    "$core_tests" embedding::cuda --ignored --test-threads=1
done
```
