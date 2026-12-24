# Reproducing the MCP measurements

The timed replays in this directory use installed `docbert-cuda`
packages. The [build manifest](builds.json) pins the host, lockfiles,
package revisions and executable digests. Report names identify the
corpus and the **encoder** dtype. PLAID stores two-bit residuals for
both encoder settings. Use the [CUDA audit](../../cuda-audit.md) for
the separate, uncompressed model reference and the [Strata review](../../strata.md)
for isolated optimizations.

## Check the numbers without a GPU

Run commands in Bash from the repository root. The verifier uses the
Python standard library. Python 3.14.10 ran the measurements. The
[BEIR downloads](https://github.com/beir-cellar/beir/wiki/Datasets-available)
are pinned by SHA-256, corpus size, query count and number of positive
test judgments in [scifact.py](../../../scripts/scifact.py).

```bash
set -euo pipefail
export LC_COLLATE=C
work=$(mktemp -d)
evidence=docs/benchmarks/release
base=https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets
for ds in scifact scidocs; do
  curl -fL "$base/$ds.zip" -o "$work/$ds.zip"
  python3 -B scripts/check-mcp-results.py --builds "$evidence/builds.json" --csv "$work/$ds.zip" \
    "$evidence/$ds-"*.json.gz > "$work/$ds.csv"
  cmp "$work/$ds.csv" "$evidence/$ds.csv"
done
for chart in scifact matched; do
  python3 -B docs/benchmarks/figure.py "$chart" "$work/scifact.csv" > "$work/$chart.svg"
  cmp "$work/$chart.svg" "$evidence/$chart.svg"
done
```

The 12 SciFact reports contain **69,000** timed requests. The nine
SciDocs reports contain **138,000**. Both counts exclude the five
warmups per tool. To check these totals, sum across tools, arms and
processes in the regenerated tables.

```bash
python3 -B - "$work" <<'PY'
import csv, sys
from pathlib import Path
for corpus, files, total in [("scifact", 12, 69000), ("scidocs", 9, 138000)]:
    with (Path(sys.argv[1]) / f"{corpus}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({row["report"] for row in rows}) == files
    assert sum(int(r["processes"]) * int(r["queries_per_process"]) for r in rows) == total
PY
```

The CSV files have one row per tool and arm. For each row,
`pooled_samples` counts all measured warm calls across processes.
`pooled_p50_ms` is their median, `pooled_p99_ms` uses one-based rank
`ceil(0.99 × pooled_samples)`, and `pooled_p100_ms` gives the single
slowest observed call. The original `p50_ms` and `p95_ms` fields
summarize per-process percentiles. Use the pooled columns together
when reporting request latency. All of them exclude the five warmups
and the separately recorded first call, which is one of those warmups.
The checker recomputes the distribution from the raw nanoseconds,
including for reports collected before the runner printed these fields.

The [release figures](../figure.py) use the pooled columns for all
request times. The [default comparison](scifact.svg) includes recall
because the index and scoring policy changed. The
[same-index comparison](matched.svg) requires matching response and
index hashes. Its bars use the median of paired process p50 ratios.

For a release post, use the SVGs directly or export PNGs at twice
their display resolution. This example uses `rsvg-convert` from
librsvg. The [embedding study](../cuda/embedding/reproduce.md)
has its own CSV and figure check.

```bash
mkdir -p "$work/figures"
for source in "$evidence"/{scifact,matched}.svg docs/benchmarks/cuda/embedding/embedding.svg; do
  name=$(basename "$source" .svg)
  rsvg-convert --width 2560 -o "$work/figures/$name.png" "$source"
done
```

Each compressed file
is one complete JSON report. For example, `gzip -dc
docs/benchmarks/release/scifact-bf16-history.json.gz | jq '.summary'`
shows the before and after measurements. Each file contains the ranked
paper IDs and all measured warm round trips in nanoseconds, in sorted
query-ID order. The judgments supply the relevance labels. Text stays
in the original datasets. The SHA-256 over sorted-key JSON includes
both the MCP text and structured fields, one measured result per line.
Replaying the workload is necessary to verify these digests and the
dispatch. The offline checker recomputes metrics from the published
rankings and timings.

With `--builds`, keep the original report names and JSON field order.
The checker verifies the recorded executable and model hashes against
the manifest, the alternating order of each pair, the search settings,
the cache calculation and the tool and hit counts. Reports for the
same corpus, precision and index source must agree on the index file.
Repeated searches of the same index with the same scoring policy must
agree on the ranked IDs and response digest. This catches changes that
leave Recall@10 and nDCG@10 unchanged. Omit `--builds` when verifying a
different build against the judgments and its own timings.

- `history` uses independent fresh indexes. A is the pre-audit CUDA
  package with the web code removed. B is the candidate. The harness
  requires identical responses across every process **within** each
  arm. A different index and changed scoring can change the results.
- `shared` preserves a complete SciDocs historical comparison during
  variable GPU use by another workload. It used the same four-pair
  command as `history`. Keep its timing samples separate. The rankings
  and response digests still have to match within each arm.
- `resident` runs the candidate twice per pair. A decodes and scores
  every row on every request. B retains the decoded rows. Both use
  identical persisted data and score every chunk.
- `opt-in` repeats the streaming and caching comparison with a
  1,536 MiB cache budget for B on SciDocs. Its default budget selects
  the shortlist.
- `control` runs the same automatic configuration on both sides.
  `auto` compares a forced shortlist with automatic selection on the
  larger corpus. This checks that automatic selection takes that path.
- `same-index` uses two packages with the corrected scoring policy on
  one index. Both builds must reproduce all responses.
- `unfused` uses the [diagnostic build](#disable-the-custom-kernels)
  as A. Both packages score every chunk on the same SciFact index.
  The separate fresh builds check the index contents.
- `original-index` keeps the historical BF16 data. A is the legacy
  package. B forces the shortlist on the same files. Both builds must
  return identical results, including all scores and metadata.
- `original-repeat` uses that same pair of builds on the same data.
  Repeat the two `original-index` commands with four pairs per corpus
  after the [load checks](#background-load) and use this suffix for
  the second set of files. Retain each run separately.
- `original-confirm` is one further four-pair SciDocs run with
  [load samples by process](#check-load-by-process-on-scidocs).
  Repeat the SciDocs `original-index` command with this suffix.
- `reuse` measures the new server on a copy of the historical F32
  store after an [ordinary rebuild](#check-an-upgrade-on-disposable-data).
- `shortlist` and `exhaustive` are single runs for the alternate
  policy. They supply the counterfactual rankings for each query.

The paired p50 speedup is the median of individual A/B ratios. A win
is a pair in which B is faster. The CSV reports these fields on the B
row only when every full result matched across both arms. The verifier
rejects a ratio in a historical comparison.

### Compare individual requests on the same index

The `original-*` reports match both programs on the original BF16
index. For each tool, pair the A and B warm durations at the same
position in the sorted query list. Count strict wins. Each query
contributes once per pair. Keep the two corpora separate.

```bash
python3 -B - "$evidence" <<'PY'
import gzip, json, sys
from pathlib import Path

for corpus in ("scifact", "scidocs"):
    paths = sorted(Path(sys.argv[1]).glob(f"{corpus}-bf16-original-*.json.gz"))
    assert paths
    for tool in ("semantic_search", "search"):
        wins = total = 0
        for path in paths:
            with gzip.open(path) as f:
                report = json.load(f)
            assert report["modes"] == {"a": "original", "b": "shortlist"}
            for pair in report["pairs"]:
                a, b = (pair[k][tool]["elapsed_ns"] for k in "ab")
                assert len(a) == report["responses"][tool]["queries"]
                wins += sum(x > y for x, y in zip(a, b, strict=True))
                total += len(a)
        print(corpus, tool, wins, total)
PY
```

## Build and prepare

Use [the recorded platform](builds.json) for a close comparison. Nix
must be able to build CUDA packages. The older package uses the same
`flake.nix` as the candidate to cap the number of concurrent compiler
processes. That is its only change from `13d1a8e144da`. The lockfiles
are identical. The pre-cleanup flake used a toolkit that emitted PTX
unsupported by the installed driver.

```bash
for rev in 13d1a8e144da a3f200d96f72 b4d6c3e84a72; do
  mkdir "$work/$rev"
  git archive "$rev" | tar -xf - -C "$work/$rev"
  git show b4d6c3e84a72:flake.nix > "$work/$rev/flake.nix"
  nix --no-eval-cache build --max-jobs 2 --cores 4 \
    --out-link "$work/bin-$rev" "path:$work/$rev#docbert-cuda"
done
old="$work/bin-13d1a8e144da/bin/docbert"
mid="$work/bin-a3f200d96f72/bin/docbert"
bin="$work/bin-b4d6c3e84a72/bin/docbert"
sha256sum "$old" "$mid" "$bin"
"$bin" doctor --json
```

The [GTE snapshot](https://huggingface.co/lightonai/GTE-ModernColBERT-v1/tree/25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639)
has eight required files. Use its revision as the directory name.
Compare `model_files` in the report before attributing a discrepancy
to a kernel.

```bash
rev=25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639
snapshot="$work/$rev"
mkdir -p "$snapshot/1_Dense"
for file in config.json config_sentence_transformers.json modules.json \
  special_tokens_map.json tokenizer.json model.safetensors \
  1_Dense/config.json 1_Dense/model.safetensors; do
  curl -fL "https://huggingface.co/lightonai/GTE-ModernColBERT-v1/resolve/$rev/$file" \
    -o "$snapshot/$file"
done
export RAYON_NUM_THREADS=6 HF_HUB_OFFLINE=1
```

`--default-model` resolves the built-in model name to the local
snapshot in an isolated directory. The literal name enters every
chunk ID. Using an absolute path as the model name can change the
training order and rankings even with identical weights. Each corpus
entry becomes one Markdown file containing the title, a space and the
body, stripped of outer whitespace. The indexer uses its usual
1,200-character budget, no overlap, pooling, batch size 64, 256
centroids and two-bit codes. The script checks all files and the
persisted index before replay. Use a new directory for each preparation.

## Replay through stdio

The following commands use the archived benchmark scripts with the
three installed executables. This preserves the original forced search
modes for these historical measurements. Current builds select the
scorer automatically. Keep one GPU workload active at a time.
The historical SciDocs arm can take substantially longer than the
other replays.

```bash
mkdir -p "$work/harness"
git archive c6322d5fa026 scripts | tar -xf - -C "$work/harness"
bench=(python3 -B "$work/harness/scripts/bench-mcp.py")
s=("$snapshot" "$work/scifact.zip")
l=("$snapshot" "$work/scidocs.zip")
b=("${s[@]}" "$work/bf16" --default-model)
f=("${s[@]}" "$work/f32" --default-model --dtype f32)
g=("${l[@]}" "$work/large" --default-model --dataset scidocs)
"${bench[@]}" prepare "$old" "${s[@]}" "$work/old" --default-model > "$work/old.json"
"${bench[@]}" prepare "$bin" "${b[@]}" > "$work/bf16.json"
"${bench[@]}" release "$bin" "${b[@]}" --samples --pairs 8 --baseline "$old" \
  --baseline-directory "$work/old" > "$work/scifact-bf16-history.json"
"${bench[@]}" replay "$bin" "${b[@]}" --samples --pairs 8 --baseline-mode stream \
  > "$work/scifact-bf16-resident.json"
"${bench[@]}" replay "$bin" "${b[@]}" --samples --mode shortlist \
  > "$work/scifact-bf16-shortlist.json"
"${bench[@]}" replay "$bin" "${b[@]}" --samples --pairs 6 > "$work/scifact-bf16-control.json"
"${bench[@]}" prepare "$bin" "${f[@]}" > "$work/f32.json"
"${bench[@]}" replay "$bin" "${f[@]}" --samples --pairs 6 --baseline-mode stream \
  > "$work/scifact-f32-resident.json"
"${bench[@]}" replay "$bin" "${f[@]}" --samples --mode shortlist \
  > "$work/scifact-f32-shortlist.json"
"${bench[@]}" prepare "$bin" "${g[@]}" > "$work/large.json"
"${bench[@]}" replay "$bin" "${g[@]}" --samples --pairs 4 --baseline-mode shortlist \
  > "$work/scidocs-bf16-auto.json"
"${bench[@]}" replay "$bin" "${g[@]}" --samples --mode stream \
  > "$work/scidocs-bf16-exhaustive.json"
"${bench[@]}" replay "$bin" "${g[@]}" --samples --cache-mib 1536 --baseline-mode stream \
  --pairs 4 > "$work/scidocs-bf16-opt-in.json"
"${bench[@]}" replay "$bin" "${b[@]}" --samples --pairs 8 --baseline "$mid" \
  > "$work/scifact-bf16-same-index.json"
"${bench[@]}" replay "$bin" "${g[@]}" --samples --pairs 6 --baseline "$mid" \
  > "$work/scidocs-bf16-same-index.json"
"${bench[@]}" prepare "$old" "${l[@]}" "$work/old-large" --default-model --dataset scidocs \
  > "$work/old-large.json"
"${bench[@]}" release "$bin" "${g[@]}" --samples --pairs 4 --baseline "$old" \
  --baseline-directory "$work/old-large" > "$work/scidocs-bf16-history.json"
"${bench[@]}" replay "$bin" "${s[@]}" "$work/old" --default-model --samples \
  --pairs 8 --baseline "$old" --baseline-mode original --mode shortlist \
  > "$work/scifact-bf16-original-index.json"
"${bench[@]}" replay "$bin" "${l[@]}" "$work/old-large" --default-model --dataset scidocs \
  --samples --pairs 4 --baseline "$old" --baseline-mode original --mode shortlist \
  > "$work/scidocs-bf16-original-index.json"
```

For publication, use `gzip -9nc` on each completed replay or history
file. Keep the preparation manifests in the fixture directories.
The benchmark embeds the manifests in the reports. Use the offline
checks above on the new reports. Retain any failed controls separately.

For the [training control](../../cuda-audit.md#isolate-training-from-search),
compare each historical arm A digest and ranking to the candidate
running on that same index. The first check used single candidate
replays on `old` in shortlist mode and `old-large` in automatic mode,
pacing the client by 50 ms between requests. Only the answers count
in that check. The paired commands above use the unpaced harness.
Compare the rankings with those on the fresh candidate shortlist
to count changes caused by indexing.

Each process initializes an MCP session, calls `status`, then calls
`semantic_search` followed by hybrid `search`. The client sends one
request at a time, limit ten, with snippets. For each tool it repeats
the first five queries as warmups and checks that their responses match
the measured pass. It times the entire judged set in sorted ID order.
Timing includes request serialization, stdio, query encoding, scoring,
metadata, file reads and response parsing. It excludes server startup,
the initialization handshake and post-response validation. The first
semantic request includes lazy loading. The first hybrid request is
already warm from the semantic pass.

A p50 is the median per-request time. For p95 take sorted index
`floor(0.95 × count)` starting at zero. Report medians across fresh
processes. Pairs alternate AB and BA. Query timings are warm, serial,
on a shared desktop, with no concurrency or sustained throughput claim.
An `--memory` pass invokes `nvidia-smi` outside the timed calls. Run
it without `--pairs` and keep it separate from performance results.

### Background load

The [device load log](checks/device-load.csv) summarizes the runs for
which I also sampled background activity. I started one benchmark at
a time and waited for other heavy GPU work to subside. The machine
remained a shared desktop. Roughly every ten seconds during each listed
command, I sampled device 0 using `nvidia-smi pmon -i 0 -c 1` and
`nvidia-smi -i 0 --query-gpu=power.draw,memory.used,utilization.gpu,temperature.gpu
--format=csv,nounits,noheader`. Each row covers both arms, including
process startup and the intervals between them. The `other_sm_pct`
columns summarize the sum of numeric SM percentages for commands
other than `docbert` in each process sample. The board columns include
all processes. The two samples use different counters and intervals.
Do not subtract one from the other or adjust the latency numbers.
The earlier replays have no background samples.

A spot check during the first SciDocs `original-index` pair showed
a one-minute load average of 82.74 on the 32-thread host. For the
`original-repeat` commands I checked for
spare capacity before measuring. Start after three consecutive
readings 15 seconds apart meet these limits on this machine.

- The one-minute load average is at most 16 and the Linux CPU
  pressure reading `some avg60` in `/proc/pressure/cpu` is at most 10%.
- The GPU has at least 3,072 MiB free, draws less than 140 W, runs
  at an SM clock of at most 900 MHz and reports at most 50% utilization.

For both repeats I sampled both CPU readings alongside the GPU
readings throughout the commands. Blank fields indicate missing
measurements. Starting under these conditions does not guarantee low
load throughout. Keep all measured pairs even if load rises.

### Check load by process on SciDocs

For `original-confirm` I repeated the four-pair SciDocs command above
under the same starting conditions. In addition to the board samples
I recorded [Linux counters once per second](checks/scidocs-process-load.csv.gz).
The [per-process table](checks/scidocs-processes.csv) uses only samples
taken while that specific `docbert mcp` process was running.

A separate parent process started the unmodified benchmark and read
`/proc/<pid>/task/<pid>/children` for its direct children. It identified
A and B by executable path and the `mcp` argument. It polled from
outside the timed client. Time is seconds since starting the benchmark
on a monotonic clock. Each row includes the one-minute load average
and the Linux CPU pressure `some avg60` percentage. Both counters
describe the whole host and include activity before each sample.
`user_s` and `system_s` are cumulative process times from fields 14
and 15 of `/proc/<pid>/stat`, divided by `SC_CLK_TCK`. The last sample
can precede process exit. Activity between samples can exceed the
observed peaks in the table.

To reproduce the table from the measurements, check each process
against its actual position in the AB/BA sequence. The timing report
stores warm durations in nanoseconds.

```bash
python3 -B - "$evidence" <<'PY'
import csv, gzip, json, sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1])
with gzip.open(root / "scidocs-bf16-original-confirm.json.gz") as f:
    pairs = json.load(f)["pairs"]
with gzip.open(root / "checks/scidocs-process-load.csv.gz", "rt") as f:
    samples = list(csv.DictReader(f))
with (root / "checks/scidocs-processes.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 8 and sum(int(row["samples"]) for row in rows) == len(samples)
for i, row in enumerate(rows):
    assert int(row["process"]) == i + 1 and int(row["pair"]) == i // 2 + 1
    arm = row["arm"]
    assert list(pairs[i // 2])[i % 2] == arm
    group = [r for r in samples if r["process"] == str(i + 1)]
    assert len(group) == int(row["samples"]) and {r["arm"] for r in group} == {arm}
    for key in ("load1", "cpu_psi_some_avg60"):
        values = [float(r[key]) for r in group]
        assert median(values) == float(row[key + "_median"])
        assert max(values) == float(row[key + "_max"])
    for tool in ("semantic_search", "search"):
        ns = pairs[i // 2][arm][tool]["elapsed_ns"]
        assert median(ns) / 1e6 == float(row[tool + "_p50_ms"])
PY
```

### CPU selection control

Run the [CPU control](checks/cpu-policy.json) on the small SciFact
index built with CUDA F32. The checker requires a CPU-only binary
and a fixture small enough for automatic exhaustive scoring on CUDA.
It checks each dispatch and compares complete responses between CPU
automatic mode and a forced shortlist. The optional `--compare-cuda`
also compares CPU and CUDA shortlists. It requires identical ranking
and metadata, verifies each summary against the corresponding scores
at three decimals and rejects absolute errors over 0.0001. It omits
timing comparisons.

```bash
nix --no-eval-cache build --max-jobs 2 --cores 4 \
  --out-link "$work/bin-cpu" "path:$work/b4d6c3e84a72#docbert"
"${bench[@]}" cpu-policy "$work/bin-cpu/bin/docbert" "${f[@]}" --compare-cuda "$bin" \
  > "$work/cpu-policy.json"
```

### Memory measurements

The [memory report](checks/memory.json) retains the allocation samples
and response digests. Require the same digests as the regular replays.
For these checks each `nvidia-smi` query must return a single positive
allocation for the server PID. Read the retained index byte count
from the server log. No memory measurements enter the timing pairs.

```bash
for mode in auto stream shortlist; do
  "${bench[@]}" replay "$bin" "${b[@]}" --samples --memory --mode "$mode" \
    > "$work/memory-scifact-bf16-$mode.json"
done
"${bench[@]}" replay "$bin" "${f[@]}" --samples --memory > "$work/memory-scifact-f32-auto.json"
"${bench[@]}" replay "$bin" "${g[@]}" --samples --memory > "$work/memory-scidocs-bf16-auto.json"
for budget in 396 397; do
  "${bench[@]}" replay "$bin" "${b[@]}" --samples --memory --cache-mib "$budget" \
    > "$work/memory-scifact-bf16-$budget.json"
done
for budget in 1477 1478; do
  "${bench[@]}" replay "$bin" "${g[@]}" --samples --memory --cache-mib "$budget" \
    > "$work/memory-scidocs-bf16-$budget.json"
done
```

For each corpus, the first budget is just below the bound and the
second just above. Compare each lower-budget result with the forced
shortlist and each higher-budget result with the streamed exhaustive
run. Check both `responses` objects for each tool. The digests and
ranked IDs must agree, and only the higher budget should retain rows.

### Replace a loaded index

On Linux, close writers to the two BF16 fixtures from the
[replay commands](#replay-through-stdio). The
[replacement test](../../../scripts/check-mcp-reload.py) copies the
fresh databases and Tantivy files to a temporary directory. The two
PLAID files use the same chunk IDs and vector data. They differ in
[how training resolved ties](../../cuda-audit.md#why-the-scifact-index-changed).
Keep both source trees accessible.

```bash
python3 -B "$work/harness/scripts/check-mcp-reload.py" "$bin" "$snapshot" "$work/scifact.zip" \
  "$work/bf16" "$work/old" > "$work/reload.json"
diff -u <(jq -S 'del(.binary_sha256)' "$evidence/checks/reload.json") \
        <(jq -S 'del(.binary_sha256)' "$work/reload.json")
```

The script first streams all chunks in a separate process for each
file to establish two references. One new server then handles the
fresh index, a replacement with the historical index and a second
replacement with the fresh index. Replacements keep file length and
modification time fixed and change the inode. Moving the index aside
must cause both tools to return the missing-index error. Restoring that
same inode must give all the fresh responses again. The script checks
the full result of each request, all 2,400 resident dispatches and
exactly four cache preparations. It reports no timings.

As a negative control, I made the first live replacement publish
the fresh bytes a second time while keeping the historical reference.
The check failed on semantic query 1. The [CPU tests](../../../scripts/test_bench_mcp.py)
also simulate a score-only error and a stale hit after removal.

### Sync while MCP stays connected

The [small live test](checks/live-sync.json) exercises the actual CLI
writer. It uses the five notes from the [stdio test](../../../tests/mcp_stdio.rs).
The record includes the exact inputs, index hashes and response hashes.
The timed SciFact and SciDocs reports exclude this test.

1. Use a new working directory and data directory for each session.
   Link the GTE snapshot under the built-in model name as in
   `bench-mcp.py prepare --default-model`. Use six Rayon threads, set
   `DOCBERT_EMBEDDING_DTYPE` on both processes and leave both PLAID
   settings unset. Write each string from `fixture.initial` followed
   by a newline five times to its named file under `notes`.
2. Register the absolute notes directory with `collection add` and
   `--name notes`. Connect to `docbert mcp`. Require all six tools
   and zero documents before the first sync.
3. Run `sync`. Add `science.md` from `fixture.science_md.add`, then
   replace its contents using `fixture.science_md.replace`. Use five
   lines each time and run `sync` after each edit. Next run
   `rebuild --refresh-embeddings`. Finally delete `science.md` from the
   temporary collection and run `sync`.
4. After each of these five commands, check the connected server,
   a new server on the same data, then the connected server again.
   At each check call `status`, then each tool in `fixture.tools` for
   both queries in order, using `limit=10`. Compare the full six
   results and the document count. Counts must be 5, 6, 6, 6, 5.
   All tools should put `science.md` first for the first query after
   addition and for the second query after replacement and refresh.
   No result should include it after deletion.

For each version, `responses` is SHA-256 of the UTF-8 bytes from
`json.dumps(values, sort_keys=True, allow_nan=False)`. Use the document
count as `values["documents"]` and the full JSON-RPC `result` objects
under the tool names with zero-based query suffixes, e.g.
`values["semantic_search1"]`. Compare the CLI-produced PLAID file
separately. A fresh training run can produce a different index from
an incremental edit with the same documents.

All **660 live searches** and **110 document counts** matched the new
servers across 11 sessions with complete dispatch logs. CPU F32 used
40 shortlists. The CUDA BF16 session and nine CUDA F32 sessions used
400 resident searches in total. The remaining 220 were keyword-only.
Each CUDA session prepared five snapshots. In an earlier CUDA F32
trial all results agreed, but the summary recorded 39 resident searches
and no shortlist. I did not retain that trial's detailed dispatch log
and cannot classify the remaining request.

## Check the rankings and the stored scores

Recall@10 averages the fraction of each query's positive judgments in
the first ten distinct documents. nDCG@10 uses binary gains discounted
by `log2(rank + 1)`, normalized by the ideal top ten. Unjudged hits
receive zero credit. Use paired query differences to compare policies.
The 95% interval uses 10,000 resamples with replacement, seed 20261222
and the 250th and 9,750th sorted values. The query set supplies the
observations regardless of the number of timing runs. The checker
uses a common integer denominator for the recall fractions and divides
after resampling. The release tables round the final percentage points
to two decimals with ties rounded up. The exact SciDocs changes are
13.005 points for semantic and 7.605 points for hybrid search.

```bash
for dtype in bf16 f32; do
  python3 -B scripts/check-mcp-results.py --compare-policies "$work/scifact.zip" \
    "$evidence/scifact-$dtype-shortlist.json.gz" "$evidence/scifact-$dtype-resident.json.gz"
done
python3 -B scripts/check-mcp-results.py --compare-policies "$work/scidocs.zip" \
  "$evidence"/scidocs-bf16-{auto,exhaustive}.json.gz
```

For an independent numerical check, use the Python 3.13 environment in
the [encoder audit](../../cuda-audit.md#independent-encoder-reference).
Use fresh replay reports from the local builds with their matching
fixture manifests. The CUDA example exports query embeddings, all chunk
scores, the shortlist and ownership. The checker decodes the actual
packed index with NumPy and recomputes normalized F32 MaxSim in CPU
PyTorch. It checks every score with a maximum absolute error of 0.0001,
the GPU scores shared by the two policies and the ordered semantic
results for **both** policies through MCP. It reports differences in
the CPU first hit, top-ten membership and ordering. This isolates the
scorer. Encoder fidelity is a separate test. Allow several GiB for CPU
tensors and temporary output.

```bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
cargo build --release --locked --features cuda -p docbert-core --example mcp_scores
scorer="${CARGO_TARGET_DIR:-target}/release/examples/mcp_scores"
for dtype in bf16 f32; do
  python -B scripts/check-mcp-scores.py "$scorer" "$work/scifact.zip" "$work/$dtype" \
    "$work/scifact-$dtype-shortlist.json" "$work/scifact-$dtype-resident.json"
done
python -B scripts/check-mcp-scores.py "$scorer" "$work/scidocs.zip" "$work/large" \
  "$work"/scidocs-bf16-{auto,exhaustive}.json
```

## Disable the custom kernels

The [unfused control](../../cuda-audit.md#whole-pipeline-without-the-custom-kernels)
uses a separate package. Keep the patched source out of the main
checkout. The binary check counts the thirteen PTX entry points and
the dual projection wrapper in the candidate. The control must contain
none of them. The check is specific to these Linux builds.

```bash
mkdir "$work/unfused"
git archive b4d6c3e84a72 | tar -xf - -C "$work/unfused"
git -C "$work/unfused" apply "$PWD/docs/benchmarks/cuda/unfused.patch"
nix --no-eval-cache build --max-jobs 2 --cores 4 \
  --out-link "$work/bin-unfused" "path:$work/unfused#docbert-cuda"
ref="$work/bin-unfused/bin/docbert"
sha256sum docs/benchmarks/cuda/unfused.patch "$ref"
names='\.visible \.entry (apply_geglu_|assign_l2_f32|scaled_softmax_|pack_residuals_|decode_residuals_|apply_rotary_pair_|add_and_normalize_|centroid_maxsim_|maxsim_)[a-z0-9_]*|apply_docbert_dual_geglu'
LC_ALL=C grep -aEo "$names" "$bin" | sort -u > "$work/entries"
test "$(wc -l < "$work/entries")" -eq 14
status=0
LC_ALL=C grep -aEo "$names" "$ref" || status=$?
test "$status" -eq 1
```

Use Python 3.13 with `lmdb==3.0.0` for the database checks. The two
source roots differ. Compare the three path-independent tables,
including every key, value and record count. The hash covers the LMDB
cursor order. Each key and value is prefixed by its length as a
little-endian u64. Check the complete PLAID file separately.

```bash
check_stores() {
  PYTHONPATH=scripts python -B - "$1" "$2" <<'PY'
import runpy, sys
from pathlib import Path
tables = runpy.run_path("scripts/bench-sync.py")["tables"]
left, right = [Path(p) / "data" for p in sys.argv[1:]]
for file, names in [("config.db", ["doc_chunks", "chunk_owners"]),
                    ("embeddings.db", ["embeddings"])]:
    a, b = tables(left / file), tables(right / file)
    for name in names:
        if a[name] != b[name] or not a[name]["count"]:
            raise ValueError(name)
        print(name, a[name])
PY
}
for dtype in bf16 f32; do
  other="$work/unfused-$dtype"
  "${bench[@]}" prepare "$ref" "${s[@]}" "$other" --default-model --dtype "$dtype" \
    > "$other.json"
  cmp "$other/data/plaid.idx" "$work/$dtype/data/plaid.idx"
  check_stores "$other" "$work/$dtype"
  primary=("${s[@]}" "$work/$dtype" --default-model --dtype "$dtype")
  "${bench[@]}" replay "$bin" "${primary[@]}" --samples --pairs 4 --baseline "$ref" \
    > "$work/scifact-$dtype-unfused.json"
  "${bench[@]}" replay "$ref" "${primary[@]}" --samples --mode shortlist \
    > "$work/reference-$dtype-shortlist.json"
done
"${bench[@]}" replay "$ref" "${g[@]}" --samples > "$work/reference-large.json"
```

The paired replays require identical responses to every query in
each fresh process. Compare the single shortlist controls with
the original candidate runs using the two response digests.

```bash
check_responses() {
  python3 -B - "$1" "$2" <<'PY'
import json, sys
def fingerprints(path):
    with open(path) as file:
        run = json.load(file)
    return run["index"], [run["responses"][t]["digest"] for t in ("semantic_search", "search")]
if fingerprints(sys.argv[1]) != fingerprints(sys.argv[2]):
    raise ValueError("different index or responses")
PY
}
for dtype in bf16 f32; do
  check_responses "$work/reference-$dtype-shortlist.json" "$work/scifact-$dtype-shortlist.json"
  check_responses "$work/scifact-$dtype-unfused.json" "$work/scifact-$dtype-resident.json"
done
check_responses "$work/reference-large.json" "$work/scidocs-bf16-auto.json"
```

## Check an upgrade on disposable data

Use the two SciFact fixtures per precision. Keep each original source
directory in place. Close the servers before copying the databases.
Use `check_stores` and `check_responses` from [the preceding check](#disable-the-custom-kernels).
Use these commands only inside the benchmark workspace.

```bash
"${bench[@]}" prepare "$old" "${s[@]}" "$work/old-f32" --default-model --dtype f32 \
  > "$work/old-f32.json"
```

The benchmark fixture includes hashes of the index and the executable
that built it. Record them after rebuilding the copy. Recheck the corpus,
the model and the file dimensions when recording the manifest.

```bash
replay_upgrade() {
  PYTHONPATH=scripts python3 -B - "$bin" "$snapshot" "$work/scifact.zip" "$copy" "$dtype" <<'PY'
import runpy, sys
from pathlib import Path
from types import SimpleNamespace
from scifact import read_archive
exe, model, archive, copy = map(Path, sys.argv[1:5])
args = SimpleNamespace(exe=exe, model=model, dataset="scifact", default_model=True, dtype=sys.argv[5])
corpus, _, _ = read_archive(archive)
runpy.run_path("scripts/bench-mcp.py")["fixture"](args, copy, corpus, preparing=True)
PY
  "${bench[@]}" replay "$bin" "${s[@]}" "$copy" --default-model --dtype "$dtype" \
    --samples > "$work/$1.json"
}

for dtype in bf16 f32; do
  source_dir="$work/old"
  if [[ $dtype == f32 ]]; then source_dir="$work/old-f32"; fi
  copy="$work/upgrade-$dtype"
  mkdir "$copy" "$copy/data" "$copy/lightonai"
  cp -a "$source_dir/data/"{config.db,embeddings.db,plaid.idx,tantivy} "$copy/data/"
  ln -s "$source_dir/scifact" "$copy/scifact"
  ln -s "$snapshot" "$copy/lightonai/GTE-ModernColBERT-v1"
  rebuild_copy() (
    cd "$copy"
    unset DOCBERT_MODEL DOCBERT_EMBEDDING_BATCH_SIZE
    export DOCBERT_DATA_DIR="$copy/data" DOCBERT_EMBEDDING_DTYPE="$dtype"
    "$bin" rebuild "$@"
  )
  if [[ $dtype == f32 ]]; then
    rebuild_copy
    check_stores "$copy" "$source_dir"
    replay_upgrade scifact-f32-reuse
  fi
  rebuild_copy --refresh-embeddings
  check_stores "$copy" "$work/$dtype"
  cmp "$copy/data/plaid.idx" "$work/$dtype/data/plaid.idx"
  replay_upgrade "refreshed-$dtype"
  check_responses "$work/refreshed-$dtype.json" "$work/scifact-$dtype-resident.json"
done
```

The F32 ordinary rebuild is a control. It can reuse old vectors while
retraining the PLAID index. Only the subsequent refresh must match
a fresh candidate from the vectors through the complete responses.
The [stdio regression test](../../../tests/mcp_stdio.rs) also changes
one stored embedding to zeros and requires the refresh to restore it.

### Rejected historical F32 timing

The paired historical F32 test stopped in pair 2, arm A. The old
server changed its hybrid response digest between fresh processes.
I [isolated the cause](f32-stability.md) by fixing the order of a
semantic tie at ranks 25 and 26. The two control packages reproduced
both full hybrid digests. The evidence includes the two patches,
the original ranked inputs and a CPU calculation of both top tens.
No timing or speedup from this comparison enters the release CSVs.
This test is independent of the upgrade check, which uses the
candidate server on both stores. Run the diagnostic separately after
the upgrade steps. Keep any partial output out of the published data.

```bash
"${bench[@]}" release "$bin" "${f[@]}" --samples --pairs 4 --baseline "$old" \
  --baseline-directory "$work/old-f32" > "$work/diagnostic-f32.json"
```

## Check fresh indexing

Use `lmdb==3.0.0` in the same Python environment. Put the temporary
directory on local NVMe. Use the same source directory throughout a
comparison because the absolute path is recorded in the database.

```bash
mkdir "$work/sync"
TMPDIR="$work/sync" python -B "$work/harness/scripts/bench-sync.py" "$mid" "$bin" "$snapshot" \
  "$work/scifact.zip" "$work/bf16/scifact" --default-model --pairs 6
```

Each process adds the collection to an empty data directory before
timing `docbert sync` through process exit. Afterward compare the
serialized keys and values in every named LMDB database and all PLAID
file bytes. Transaction IDs and page placement may differ. The harness
also checks the prepared MCP index hash. It does not compare Tantivy
segment file bytes. Fresh files here mean fresh database contents.
The OS file cache was left in place.

## Check the Linux and library packages

The [packaging record](checks/packaging.json) contains binary hashes,
Rust standard library archive hashes and test counts. These checks
are separate from the CUDA timings.

The Linux executables used the same Rust sources, no optional features
and the two musl targets in the [release workflow](../../../.github/workflows/release.yml).
For each target, build with `cargo build --locked --release --target
"$target"`. Package the executable as `docbert` in a gzip tarball,
verify its checksum and unpack it. Confirm that `readelf -d` lists
no needed shared libraries, `doctor --json` selects CPU and `web`
exits with code 2. Run the CLI and stdio tests against the extracted
binary via `CARGO_BIN_EXE_docbert`. Set `DOCBERT_MODEL` to the local GTE
directory, `DOCBERT_EMBEDDING_DTYPE=f32` and `HF_HUB_OFFLINE=1` for
the stdio tests. Include the ignored semantic test.

I built both targets with Rust 1.100.0, its target standard libraries,
`rust-lld` and Zig 0.15.2 as the musl C compiler. I built the ARM64
test runners with `cargo test --release --locked --target
aarch64-unknown-linux-musl -p docbert --test cli_smoke --test mcp_stdio
--no-run`. QEMU user mode returned ENOSYS for `get_robust_list`
during LMDB creation. I reproduced that failure with `collection add`.
The **same** executable succeeded in a networkless full-system QEMU
guest with the ARM64 kernel and static BusyBox from the pinned nixpkgs.
The guest used a RAM filesystem containing the executable, both test
runners and model files. It created a fresh collection, then ran both
test binaries with one test thread. The scores in the record come
from each target's own rebuilt index. They can differ across platforms.

For the two published library targets, I packed the sources locally
at `d10f40681902`. I compared the archive source trees and build
scripts against the checkout. The independent [consumer](consumer.rs)
uses just these two extracted packages. It builds a two-bit index from
four documents and checks two queries against all four documents before
and after reloading the index. Each backend must return the expected
winner and four identical IDs and score bit patterns after reload.
Run the following at the recorded crate versions with an empty work
directory outside the repository. Use the default Cargo registry and
the local snapshot above. A fresh lockfile can choose newer dependencies.

```bash
pack=$(mktemp -d)
for package in docbert-pylate docbert-plaid; do
  CARGO_TARGET_DIR="$pack/target" cargo package --locked --no-verify -p "$package"
  tar -xzf "$pack/target/package/$package-1.0.0.crate" -C "$pack"
  diff -qr "crates/$package/src" "$pack/$package-1.0.0/src"
  cmp "crates/$package/build.rs" "$pack/$package-1.0.0/build.rs"
done
mkdir -p "$pack/downstream/src"
cp "$evidence/consumer.rs" "$pack/downstream/src/main.rs"
cat > "$pack/downstream/Cargo.toml" <<'TOML'
[package]
name = "verify-docbert-packages"
version = "0.0.0"
edition = "2024"
publish = false
[dependencies]
docbert-plaid = { path = "../docbert-plaid-1.0.0" }
docbert-pylate = { path = "../docbert-pylate-1.0.0" }
[features]
cuda = ["docbert-plaid/cuda", "docbert-pylate/cuda"]
TOML
(
  cd "$pack/downstream"
  export DOCBERT_MODEL="$snapshot" HF_HUB_OFFLINE=1
  cargo generate-lockfile
  TEST_IDX="$pack/cpu.idx" cargo run --release --locked
  TEST_IDX="$pack/cuda.idx" cargo run --release --locked --features cuda
)
```
