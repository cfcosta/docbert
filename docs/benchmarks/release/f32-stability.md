# Why we excluded a SciFact F32 timing

On the same F32 index, two runs of the historical CUDA server produced
different hybrid results. The [benchmark](README.md#rejected-historical-f32-timing)
stopped at the second pair. These checks isolate the cause. None of
the times from this experiment enter the release tables.

## What changed

In eight fresh processes, all 300 semantic results and 299 of 300
hybrid results were identical across runs. The only difference was
query **1088**. The historical server ordered documents with the same
semantic score according to hash table iteration order. It combined
the first 100 semantic and keyword results by reciprocal rank fusion
(RRF) before returning the top ten. A tie below the visible ten could
therefore change a hybrid result.

Papers 26735905 and 24282306 both scored **16.64445686340332** in
semantic search (F32 bits `0x418527d9`). They shared ranks 25 and 26.
Paper 24282306 was eighth in keyword search. RRF sums `1 / (60 + rank)`
from each list, rounding each term and sum to F32.

| Paper    | Keyword rank | Semantic rank | Hybrid score | Hybrid rank |
| -------- | -----------: | ------------: | -----------: | ----------: |
| 24282306 |            8 |            25 |  0.026470589 |           9 |
| 4889228  |           21 |            11 |  0.026430186 |     9 or 10 |
| 24282306 |            8 |            26 |  0.026333790 |          10 |

Five processes put 24282306 ninth and three put it tenth. The only
judged positive, 37549932, kept its position. Recall and nDCG alone
would miss this difference. Eight calls in one additional process
also produced both orders. Frequencies can vary.

## Isolate the tie

I built the historical server twice with the same two-line change,
once breaking semantic ties by ascending numeric document ID and once
by descending ID. Each control reproduced one of the two full hybrid
hashes from the rejected run. Across the three builds every other hybrid
response matched. The 300 semantic top tens had the same digest
(`e512cf7a67…`) in all 12 processes.

| Historical server | Processes | Paper 24282306 ninth (`8ce5109d56…`) | Tenth (`1f176fcaa5…`) |
| ----------------- | --------: | -----------------------------------: | --------------------: |
| Original          |         8 |                                    5 |                     3 |
| Ascending key     |         2 |                                    0 |                     2 |
| Descending key    |         2 |                                    2 |                     0 |

The [candidate](../../../crates/docbert-core/src/search.rs) breaks
semantic ties by ascending numeric document ID before truncation.
On the historical index its corrected encoder already separates
26735905 and 24282306 (16.644436 and 16.644400). The independent
sort test `tied_chunk_owners_have_the_same_rank_in_every_input_order`
still exercises exact ties. Four fresh processes
on that index using the shortlist returned identical responses.
Another four on a fresh index using automatic exhaustive scoring
agreed with each other and the [resident comparison](scifact-f32-resident.json.gz).
The two configurations have different rankings.

## Verify both orders without a GPU

The [two input lists](checks/scifact-f32-q1088.csv) come from the old
server's `semantic_search` and `bm25_search` tools with `limit=100`
and `includeSnippet=false`. The [observations](checks/scifact-f32-stability.json)
include both top tens from `search` with `limit=10` and snippets off.
The response digests cover separate full 300-query replays with the
usual snippet setting. The document ID prefixes distinguish all
candidates for this query. Run from the repository root.

```bash
python3 -B - <<'PY'
import csv, json, struct
from pathlib import Path

root = Path("docs/benchmarks/release/checks")
obs = json.loads((root / "scifact-f32-stability.json").read_text())
with (root / "scifact-f32-q1088.csv").open() as f:
    rows = list(csv.DictReader(f))
assert [int(r["rank"]) for r in rows] == list(range(1, 101))
def f32(n):
    return struct.unpack("f", struct.pack("f", n))[0]

def leg(name):
    return [(r[name + "_id"], r[name + "_prefix"]) for r in rows]

bm, sem = leg("bm25"), leg("semantic")
assert len(dict(bm + sem)) == len(set(bm + sem)) == len({p for _, p in bm + sem})
assert [d for d, _ in sem[24:26]] == obs["semantic_tie"]["ascending_papers"]
assert {struct.pack(">f", float(r["semantic_score"])).hex() for r in rows[24:26]} == {"418527d9"}
for order in ("ascending", "descending"):
    if order == "descending":
        sem[24:26] = reversed(sem[24:26])
    scores = {}
    for ids in (bm, sem):
        for i, key in enumerate(ids, 1):
            scores[key] = f32(scores.get(key, 0) + f32(1 / (60 + i)))
    ranked = sorted(scores, key=lambda key: (-scores[key], key[1]))[:10]
    assert [[*key, scores[key]] for key in ranked] == obs["variants"][order]["hybrid_top10"]
    print(order, ranked[-2:])
PY
```

## Rebuild the control packages and replay

Use the [installed binaries](README.md#build-and-prepare), the
[fresh F32 fixture](README.md#replay-through-stdio) and the
[original F32 fixture](README.md#check-an-upgrade-on-disposable-data).
Apply the [ascending](tie-asc.patch) and [descending](tie-desc.patch)
patches to separate copies of the historical source. Both change only
the secondary key in the two semantic sorts. The candidate's encoder
and index changes stay out of these controls.

```bash
for order in asc desc; do
  cp -R "$work/13d1a8e144da" "$work/tie-$order"
  git -C "$work/tie-$order" apply "$PWD/$evidence/tie-$order.patch"
  nix --no-eval-cache build --max-jobs 2 --cores 4 \
    --out-link "$work/bin-$order" "path:$work/tie-$order#docbert-cuda"
done
```

The replay uses the same MCP harness and starts a new process on
each iteration. It compares the entire result including text and
structured fields. Run one process at a time.

```bash
PYTHONPATH=scripts python3 -B - "$work" "$old" "$bin" "$evidence" <<'PY'
import collections, json, os, runpy, sys
from pathlib import Path
from types import SimpleNamespace
from bench_fixture import digest
from scifact import read_archive

work, old, candidate, evidence = map(Path, sys.argv[1:])
_, queries, judgments = read_archive(work / "scifact.zip")
obs = json.loads((evidence / "checks/scifact-f32-stability.json").read_text())
replay = runpy.run_path("scripts/bench-mcp.py")["replay"]
for key in ("DOCBERT_MODEL", "DOCBERT_EMBEDDING_BATCH_SIZE"):
    os.environ.pop(key, None)
for name, expected in obs["comparisons"].items():
    exe = {"original": old, "current": candidate, "fresh": candidate}.get(
        name, work / f"bin-{name}" / "bin/docbert"
    )
    data = work / ("f32" if name == "fresh" else "old-f32") / "data"
    assert digest(data / "plaid.idx") == expected["index_sha256"]
    env = dict(os.environ, DOCBERT_DATA_DIR=str(data), DOCBERT_EMBEDDING_DTYPE="f32")
    args = SimpleNamespace(dataset="scifact", default_model=True, count=300,
                           tools=["semantic_search", "search"], cache_mib=None,
                           memory=False, samples=True, fits=name == "fresh")
    counts = collections.Counter()
    for i in range(expected["processes"]):
        out = replay(args, env, exe, expected["mode"], queries, judgments)
        assert out["semantic_search"]["digest"] == expected["semantic_search"]
        hybrid = out["search"]["digest"]
        assert hybrid in expected["search_counts"]
        counts[hybrid] += 1
    print(name, counts)
PY
```
