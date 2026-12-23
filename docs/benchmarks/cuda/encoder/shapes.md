# Can fresh indexing reuse a CUDA graph?

The [singleton query experiment](README.md) keeps the same 48 query
positions through the encoder. A fresh document index has far less shape
reuse. The [shape counter](shapes.rs) applies DocBERT's own Markdown
preparation, chunk planner, default model key, deduplication and GTE
tokenizer. It reproduces both release index sizes and projected pool row
counts. It runs on CPU without timing inference.

| Corpus                                                | Papers | Unique chunks | Valid tokens | Pooled rows | Encoder batches | Distinct shapes | Possible replays |
| ----------------------------------------------------- | -----: | ------------: | -----------: | ----------: | --------------: | --------------: | ---------------: |
| [SciFact](../../release/scifact-bf16-history.json.gz) |  5,183 |         9,000 |    1,602,186 |     812,287 |             141 |             139 |        2 (1.42%) |
| [SciDocs](../../release/scidocs-bf16-history.json.gz) | 25,657 |        37,567 |    5,958,655 |   3,026,227 |             587 |             581 |        6 (1.02%) |

These are **opportunities under a particular cache key**. Start with an
empty cache and assume every captured shape stays available. Use the
chunk count, longest sequence, sum of valid lengths, and whether the
batch has padding. Allow all per-token positions, offsets and masks to
change through device buffers. Every ordered list of lengths was unique.
No consecutive batches shared a shape. A single last-used slot would
have had zero hits. Different keys, input ordering, uniform corpora or
incremental sync can give different results.

The calculation follows a fresh index over all Markdown paths sorted
by relative filename. Submit 128 chunks at a time. Sort each submission
by decreasing length and use the encoder's budget of 64 × 300 tokens.
A batch takes as many remaining chunks as fit at the longest remaining
width. In particular, 64 is not a hard limit on the number of chunks.

## A separate opportunity after encoding

The [subsequent implementation and measurements](../embedding/README.md)
follow the estimate below. Copy only the valid vectors and the strict
upper triangle of the token similarity matrix to the CPU.
This applies the principle of [selecting needed rows in Strata](https://github.com/Niko1221/Strata/blob/dcdffb052c29d7268b7ada8e3e761ba32f438170/engine/src/q4lite/q4_engine.cu#L1778-L1796)
after the existing matrix products. See [the transfer](../../../../crates/docbert-core/src/embedding/cuda.rs)
and [Ward pooling's reads](../../../../crates/docbert-core/src/token_pool.rs).

| Corpus  | Dense F32 payload | Selected values | Reduction |
| ------- | ----------------: | --------------: | --------: |
| SciFact |          4.30 GiB |        1.41 GiB |     67.2% |
| SciDocs |         16.92 GiB |        4.99 GiB |     70.5% |

The [byte counts](shapes.json) sum over all submissions. With `b` chunks
padded to `w` tokens, the two dense arrays need `4 × b × w × (128 + w)`
bytes. For each chunk of valid length `n`, the packed arrays need
`4 × (128 × n + n × (n − 1) / 2)` bytes. These are payload estimates,
excluding metadata, device packing, CPU unpacking and synchronization.
The byte counts alone cannot predict a speedup. The change affects the
indexing pipeline after the encoder.

The [transfer probe](../embedding/README.md#transfer-volume) confirmed
the payload estimates on real tensors. The new transfer adds a four-byte
error flag per submission and sends two U32 fields per chunk to the GPU.
It preserves the dot-product shapes and precision, full finite-value
checks and distance order consumed by Ward. Since CPU pooling and GPU
encoding already overlap, the
[fresh build test](../embedding/README.md#end-to-end-time) timed the
complete pipeline and checked the stored records and PLAID bytes.

## Reproduce the counts

Use the [same snapshot and BEIR archives](README.md#reproduction).
Set `snapshot` to the local GTE directory and `work` to a directory
with `scifact.zip` and `scidocs.zip`. The comparison loads the published
package reports and checks their paper, chunk and pooled row counts.

```bash
set -euo pipefail
p="$PWD/docs/benchmarks/cuda/encoder"
tree=$(mktemp -d)
git archive 649894a86cb5 | tar -xf - -C "$tree"
cp "$p/shapes.rs" "$tree/crates/docbert-core/examples/encoder_shapes.rs"
export CARGO_TARGET_DIR="$tree/target" HF_HUB_OFFLINE=1
nix develop -c cargo build --locked --manifest-path "$tree/Cargo.toml" \
  -p docbert-core --example encoder_shapes
PYTHONPATH=scripts python3 -B - "$work" "$p" "$snapshot" "$tree" <<'PY'
import gzip, json, subprocess, sys
from pathlib import Path
from scifact import read_archive

work, p, snapshot, tree = map(Path, sys.argv[1:])
expected = json.loads((p / "shapes.json").read_text())
for ds in ("scifact", "scidocs"):
    papers, _, _ = read_archive(work / f"{ds}.zip", ds)
    source = tree / f"{ds}.json"
    source.write_text(json.dumps({k + ".md": v for k, v in papers.items()}))
    exe = tree / "target/debug/examples/encoder_shapes"
    actual = json.loads(subprocess.check_output([exe, snapshot, source]))
    assert actual == expected[ds]
    with gzip.open(p / f"../../release/{ds}-bf16-history.json.gz") as f:
        release = json.load(f)
    assert actual["papers"] == release["docs"]
    assert actual["chunks"] == release["layout"]["chunks"]
    assert actual["pooled_rows"] == release["layout"]["tokens"]
    print(ds, actual)
PY
```
