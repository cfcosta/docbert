# DocBERT MCP and CUDA release results

Measured December 22–23, 2026 UTC, on one Linux desktop with an
RTX 3080 Ti (12 GiB). These are local release-candidate measurements.
[Builds](benchmarks/release/builds.json) · [Reproduce or verify](benchmarks/release/README.md) · [CUDA correctness audit](cuda-audit.md) · [Strata review](strata.md)

## Suggested release notes

> DocBERT now serves editors and agents over stdio MCP. On BEIR SciFact
> with GTE-ModernColBERT-v1 in BF16, warm semantic search went from
> **62.30 to 3.99 ms at p50**, 75.53 to 4.88 ms at p99 and 84.96 to
> 7.25 ms at p100. Recall@10 rose from **55.61% to 86.89%**. Hybrid
> search went from **72.98 to 4.34 ms at p50**, 92.75 to 8.12 ms at
> p99 and 117.11 to 9.57 ms at p100. Hybrid Recall@10 rose from
> **73.68% to 85.79%**. We ran all 300 judged queries on one RTX 3080 Ti
> across eight alternating pairs of fresh processes. Both builds indexed
> the same 5,183 papers. Each p100 is the slowest of 2,400 measured
> warm requests. The new build scores all 9,000 chunks on this
> index, so rankings changed.
>
> On the original SciFact index with the same PLAID shortlist, both
> servers returned identical responses. In a four-pair repeat with
> CPU and GPU load checks, the median paired speedups were
> **16.80× for semantic search** and **13.48× for hybrid**.
> Larger indexes and CPU search keep the shortlist.
> CUDA scores all chunks automatically when
> the decoded index fits the 512 MiB cache budget.

![Warm p50, p99, p100 and Recall@10 for both SciFact search tools](benchmarks/release/scifact.svg)

### New embedding and indexing results

> DocBERT now checks token vectors and their pairwise similarities
> on the GPU and sends the CPU just the values it needs for clustering.
> On SciFact this cut transfer volume by **67.2%**. Building a fresh
> index for 5,183 papers took **19.5% less time at the median** on
> one RTX 3080 Ti. Across eight runs per build, p50 / p99 / p100 went
> from **15.841 / 16.716 / 16.716 s** to **12.751 / 14.068 / 14.068 s**.
>
> On SciDocs, with 25,657 papers, the GPU sent **70.5% fewer bytes**
> back to the CPU for clustering. Fresh indexing took **19.0% less time
> at the median**. The same three percentiles went from
> **56.304 / 60.522 / 60.522 s** to **45.604 / 50.413 / 50.413 s**.
> The new path won all 16 pairs in this first round. Every stored
> embedding and both complete PLAID indexes matched.
>
> A second round with four more pairs per dataset cut median time
> by **18.5% on SciFact** and **15.4% on SciDocs**. Across both rounds,
> packing was faster in **23 of 24 pairs**. The slowest SciDocs build
> in the repeat took slightly longer with packing.
>
> For repeated queries, set `DOCBERT_CUDA_QUERY_GRAPH=1` on the MCP
> server to reuse the GPU operations for the default BF16 encoder.
> Warm query embedding took **11.5–12.8% less time at p50** across two
> runs on each of SciFact and SciDocs. All 1,300 queries produced the
> same vectors. Across those comparisons, the median full MCP request
> took **3.9–6.1% less time** for semantic search and **2.9–3.9% less**
> for hybrid search. Replay costs extra time on the first query and used
> 32 MiB more GPU memory in our server samples. It stays off by default
> because p99 and the slowest call improved in some runs and got worse
> in others.

![Both rounds of fresh indexing and warm query embedding on SciFact and SciDocs, with p50, p99 and p100](benchmarks/cuda/embedding/embedding.svg)

These are [separate comparisons](benchmarks/cuda/embedding/README.md)
against the corrected implementation. Both keep the same precision,
attention, scoring policy and stored format. The transfer happens after
the document encoder. We measured eight runs per build in the first
indexing round and four in the repeat. In each round p99 and p100 both
select the slowest observed build. Full search includes
more work than embedding the query. The [MCP measurements](benchmarks/cuda/embedding/README.md#search-through-mcp)
include first use, both search tools and unchanged-code controls.
The graph and transfer changes preserve rankings. The earlier recall
improvement came from scoring all chunks on eligible CUDA indexes.

We ran the [second indexing round](benchmarks/cuda/embedding/README.md#independent-repeat)
after seeing a large difference between two runs of the same executable
on the shared desktop. SciFact went from 15.776 / 15.845 / 15.845 s to
12.862 / 12.928 / 12.928 s at p50 / p99 / p100. SciDocs went from
60.474 / 61.375 / 61.375 s to 51.152 / 61.862 / 61.862 s. The repeat
controls moved 2.2% and 0.06% at the median, respectively.

The MCP follow-up covered 126,200 timed requests including controls.
On the SciFact repeat, the whole semantic request fell from
4.087 / 4.967 / 11.550 ms to 3.868 / 4.831 / 6.498 ms at p50 / p99 / p100.
On the SciDocs repeat, hybrid went from 7.771 / 11.162 / 15.882 ms
to 7.517 / 11.982 / 33.414 ms. All four semantic comparisons improved
at all three percentiles. Hybrid improved consistently only at p50.
The study keeps every measured request, including the
[slowest SciDocs call](benchmarks/cuda/embedding/README.md#revisiting-the-slowest-request).

### How we isolated the improvement

1. We pinned the weights and GPU libraries, then checked the full
   encoder against the original F32 model. One idea for speeding up
   document encoding passed at batch 64 but changed 99,493 valid
   vector components at batch 16. We [rejected that change](benchmarks/cuda/encoder/documents.md#why-two-shortcuts-failed).
2. We moved the selection step after the model's matrix products.
   The GPU still checks every value for NaNs and infinities. We compared
   the exact inputs to clustering, then checked the records and index
   produced by each fresh build.
3. We measured [document encoding on its own](benchmarks/cuda/embedding/README.md#encoder-alone).
   At batch 64 the candidate processed 1,189 generated documents/s.
   For 128 documents, p50 / p99 / p100 was
   107.325 / 111.759 / 116.492 ms before and
   107.520 / 111.574 / 111.790 ms after. The raw encoder speed held
   steady. The gain came from moving less data after encoding.
4. We checked the other optimization, query replay, separately.
   Both CUDA builds produced [identical score exports](cuda-audit.md#query-replay).
   An independent CPU calculation on the same compressed indexes
   matched all 1,300 exhaustive top tens in order. We then timed
   requests through the installed MCP server with replay off and on.

## Upgrade

- The HTTP server, browser UI, chat, OAuth and upload tools have been
  removed. Configure the editor to launch [`docbert mcp`](mcp.md).
  The CLI still manages collections, indexing, diagnostics and queries.
  Existing files and retired database records are left in place.
- With all collection roots accessible, run
  `docbert rebuild --refresh-embeddings` once for an existing CUDA
  ModernBERT store. The cache key cannot distinguish earlier kernel
  outputs. A normal rebuild can reuse them. `reindex` only retrains PLAID.
- CUDA ModernBERT still defaults to BF16. To prioritize agreement with
  the original encoder, set `DOCBERT_EMBEDDING_DTYPE=f32` on both the
  indexer and MCP server and refresh the vectors. Both modes store BF16
  components and use two-bit PLAID residuals here.
- The [release workflow](../.github/workflows/release.yml) builds CPU
  binaries for Linux and Metal for Apple Silicon. These CUDA numbers
  use the [Nix CUDA package](../README.md#with-nix). Confirm the
  selected backend with `docbert doctor`.

### What the refresh changes

I tested the upgrade on disposable copies of the old
[BF16](benchmarks/release/checks/refresh.json) and
[F32](benchmarks/release/checks/refresh-f32.json) SciFact stores.
At each precision, refreshing all roots reproduced the fresh
candidate's 9,000 embedding records, 5,183 chunk manifests, 9,000
ownership lists and 29,481,468-byte PLAID index. All 300 semantic and
300 hybrid responses matched. These tests left the originals intact.

The old F32 build produced different bytes for **all 9,000 embeddings**.
An [ordinary rebuild](benchmarks/release/scifact-f32-reuse.json.gz)
retained every old vector and reproduced the old PLAID file. In this
one upgrade test the CLI reported 2.19 seconds for ordinary rebuilding
and 62.8 seconds for the full refresh. Each had a single observation.

With the new F32 server scoring all chunks in both cases, refreshing
changed 16 semantic and 14 hybrid first hits. The ordered top ten
changed for 292 and 282 queries, respectively. Semantic Recall@10
fell from 87.49% to 86.82% and nDCG@10 rose from 0.7539 to 0.7578.
Hybrid Recall@10 stayed at 85.31%. Use the refresh to bring stored
vectors into agreement with the corrected encoder. Relevance can
move in either direction.

I excluded the [historical F32 timing comparison](benchmarks/release/README.md#rejected-historical-f32-timing).
The old server's [semantic tie on query 1088](benchmarks/release/f32-stability.md)
swapped two hybrid results without changing Recall@10 or nDCG@10.
Changing only the tie order reproduced both full response hashes.
The new server orders equal scores by document ID. The upgrade
comparisons above use that server on both copies.

## How to read the measurements

For the earlier MCP release comparison, the [historical package](benchmarks/release/scifact-bf16-history.json.gz)
is `13d1a8e144da`, after web removal and toolkit compatibility, before
the numerical and performance changes. The candidate is `b4d6c3e84a72`.
Both used CUDA 13.2, cuBLASLt 130403, driver 595.45.04, six Rayon threads
and the [same GTE snapshot](https://huggingface.co/lightonai/GTE-ModernColBERT-v1/tree/25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639)
under the built-in model name. Earlier development runs used different
chunk IDs or one chunk per paper. Use the packaged runs here for release
comparisons.

Each earlier MCP measurement covers a single client's full stdio round
trip with ten results and snippets. The harness calls `semantic_search`,
then hybrid `search`, with five warmups per tool. Both the tables and
the figures pool individual warm calls by tool and build. Paired speedups
use process medians. First semantic requests are timed separately after initialization
and status. In these paired runs each arm has four to eight first calls,
so p99 and p100 coincide. Repetition estimates timing variability.
It adds no new relevance judgments.

The [SciFact](benchmarks/release/scifact.csv) and
[SciDocs](benchmarks/release/scidocs.csv) CSVs contain full precision
values, hashes and raw report filenames. The 21 reports cover
**207,000 measured MCP requests** across all arms and repetitions,
excluding warmups. All raw times and ranked IDs are
[available for verification](benchmarks/release/README.md#check-the-numbers-without-a-gpu).

The follow-up isolates the changes after `001cbd71101d`. Query replay
landed in `f74070b71395`. Packed transfers landed in `ff91a022c1eb`.
For query timing, the same executable ran with the flag off and on.
For indexing, both builds had replay off. The embedding chart shows
pooled p50, p99 and p100. Its
[CSV](benchmarks/cuda/embedding/latency.csv) keeps first calls, warm
queries, readback, complete syncs and MCP requests separate.

## Fresh indexes with each build's defaults

**These comparisons change the index and can change rankings.** Treat
the measured times as before and after results. The identical-response
comparisons below isolate speed. Recall@10 is the mean fraction of
judged relevant papers returned. nDCG@10 gives more credit to relevant
papers nearer the top.

### Latency across all warm requests

Each cell shows the historical package → release candidate in
milliseconds. The sample count is per tool and build. Each p50 is
the median of those calls, p99 uses nearest rank and p100 is the
slowest observed call. Load on this shared desktop affected the tail.
The [SciFact](benchmarks/release/scifact-bf16-history.json.gz) and
[SciDocs](benchmarks/release/scidocs-bf16-history.json.gz) reports
retain every request time. Only SciFact fit the default CUDA cache
budget for exhaustive scoring. These runs predate the
[experimental encoder graph](benchmarks/cuda/encoder/README.md).

| Corpus  | Tool     | Calls |         p50 ms |         p99 ms |          p100 ms |
| ------- | -------- | ----: | -------------: | -------------: | ---------------: |
| SciFact | Semantic | 2,400 |   62.30 → 3.99 |   75.53 → 4.88 |     84.96 → 7.25 |
| SciFact | Hybrid   | 2,400 |   72.98 → 4.34 |   92.75 → 8.12 |    117.11 → 9.57 |
| SciDocs | Semantic | 4,000 |  282.54 → 8.38 | 605.01 → 17.31 |   768.81 → 26.80 |
| SciDocs | Hybrid   | 4,000 | 295.05 → 11.39 | 641.64 → 26.73 | 2,471.12 → 69.90 |

### Retrieval quality and startup

| Corpus  | Tool     |       Recall@10 |         nDCG@10 |
| ------- | -------- | --------------: | --------------: |
| SciFact | Semantic | 55.61% → 86.89% | 0.5085 → 0.7520 |
| SciFact | Hybrid   | 73.68% → 85.79% | 0.6417 → 0.7401 |
| SciDocs | Semantic |   6.41% → 6.47% | 0.0668 → 0.0673 |
| SciDocs | Hybrid   | 10.71% → 10.67% | 0.1035 → 0.1033 |

On SciFact the first semantic request took **798 → 737 ms** at p50
and 847 → 755 ms at both p99 and p100.
It includes lazy loading. The eight warm semantic p50s ranged from
61.33 to 63.45 ms before the changes and 3.89 to 4.07 ms afterward.
The corresponding hybrid ranges were 72.09–73.90 and 4.26–4.46 ms.
Two corrected indexes can have different rankings if the model name
changes, even with identical weights.

**SciDocs retained the shortlist in both builds.** Across
[four pairs](benchmarks/release/scidocs-bf16-history.json.gz) on
1,000 judged queries, the first semantic request took
**1,182 → 1,506 ms** at p50 and 1,275 → 1,869 ms at p99 and p100. The candidate's warm semantic p50 ranged from
6.39 to 9.68 ms and hybrid from 8.21 to 15.14 ms. Other programs
continued to use the GPU. The [device samples](benchmarks/release/checks/device-load.csv)
recorded a median of 16% for other processes' combined SM utilization.
The measurements include this variability.

Semantic Recall@10 went from 6.41% to 6.47% and hybrid slipped
from 10.71% to 10.67%. The semantic winner changed on 37 queries
and the hybrid winner on 13. The ordered top ten changed on 613
and 424 queries, respectively.
Semantic recall improved on four queries and fell on one. Hybrid
improved on two and fell on four. The other queries had unchanged
recall. The [index replay](cuda-audit.md#why-the-scidocs-index-changed)
reproduced both files by changing how training resolves exact ties.
On the original BF16 indexes the new server using the shortlist
[matched all 2,600 responses](cuda-audit.md#isolate-training-from-search)
from the old server across both corpora.

The [first SciDocs run](benchmarks/release/scidocs-bf16-shared.json.gz)
overlapped another GPU workload. Across those four pairs, the candidate's
warm semantic p50 / p99 / p100 were 7.08 / 14.69 / 18.91 ms and
hybrid took 10.04 / 20.85 / 25.28 ms. Each build reproduced its rankings and full response digests
in both runs. The candidate also matched the separate automatic
selection control. We keep the two timing samples separate.

## Timing with identical full responses

Pair order alternates between AB and BA. All measured results,
including scores, order, text and structured fields, matched between
processes. Speedup is the median paired p50 ratio. The two medians
alone can give a different ratio. Each latency column pools all calls
per tool and build, with the count in the Calls column.

### New server on the original indexes

This test keeps the original BF16 files and the original ranking
policy. I compared `13d1a8e144da` with `b4d6c3e84a72` using
`DOCBERT_PLAID_SEARCH=shortlist` for the candidate. The ratios cover
the complete MCP request, including the encoder, PLAID, metadata,
document reads and reply. Both builds used the shortlist. This
comparison excludes the new exhaustive GPU cache.

The candidate was faster in [all 31,200 matched warm requests](benchmarks/release/README.md#compare-individual-requests-on-the-same-index).
SciFact contributed 7,200 comparisons across two sessions and SciDocs
contributed 24,000 across three. Each corpus had 12 pairs for each
tool. These counts exclude the first request and the other warmups.

![SciFact speedups and warm p50, p99 and p100 for identical responses in both sessions](benchmarks/release/matched.svg)

**Repeat with load checks.** After observing substantial timing
variation, I ran four new pairs with the same inputs. I checked
[CPU and GPU activity](benchmarks/release/README.md#background-load)
before starting and sampled both throughout. The range spans the
smallest and largest ratios across these four pairs.

| Corpus                                                             | Tool     | Calls |        p50 ms |         p99 ms |        p100 ms | Paired speedup | Observed range | Wins |
| ------------------------------------------------------------------ | -------- | ----: | ------------: | -------------: | -------------: | -------------: | -------------: | ---: |
| [SciFact](benchmarks/release/scifact-bf16-original-repeat.json.gz) | Semantic | 1,200 |  63.26 → 3.79 |  109.96 → 7.04 | 149.68 → 11.15 |         16.80× |   16.19–17.10× |  4/4 |
| SciFact                                                            | Hybrid   | 1,200 |  76.39 → 5.72 |  111.31 → 9.17 | 152.09 → 10.28 |         13.48× |   13.06–13.56× |  4/4 |
| [SciDocs](benchmarks/release/scidocs-bf16-original-repeat.json.gz) | Semantic | 4,000 | 279.22 → 5.55 |  591.48 → 8.97 | 900.05 → 13.24 |         49.78× |   49.40–65.85× |  4/4 |
| SciDocs                                                            | Hybrid   | 4,000 | 287.66 → 7.44 | 610.93 → 11.03 | 859.90 → 21.52 |         38.26× |   37.58–67.12× |  4/4 |

SciFact first semantic requests took 792 → 715 ms at p50 and
850 → 746 ms at p99 and p100.
Across 19 samples, the one-minute CPU load average ranged from
2.98 to 10.27 on the 32-thread host.

SciDocs first semantic requests took 1,090 → 827 ms at p50 and
1,104 → 831 ms at p99 and p100.
CPU load rose during this longer run. Across 265 samples the median
one-minute load was 4.94 and the maximum was 89.28. The candidate's
four semantic p50s ranged from 5.52 to 5.61 ms and hybrid from
7.38 to 7.51 ms. The old hybrid p50 reached 504.29 ms in one process.
**Avoid quoting the SciDocs ratios without the load caveat.**

**SciDocs confirmation.** I ran [another four pairs](benchmarks/release/scidocs-bf16-original-confirm.json.gz)
with [CPU load recorded for each process](benchmarks/release/README.md#check-load-by-process-on-scidocs).
All 8,000 paired warm requests had matching results. First semantic
requests took 1,074 → 813 ms at p50 and 1,077 → 826 ms at p99 and p100.

| Tool     | Calls |        p50 ms |         p99 ms |        p100 ms | Paired speedup | Observed range | Wins |
| -------- | ----: | ------------: | -------------: | -------------: | -------------: | -------------: | ---: |
| Semantic | 4,000 | 273.81 → 5.55 |  534.42 → 9.02 | 985.34 → 14.77 |         48.65× |   48.37–53.81× |  4/4 |
| Hybrid   | 4,000 | 281.83 → 7.43 | 566.65 → 11.19 | 712.38 → 16.08 |         37.88× |   37.38–39.32× |  4/4 |

In pair one the [median one-minute load](benchmarks/release/checks/scidocs-processes.csv)
was 19.57 during A and 5.14 during B. That pair produced the largest
ratios. In pairs two through four, all one-second observations of this
counter stayed below five in both arms. Semantic p50 ranged from
269.58 to 271.46 ms for A and 5.54 to 5.59 ms for B in those pairs.
The summary retains every pair. Treat these as shared desktop results.

**First session.** These measurements used the same binaries and
files. The CPU and GPU workloads differed between sessions, so each
has its own summary.

| Corpus                                                            | Tool     | Calls |         p50 ms |         p99 ms |          p100 ms | Paired speedup | Observed range | Wins |
| ----------------------------------------------------------------- | -------- | ----: | -------------: | -------------: | ---------------: | -------------: | -------------: | ---: |
| [SciFact](benchmarks/release/scifact-bf16-original-index.json.gz) | Semantic | 2,400 |   71.80 → 5.43 | 177.73 → 14.96 |   324.70 → 71.03 |         16.35× |   12.35–19.57× |  8/8 |
| SciFact                                                           | Hybrid   | 2,400 |   85.30 → 9.25 | 254.79 → 23.37 |   874.46 → 53.09 |         10.99× |    6.51–13.90× |  8/8 |
| [SciDocs](benchmarks/release/scidocs-bf16-original-index.json.gz) | Semantic | 4,000 |  278.72 → 9.14 | 793.93 → 21.01 | 3,691.95 → 42.14 |         34.98× |   27.53–40.11× |  4/4 |
| SciDocs                                                           | Hybrid   | 4,000 | 289.80 → 12.93 | 673.60 → 24.58 | 1,662.91 → 39.07 |         22.79× |   20.01–44.12× |  4/4 |

SciFact first semantic requests took 1,015 → 1,057 ms at p50 and
1,606 → 1,658 ms at p99 and p100 with four wins in eight pairs.
On SciDocs these requests took 1,651 → 1,377 ms at p50 and
2,030 → 2,508 ms at p99 and p100 with two wins in four pairs.
The [host was busy](benchmarks/release/README.md#background-load)
during the first SciDocs pair. The hybrid ratio reached 44.12× in
that pair, compared with 20.01–22.93× in the other three.

### Later search changes on corrected indexes

The intermediate build `a3f200d96f72` already had the corrected
arithmetic, the 512 MiB policy and GPU caching. I ran it and the
candidate on the same fresh BF16 index for each corpus. These
comparisons include changes to score reduction, reading document
metadata and overlapping keyword search with semantic search.
SciDocs also uses the new CUDA centroid scorer for large shortlists.

| Comparison                                                                | Tool     | Calls |       p50 ms |        p99 ms |       p100 ms | Paired speedup | Wins |
| ------------------------------------------------------------------------- | -------- | ----: | -----------: | ------------: | ------------: | -------------: | ---: |
| [SciFact, all chunks](benchmarks/release/scifact-bf16-same-index.json.gz) | Semantic | 2,400 |  4.58 → 4.03 |   5.59 → 5.08 |  14.06 → 7.33 |          1.13× |  8/8 |
| SciFact                                                                   | Hybrid   | 2,400 |  8.31 → 4.44 |  12.65 → 8.18 |  17.99 → 9.16 |          1.88× |  8/8 |
| [SciDocs, shortlist](benchmarks/release/scidocs-bf16-same-index.json.gz)  | Semantic | 6,000 | 13.05 → 5.57 |  21.60 → 7.42 | 50.34 → 16.33 |          2.34× |  6/6 |
| SciDocs                                                                   | Hybrid   | 6,000 | 20.46 → 7.44 | 32.87 → 10.95 | 79.93 → 14.23 |          2.73× |  6/6 |

These gains apply to warm queries. First semantic requests on SciFact
took 772 → 771 ms at p50 and 806 → 790 ms at p99 and p100. SciDocs
took 818 → 806 ms at p50 and 833 → 822 ms at p99 and p100.

### Caching versus streaming

Both arms use the candidate. Each scores every indexed chunk.
The control runs the same cached configuration twice per pair.

| Comparison                                                                                     | Tool     | Calls |        p50 ms |        p99 ms |        p100 ms | Paired speedup | Wins |
| ---------------------------------------------------------------------------------------------- | -------- | ----: | ------------: | ------------: | -------------: | -------------: | ---: |
| [SciFact BF16, streamed → cached](benchmarks/release/scifact-bf16-resident.json.gz)            | Semantic | 2,400 |  14.90 → 3.99 |  18.48 → 4.97 |   23.03 → 7.26 |          3.70× |  8/8 |
| SciFact BF16                                                                                   | Hybrid   | 2,400 |  15.09 → 4.42 |  18.01 → 8.44 |   20.20 → 9.88 |          3.47× |  8/8 |
| [SciFact F32, streamed → cached](benchmarks/release/scifact-f32-resident.json.gz)              | Semantic | 1,800 |  17.57 → 6.26 |  20.59 → 7.86 |   21.41 → 8.57 |          2.80× |  6/6 |
| SciFact F32                                                                                    | Hybrid   | 1,800 |  17.92 → 6.59 |  20.84 → 8.58 |   24.96 → 9.53 |          2.71× |  6/6 |
| [SciDocs BF16, streamed → cached at 1,536 MiB](benchmarks/release/scidocs-bf16-opt-in.json.gz) | Semantic | 4,000 |  53.97 → 8.98 | 82.51 → 14.02 | 151.87 → 20.89 |          6.11× |  4/4 |
| SciDocs BF16                                                                                   | Hybrid   | 4,000 | 54.16 → 10.56 | 88.18 → 23.39 | 184.82 → 89.42 |          5.20× |  4/4 |
| [SciFact BF16 control](benchmarks/release/scifact-bf16-control.json.gz)                        | Semantic | 1,800 |   4.07 → 4.09 |   5.10 → 5.14 |    7.91 → 8.00 |         0.994× |  1/6 |
| SciFact BF16 control                                                                           | Hybrid   | 1,800 |   4.47 → 4.44 |   8.03 → 8.22 |    9.68 → 9.52 |         1.003× |  4/6 |

The complete candidate responses also matched across the SciFact BF16
history, streaming and control runs. The eight semantic p50 ratios
ranged from **3.64× to 3.93×** for caching, compared with 0.987× to
1.018× across the six unchanged pairs. Hybrid ratios were 3.34× to
3.52× for caching and 0.978× to 1.026× for the control. These ranges
are observed extremes. Avoid multiplying improvements measured at
different stages.

## What the shortlist misses

This comparison holds the candidate, its encoder and its index fixed.
Only the set of scored chunks changes. Each row reports a paired
query bootstrap interval on the change in Recall@10, in percentage
points. Higher, same and lower count **queries**, including partially
recovered relevant sets. The interval describes this query sample.

| Index                                                             | Tool     | Shortlist → all chunks |  Change, 95% interval | Higher / same / lower |
| ----------------------------------------------------------------- | -------- | ---------------------: | --------------------: | --------------------: |
| [SciFact BF16](benchmarks/release/checks/scifact-bf16-delta.json) | Semantic |        55.61% → 86.89% | +31.28 [25.76, 36.81] |         104 / 190 / 6 |
| SciFact BF16                                                      | Hybrid   |        73.68% → 85.79% |  +12.11 [8.50, 15.83] |          38 / 262 / 0 |
| [SciFact F32](benchmarks/release/checks/scifact-f32-delta.json)   | Semantic |        58.76% → 86.82% | +28.07 [22.80, 33.60] |          92 / 202 / 6 |
| SciFact F32                                                       | Hybrid   |        75.04% → 85.31% |  +10.27 [6.70, 14.10] |          36 / 260 / 4 |
| [SciDocs BF16](benchmarks/release/checks/scidocs-bf16-delta.json) | Semantic |         6.47% → 19.48% | +13.01 [11.76, 14.30] |        437 / 521 / 42 |
| SciDocs BF16                                                      | Hybrid   |        10.67% → 18.27% |    +7.61 [6.61, 8.66] |        301 / 654 / 45 |

**The same recall can hide different rankings.** On SciFact, the
historical and corrected shortlists had identical Recall@10 in both
tools. Their ordered top tens differed on 14 semantic and 19 hybrid
queries. Switching from the corrected shortlist to all chunks changed
109 semantic first hits and 51 hybrid first hits.

The six BF16 semantic recall losses on SciFact were reproducible.
Each row below follows one relevant paper displaced by higher-scoring
papers. CPU PyTorch computed its rank independently from the stored
index. The [F32 loss list](benchmarks/release/checks/scifact-f32-scores.json)
is different.

| Query ID | Paper ID | Shortlist rank | All chunks, GPU | All chunks, CPU |
| -------: | -------: | -------------: | --------------: | --------------: |
|       13 |  1606628 |             10 |              20 |              20 |
|      132 |  7975937 |              5 |              11 |              11 |
|      275 | 14241418 |             10 |              13 |              13 |
|      690 | 18750453 |              8 |              17 |              17 |
|      830 |  1897324 |              6 |              16 |              16 |
|     1175 | 31272411 |              5 |              14 |              14 |

Exhaustive scoring still operates on pooled, quantized rows. It passes a
bounded number of chunk hits to owner lookup. Collections, shared
chunks and repeated owners can affect document retrieval. More complete
scoring need not improve relevance on every query or corpus.

## Cache eligibility and cost

The [automatic policy](mcp.md#semantic-search-settings) uses the
conservative bound `4 × tokens × dimension + 8 × chunks` in bytes.
At most 512 MiB qualifies on CUDA. CPU and larger CUDA indexes use
the shortlist. A qualifying search streams instead when there is less
than 256 MiB of spare VRAM beyond the bound. The model, allocator,
concurrent requests and scratch space also consume VRAM.

| Corpus  | Papers | Judged queries | Chunks | Pooled rows |  Cache bound | Default    |
| ------- | -----: | -------------: | -----: | ----------: | -----------: | ---------- |
| SciFact |  5,183 |            300 |  9,000 |     812,287 |   396.69 MiB | All chunks |
| SciDocs | 25,657 |          1,000 | 37,567 |   3,026,227 | 1,477.94 MiB | Shortlist  |

On the [SciDocs selection control](benchmarks/release/scidocs-bf16-auto.json.gz),
automatic selection matched a forced shortlist through four pairs.
Automatic warm p50 / p99 / p100 over 4,000 calls per tool were
5.60 / 8.52 / 16.95 ms semantic and 7.40 / 10.92 / 15.93 ms hybrid. One
[streamed exhaustive run](benchmarks/release/scidocs-bf16-exhaustive.json.gz)
of 1,000 calls per tool took 48.93 / 54.74 / 56.05 ms semantic and
49.81 / 56.09 / 58.47 ms hybrid. These modes give different answers.

**Optional larger cache.** Setting `DOCBERT_PLAID_CACHE_MIB=1536` in
automatic mode let the same build score every SciDocs chunk from GPU
memory. The [cache comparison](#caching-versus-streaming) covers
4,000 warm requests per tool in this configuration.
Recall@10 rose from 6.47% to 19.48% for semantic search and from
10.67% to 18.27% for hybrid compared with the default shortlist.
Caching and streaming returned identical exhaustive results. Preparing
the cache cost time up front. First semantic requests went from
1,376 to 1,458 ms at p50 and 1,486 to 1,663 ms at p99 and p100. Caching won only
one of the four first requests.

The [CPU control](benchmarks/release/checks/cpu-policy.json) used the
same 396.69 MiB SciFact F32 index that qualifies on CUDA. The CPU
package took the shortlist on every request. Automatic and forced
shortlist modes returned identical responses for all 300 semantic and
300 hybrid queries. Recall@10 was 58.76% and 75.04%, respectively.
The CUDA F32 shortlist had the same recall, though its full semantic
response digest differed from the CPU digest. The 300 ordered top tens
and all metadata matched. Of 3,000 returned semantic scores, 1,875
differed by at most 0.00001145. Three summaries rounded a score
differently at three decimal places. All 300 hybrid responses matched
in full. This comparison includes query encoding on each device.

### Measured GPU memory

[Separate memory replays](benchmarks/release/checks/memory.json)
sampled the server PID via `nvidia-smi` after five semantic warmups and
after both complete query sets. Each row is one process. The cache
column counts only the GPU row and offset buffers. The other two
columns include the rest of the server's GPU allocation at those
instants. These are snapshots. Peaks may be higher and the allocator
can reuse storage between operations.

| Index        | Mode                   | Cache MiB | Process after warmup MiB | Process after replay MiB |
| ------------ | ---------------------- | --------: | -----------------------: | -----------------------: |
| SciFact BF16 | Auto, all chunks       |    396.66 |                    1,052 |                    1,052 |
| SciFact BF16 | Stream all chunks      |         0 |                      668 |                      700 |
| SciFact BF16 | Shortlist              |         0 |                      700 |                      732 |
| SciFact F32  | Auto, all chunks       |    396.66 |                    1,334 |                    1,334 |
| SciDocs BF16 | Auto, shortlist        |         0 |                      700 |                      732 |
| SciDocs BF16 | Auto, 1,478 MiB budget |  1,477.79 |                    2,172 |                    2,172 |

Four additional BF16 replays tested the nearest whole MiB on either
side of each bound. At 396 MiB on SciFact and 1,477 MiB on SciDocs,
automatic selection retained zero bytes and matched the forced
shortlist. At 397 and 1,478 MiB it cached the rows and matched
streamed exhaustive scoring. All comparisons checked the full
semantic and hybrid responses. The two lower budgets each used
700 MiB at both sampling points. The 397 MiB run used 1,052 MiB
at both points.

### Cache correctness during replacement

In a [live index replacement test](benchmarks/release/README.md#replace-a-loaded-index)
one server handled both BF16 SciFact indexes. Both files were
29,481,468 bytes and I fixed their modification times to match.
With exhaustive scoring the complete semantic responses differed on
300 queries and hybrid responses on 55. The ordered top tens differed
on 17 and 19 queries, respectively. Scores alone can reveal stale data.

All [2,400 successful responses](benchmarks/release/checks/reload.json)
matched their streamed references across two replacements, removal
and restoration. Both tools returned the expected error while the
index was missing. This test covers Linux file replacement between
queries. The [other databases commit separately](storage.md#plaid-index-and-cuda-cache).

I also kept MCP connected during [real CLI updates](benchmarks/release/README.md#sync-while-mcp-stays-connected)
to a five-note collection. After indexing, adding, editing, refreshing
and deleting, all 660 live searches agreed with newly started servers
across 11 sessions on CPU and CUDA. In a separate F32 trial one
dispatch could not be classified. Its response also matched.

## Fresh indexing

In the earlier [six paired SciFact syncs](benchmarks/release/checks/sync.json),
p50 went from **39.23 to 16.42 seconds**. Both p99 and p100 went from
45.73 to 16.63 seconds. With six observations per arm, p99 selects
the maximum. The median paired speedup was **2.38×** with 6/6 wins.
The starting package `a3f200d96f72` already had corrected
indexing arithmetic. The candidate includes batched LMDB writes and
later optimizations. The stopwatch covers the full `sync` process
after collection registration on local NVMe. All 12 builds matched
every logical LMDB key and value, all 9,000 embeddings and the entire
PLAID file. The comparison excludes Tantivy segment bytes. These
measurements predate the [smaller CUDA transfers](benchmarks/cuda/embedding/README.md).

## What changed in CUDA

- Earlier ModernBERT CUDA attention could use a global window for widths
  66–129 with a 128-token local window. A requested F32 path could
  silently run attention in F16. The fixes also restore scaling after
  QK, F32 eager softmax and consistent blocked rows.
- PLAID now chooses the first equidistant centroid. On this BF16
  fixture, [three exact ties](cuda-audit.md#why-the-scifact-index-changed)
  in 2,185,491 comparisons changed 29 centroid IDs and 5,044 residual
  bytes after training. This explains the two different historical
  indexes despite identical stored embeddings.
- The [Strata review](strata.md#what-transfers-from-each-strata-model)
  covers model families, workload differences and the reasons to skip
  causal decoding, speculative generation and lower-precision shortcuts.
  We benchmarked DocBERT. No Strata token rates enter these comparisons.

These earlier isolated tests saved one median per process. Each row
reports the distribution of **12 process medians** per arm. Here p99 and
p100 both select the largest median. Individual request tails cannot be
reconstructed from these files. Each change won 12/12 pairs with matching
outputs. The workloads have distinct baselines.

| Workload                                                                                                          |          p50 ms |          p99 ms |         p100 ms | Paired speedup |
| ----------------------------------------------------------------------------------------------------------------- | --------------: | --------------: | --------------: | -------------: |
| [BF16, 128 documents at batch 64, QKV views](strata.md#read-q-k-and-v-from-one-projection)                        | 137.66 → 116.21 | 151.83 → 121.91 | 151.83 → 121.91 |          1.17× |
| [BF16 singleton query p50, QKV views](strata.md#read-q-k-and-v-from-one-projection)                               |     2.64 → 2.16 |     3.88 → 2.38 |     3.88 → 2.38 |          1.21× |
| [F32, 64 documents at batch 64, fused softmax](strata.md#fuse-eager-f32-attention-operations)                     | 439.33 → 383.41 | 446.89 → 387.45 | 446.89 → 387.45 |          1.16× |
| [Two-bit encoding, 65,536 rows and 256 centers](strata.md#pack-plaid-residuals-directly)                          |     9.01 → 4.46 |     9.24 → 4.75 |     9.24 → 4.75 |          2.00× |
| [Exhaustive search, GPU MaxSim reduction, 65,536 rows](strata.md#carry-the-packed-representation-through-scoring) |     2.45 → 1.69 |     2.52 → 1.74 |     2.52 → 1.74 |          1.45× |

The guarded dual projection improved some BF16 document batches.
The complete indexing trial did not establish a gain for that change
alone. F32 softmax improved document encoding without a consistent
query gain. See [dispatch limits](cuda-audit.md#verify-the-cuda-132-library-guard)
before transferring any number to another device.

## Correctness limits

**Custom kernels.** I built a [diagnostic package](cuda-audit.md#whole-pipeline-without-the-custom-kernels)
with all nine custom CUDA source files disabled. The two builds
produced identical stored embeddings and PLAID files at each tested
precision on SciFact. With all chunks scored, warm semantic latency
(p50 / p99 / p100) went from
19.76 / 36.24 / 144.14 to 3.96 / 5.07 / 7.46 ms in BF16. In F32,
they went from 24.77 / 60.72 / 156.04 to 6.28 / 11.50 / 39.99 ms.
All full responses matched across four pairs per precision, with
1,200 calls per arm and tool. This control includes the cost of extra
transfers for the host reductions.

**Encoder test.** On the [uncompressed SciFact test](cuda-audit.md#full-corpus-test-on-scifact),
corrected CUDA F32 agreed with both the original pylate-rs CUDA F32
encoder and eager CPU PyTorch on all 300 winners and top-ten sets.
The maximum absolute difference was 0.0000191 over 1,554,900 scores
against each. The previous DocBERT F32 maximum was 0.150484 against
PyTorch. These scores use unpooled tokens and a common CPU scorer.
In [nine final runs](cuda-audit.md#repeat-the-encoder-test-on-the-release-candidate)
across CUDA 12.9 and 13.2 with three cuBLASLt versions, the candidate
reproduced the corrected embedding bytes at each precision.

**Precision matters.** In that same diagnostic, BF16 changed 3/300
winners and F16 changed 2/300 versus eager F32. All three BF16
reference margins were below 0.001. BF16's largest score error was
0.107264. Do not claim F32 equivalence at lower precision.

**Stored index test.** CPU PyTorch independently decoded the packed
bytes and recomputed normalized MaxSim from the same query vectors.
The CUDA scores also had to reproduce the measured semantic rankings
for both policies. The 0.0001 acceptance limit applies to individual
scores. Each row below includes every query and every chunk.

| Index                                                              | Scores checked | Maximum CPU–CUDA error | Maximum CUDA shortlist vs full error on shared hits | Exact ordered top tens, CPU vs full |
| ------------------------------------------------------------------ | -------------: | ---------------------: | --------------------------------------------------: | ----------------------------------: |
| [SciFact BF16](benchmarks/release/checks/scifact-bf16-scores.json) |      2,700,000 |              0.0000191 |                                          0.00000763 |                             300/300 |
| [SciFact F32](benchmarks/release/checks/scifact-f32-scores.json)   |      2,700,000 |              0.0000191 |                                          0.00001144 |                             300/300 |
| [SciDocs BF16](benchmarks/release/checks/scidocs-bf16-scores.json) |     37,567,000 |              0.0000191 |                                          0.00000763 |                         1,000/1,000 |

All **42,967,000** scores passed. All **1,600** ordered top tens
matched. The two SciFact runs reuse the same 300 queries. This checks
the semantic scorer for stored data independently of encoder precision
and the hybrid ranking algorithm.

## Validation scope

### Query replay and packed transfers

The [follow-up checks](benchmarks/cuda/embedding/checks/validation.json)
passed 757 Rust tests on CPU, 807 on CUDA 13.2 and 41 Python tests.
The Rust totals include the normally ignored checks. Both builds
passed Clippy with warnings denied. The installed CUDA package also
served MCP correctly with replay requested in F32 and with the GPU
hidden. Both configurations use the ordinary encoder.

The [kernel audit](cuda-audit.md#query-replay-and-the-transfer-to-ward-pooling)
includes sanitizer runs, checks against the original F32 encoder and
tests for skipped or nonfinite values. We compared outputs at fixed
precision. Switching between BF16 and F32 can still change rankings.
The [build manifest](benchmarks/cuda/embedding/builds.json) identifies
the exact revisions and binaries used for this follow-up.

### Earlier MCP and scoring changes

The [earlier validation record](benchmarks/release/checks/validation.json)
covers x86-64 Linux on one GPU model. The CPU workspace passed 745 tests
plus all 11 normally ignored tests. The CUDA 13.2 workspace passed 797,
including GPU tests. The [two longer projection checks](cuda-audit.md#verify-the-cuda-132-library-guard)
ran separately. CUDA 12.9 passed 144 PLAID and 52 encoder library tests
with those same two exclusions. CPU and CUDA Clippy passed with warnings
denied. The installed CPU, CUDA BF16 and CUDA F32 configurations each
passed three stdio integration tests.

On the same three prepared indexes, a separate Cargo build using
cuBLASLt 130401 reproduced all six complete response digests from the
Nix package using 130403. Rebuilding a fresh index on another GPU,
library or model revision can still change low bits, ties and rankings.
The flake evaluated for the declared platforms.

In separate [packaging checks](benchmarks/release/README.md#check-the-linux-and-library-packages),
both Linux musl targets passed six CLI tests and three stdio tests
each. x86-64 ran natively. ARM64 ran in an emulated Linux guest.
These local cross builds used Zig for C dependencies. Native ARM64,
Apple Silicon, Metal and the hosted release pipeline remain untested.
An independent project built from the two library archives found the
expected winners and reproduced every score bit after reloading its
index on both CPU and CUDA.

Cargo warned that the original workspace pins yanked Serde 1.0.229
packages. The benchmark retains that lockfile. The fresh library
consumer resolved 1.0.230 and passed. See the [Cargo documentation](https://doc.rust-lang.org/cargo/commands/cargo-yank.html)
for how an existing lockfile affects resolution.
