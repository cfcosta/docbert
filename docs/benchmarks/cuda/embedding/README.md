# CUDA query embedding and document indexing

[Release figure](embedding.svg) · [Latency CSV](latency.csv) ·
[Reproduce or verify](reproduce.md) · [Builds and hardware](builds.json) ·
[Host load](checks/load.csv.gz) · [Checksums](SHA256SUMS)

DocBERT now has two independent paths for faster inference and indexing.

- CUDA [query replay](../../../mcp.md#cuda-query-replay) is automatic for
  eligible BF16 GTE queries. Recording the first eligible query lets later
  calls submit the whole sequence in one launch. Recording costs some
  time and memory. The slowest requests can still take longer.
- Fresh CUDA indexing automatically copies less data back to the CPU.
  Each chunk still passes through the entire encoder. The change saves
  time **after** the forward pass, before the CPU combines similar token
  vectors for storage. Existing indexes need no refresh for these two
  changes. See the [upgrade notes](../../../release-results.md#upgrade)
  for the older attention and compression corrections.

See the [numerical audit](../../../cuda-audit.md#query-replay-and-the-transfer-to-ward-pooling)
for the tests, the original F32 model comparison and the results of
switching indexes while requests were queued. Earlier experiments with
a [prototype query graph](../encoder/README.md) used a separate driver.
The timings here use the public encoder or the installed application.
The original comparison switched replay on and off in one build. For
the [automatic implementation](../automatic/README.md), we compared
separate builds with their defaults.

## What changed

The [Strata comparison](../../../strata.md) suggested two separate changes.

1. **Queries.** The repeated work is the same 22-layer forward pass. On
   an eligible query, record the GPU operations once. Replace the IDs,
   mask and end of the valid key prefix before each launch. The 48 query
   positions, GEMM shapes, BF16 projection, F32 normalization, attention
   window and score calculation stay the same. The result has its own
   storage. A worker keeps the graph, CUDA stream, constants and weight
   references alive together, even if MCP switches request threads.
2. **Documents.** Keep the full dot-product matrix. A CUDA block reads one
   padded row of vectors and similarities, checks all elements, and writes
   the valid vectors and strict upper triangle in the order the CPU needs.
   The host still computes the F32 clamped distances, converts them to F64,
   runs Ward linkage and takes the same ordered cluster means. No change to
   the index format, model precision, PLAID cache limit or shortlist rule.

The earlier [projection experiment](../encoder/documents.md) showed why
preserving matrix shapes matters. Removing padded rows before projection
changed valid embeddings at batch size 16. Here the selection happens
after the existing matrix products.

## Interpreting the numbers

All latency tables use elapsed wall time, including host work, in the unit
shown. For each arm, pool individual observations, take the middle value
or average of the two middle values at p50, select rank
`ceil(0.99 × count)` at p99 and retain the maximum at p100. With fewer
than 100 observations the last two columns coincide. None of these
maxima is a bound on future runs.

Paired speedup is the median of A/B ratios of corresponding process
medians, or of individual elapsed times for a single sync per process.
Control comparisons run identical code on both sides. All comparisons
used one GPU workload at a time on a shared desktop. Variations in CPU
load and scheduling are part of the observations. Do not combine ratios
from the encoder, transfer and end-to-end measurements.

We retained 178 distributions from 39 recordings. The
[host log](checks/load.csv.gz) contains 1,097 samples. Five
recordings have only a start and end load reading. See the
[sampling notes](reproduce.md#host-activity) for which counters were
available. The tests use the Linux desktop and checkpoint in the
[build manifest](builds.json). Results can differ on other systems.

## Query embedding

We tested the [public encoder](../../../../crates/docbert-pylate/examples/query_replay.rs)
on GTE-ModernColBERT-v1 in BF16 on a 12 GiB RTX 3080 Ti. Each side loads
the checkpoint in a fresh process, warms up once with eager encoding,
then encodes one query at a time in sorted judgment order, twice. The
timer covers tokenization, submission and waiting for a complete result
on the GPU. Reading the vectors back for verification happens afterward.
There is no index, scoring or MCP in this test.

### Warm queries

The second pass measures reuse. Each row has 12 alternating process
pairs. Counts are per arm. Triples give **p50 / p99 / p100 in ms**.
The first run and repeat compare eager encoding with replay. The
controls use eager encoding twice. Wins count pairs where B had a
lower p50 or p99, respectively.

| Dataset and run                                    |  Calls |                      A |                      B | Paired speedup | p50 wins | p99 wins |
| -------------------------------------------------- | -----: | ---------------------: | ---------------------: | -------------: | -------: | -------: |
| [SciFact first](encoder/scifact-replay.json.gz)    |  3,600 |  1.970 / 2.198 / 3.122 |  1.744 / 2.296 / 6.746 |         1.133× |    12/12 |    11/12 |
| [SciFact repeat](encoder/scifact-repeat.json.gz)   |  3,600 | 1.960 / 2.371 / 10.810 |  1.725 / 2.169 / 5.797 |         1.136× |    12/12 |    12/12 |
| [SciFact control](encoder/scifact-control.json.gz) |  3,600 | 2.051 / 5.782 / 14.455 | 2.025 / 4.957 / 14.454 |         1.011× |     9/12 |     9/12 |
| [SciDocs first](encoder/scidocs-replay.json.gz)    | 12,000 |  2.015 / 4.386 / 9.265 |  1.757 / 2.743 / 5.239 |         1.135× |    12/12 |    10/12 |
| [SciDocs repeat](encoder/scidocs-repeat.json.gz)   | 12,000 |  2.007 / 2.289 / 7.590 | 1.759 / 6.100 / 16.941 |         1.138× |    12/12 |     8/12 |
| [SciDocs control](encoder/scidocs-control.json.gz) | 12,000 |  1.980 / 2.340 / 3.958 | 1.987 / 3.271 / 19.874 |         0.996× |     4/12 |     6/12 |

Replay cut pooled p50 by **11.5–12.8%** across the four comparisons.
All 48 paired medians improved. Pooled p99 and p100 improved in two
comparisons and regressed in two. A slow process can contribute many
of the slowest calls, even when most process pairs win at p99. The
control also showed large swings in the tail. Host load increased
during the repeats, particularly on SciDocs. Keep both runs when
citing this result.

### Capture and payback

The first timed query includes enabling the worker, warming its path,
capturing the graph and launching it. The model is already loaded.
Each side has 12 observations. Times are **p50 / p99 / p100 in ms**.

| Dataset and run |      Eager first call |       Replay first call | Lower total on pass one | Median query where replay stayed ahead |
| --------------- | --------------------: | ----------------------: | ----------------------: | -------------------------------------: |
| SciFact first   | 2.105 / 2.349 / 2.349 | 7.703 / 17.705 / 17.705 |                   12/12 |                                     27 |
| SciFact repeat  | 2.096 / 2.343 / 2.343 | 7.720 / 10.087 / 10.087 |                   12/12 |                                     27 |
| SciDocs first   | 2.084 / 2.350 / 2.350 |   7.656 / 8.423 / 8.423 |                   11/12 |                                     24 |
| SciDocs repeat  | 2.185 / 2.524 / 2.524 | 7.899 / 25.773 / 25.773 |                   10/12 |                                   25.5 |

For each pair, sum the individual times in order through the first
pass. Find the first query after which the cumulative replay time
stays below eager time through the end. The final column includes only
pairs that reached this point. Three SciDocs pairs never did. The
observed crossings ranged from query 14 to query 140. A one-shot
command pays the recording cost and exits before it can reuse the graph.

One query on each dataset filled all 48 positions and took the eager
path. The public API checked the exact launch count after each call.
Every pass reproduced the saved lengths and 3,065,216 F32 components
across 1,300 distinct inputs. The two experiments use the same queries
on every pass. The [F32 reference](checks/reference.json) measures
differences due to encoder arithmetic independently of graph reuse.

## Search through MCP

Both arms used the same installed CUDA executable and the same BF16
index. The client sent one stdio request at a time. Each process ran
five warmups followed by all judged queries for `semantic_search`,
then did the same for hybrid `search`. Times include encoding, ranking,
reading documents, snippets, serialization and the client round trip.
The control starts the same eager server on both sides.

Across both datasets, the paired comparisons, controls and individual
memory and policy runs contain 126,200 timed requests, excluding warmups.
There are 1,300 distinct judged queries. We kept the repeat separate
from the first round.

### Warm latency

Calls are per arm and times are **p50 / p99 / p100 in ms**.
Wins compare each pair's p50. SciFact scored all 9,000 chunks from
the GPU cache. SciDocs used the default shortlist on 37,567 chunks.

| Run                                            | Tool     | Calls |                       A |                        B | Paired speedup |  Wins |
| ---------------------------------------------- | -------- | ----: | ----------------------: | -----------------------: | -------------: | ----: |
| [SciFact replay](mcp/scifact-replay.json.gz)   | Semantic | 3,600 |  3.970 / 4.960 / 13.074 |    3.784 / 4.708 / 7.408 |         1.052× | 12/12 |
| SciFact replay                                 | Hybrid   | 3,600 |  4.486 / 8.474 / 13.034 |   4.321 / 8.511 / 10.015 |         1.044× | 11/12 |
| [SciFact repeat](mcp/scifact-repeat.json.gz)   | Semantic | 3,600 |  4.087 / 4.967 / 11.550 |    3.868 / 4.831 / 6.498 |         1.054× | 12/12 |
| SciFact repeat                                 | Hybrid   | 3,600 |  4.508 / 8.493 / 10.994 |   4.377 / 8.583 / 13.995 |         1.029× | 11/12 |
| [SciFact control](mcp/scifact-control.json.gz) | Semantic | 2,400 |  4.040 / 4.987 / 10.034 |   3.994 / 5.070 / 38.092 |         1.012× |   7/8 |
| SciFact control                                | Hybrid   | 2,400 |  4.460 / 8.479 / 21.290 |   4.488 / 8.851 / 41.264 |         1.000× |   4/8 |
| [SciDocs replay](mcp/scidocs-replay.json.gz)   | Semantic | 8,000 | 5.778 / 11.441 / 34.149 |   5.427 / 8.372 / 19.880 |         1.067× |   7/8 |
| SciDocs replay                                 | Hybrid   | 8,000 | 7.504 / 19.201 / 56.852 | 7.214 / 10.965 / 134.960 |         1.041× |   8/8 |
| [SciDocs repeat](mcp/scidocs-repeat.json.gz)   | Semantic | 8,000 |  5.843 / 8.430 / 19.663 |   5.613 / 8.368 / 15.098 |         1.043× |   7/8 |
| SciDocs repeat                                 | Hybrid   | 8,000 | 7.771 / 11.162 / 15.882 |  7.517 / 11.982 / 33.414 |         1.041× |   6/8 |
| [SciDocs control](mcp/scidocs-control.json.gz) | Semantic | 4,000 | 5.824 / 11.372 / 30.909 |  5.783 / 11.489 / 70.329 |         1.001× |   2/4 |
| SciDocs control                                | Hybrid   | 4,000 | 7.538 / 11.093 / 22.677 |  7.681 / 18.333 / 56.704 |         0.962× |   0/4 |

Across the four comparisons, pooled p50 fell **3.9–6.1%** for semantic
queries and **2.9–3.9%** for hybrid queries. Replay won 38 of 40
paired medians for semantic and 36 of 40 for hybrid. The SciDocs
hybrid effect is close to the variation in its control.

For semantic search, pooled p99 and p100 improved in all four comparisons.
For hybrid search, only one comparison improved at p99 and only one at
p100. Those improvements were on different datasets. The automatic
policy prioritizes the consistent reduction in typical latency on
long-running servers. These measurements give no guarantee about
the worst request.

### Revisiting the slowest request

The longest SciDocs hybrid call in the first comparison was query
`53115fffaa36c99a45fb7741fa74d66aa4fb8517` in replay process seven.
It had 13 valid positions, so it was eligible for replay. We selected
that same input at position 380 in sorted query order from each
process. These observations are also in the full table. The timings
are **p50 / p99 / p100 in ms** across eight calls per arm.

| SciDocs hybrid |                   Eager |                    Replay |
| -------------- | ----------------------: | ------------------------: |
| First          | 7.754 / 10.181 / 10.181 | 7.790 / 134.960 / 134.960 |
| Repeat         |   7.760 / 8.895 / 8.895 |     7.749 / 8.942 / 8.942 |

The spike did not recur for this query. A different input,
`58f1999f18a0ac1366cbd47dd409cc1df624132b`, was slowest for replay
in the repeat. These are end-to-end times. We cannot locate the
cause of the delay within the request.

### First use and memory

The first semantic call is one of the five warmups. It includes lazy
model loading and index preparation after initialization and status.
The first hybrid call comes after the entire semantic pass. Its
startup conditions are different. Times here are **p50 / p99 / p100
in ms** for the first semantic call only.

| Dataset        | Processes per arm |                           Eager |                      Replay |
| -------------- | ----------------: | ------------------------------: | --------------------------: |
| SciFact first  |                12 | 814.686 / 1,000.840 / 1,000.840 | 836.586 / 906.941 / 906.941 |
| SciFact repeat |                12 |     787.225 / 825.323 / 825.323 | 777.972 / 842.748 / 842.748 |
| SciDocs first  |                 8 | 827.500 / 1,087.126 / 1,087.126 | 822.363 / 927.437 / 927.437 |
| SciDocs repeat |                 8 |     816.527 / 885.742 / 885.742 | 823.095 / 925.985 / 925.985 |

Separate runs used the server PID to sample GPU memory. The two
readings are after the semantic warmups and after the full hybrid
pass. They include the server's allocations. The difference was
**32 MiB** at each sample. Peak requirements can be higher.

| Dataset |                                  Eager MiB |                                  Replay MiB | Decoded index retained by either server |
| ------- | -----------------------------------------: | ------------------------------------------: | --------------------------------------: |
| SciFact | [1,084 / 1,084](mcp/scifact-stock.json.gz) | [1,116 / 1,116](mcp/scifact-memory.json.gz) |                       415,927,072 bytes |
| SciDocs |     [700 / 732](mcp/scidocs-stock.json.gz) |     [732 / 764](mcp/scidocs-memory.json.gz) |                                 0 bytes |

### Answers and cache policy

The logs for each replay process, including all ten warmups, showed
608 launches and two full-width bypasses on SciFact, and 2,008 launches
and two bypasses on SciDocs. The eager processes showed no graph
dispatch. All automatic results matched the preceding release candidate
on the same corrected indexes, including ordered hits and full response
digests. Semantic / hybrid Recall@10 stayed at **86.89% / 85.79%** on
SciFact and **6.47% / 10.67%** on SciDocs. The gain in SciFact recall
from the [earlier policy change](../../../release-results.md#what-the-shortlist-misses)
is separate from replay.

We also compared the exported inputs and scores for every chunk. The
two CUDA builds produced identical bytes on
[SciFact](checks/scifact-scores.json) and
[SciDocs](checks/scidocs-scores.json). A separate CPU implementation
read the compressed index and recomputed all 40,267,000 scores. The
absolute CPU to CUDA error at p50 / p99 / p100 was
0 / 0.000003815 / 0.000019074 on each dataset. The first ten documents
in exhaustive mode matched the CPU calculation in order on all 1,300
queries. This comparison holds the BF16 query vectors fixed.

The default 512 MiB budget uses a conservative estimate of decoded
index size. We [checked both sides of each threshold](checks/cache-boundaries.json).
SciFact switched from the [shortlist](mcp/scifact-shortlist.json.gz) to
all chunks between 396 and 397 MiB. SciDocs switched between 1,477 and
1,478 MiB. Cached exhaustive results matched the corresponding streamed
results, including [SciDocs](mcp/scidocs-stream.json.gz). The
[CPU build](checks/cpu-policy.json) used the shortlist even for the
small F32 SciFact index. All 600 automatic CPU replies matched the
forced CPU shortlist on that index.

## Fresh indexing

The two installed Nix CUDA executables differ by the transfer change.
Both keep query replay off. The harness registers the same directory
of Markdown files in a new store, then times the whole `docbert sync`
process on local NVMe. This includes process startup, reading files,
chunking, embedding, pooling and writing both indexes. The filesystem
cache is shared between runs. A fresh store does not imply a cold disk.

For each candidate run the harness checks CUDA logs for a packed transfer
of every chunk and verifies that the baseline issued none. It hashes
every key and value in every application table of both LMDB files in
cursor order, including the embeddings. It compares the entire PLAID
file. This excludes LMDB page placement and Tantivy segment bytes.
The [prepared reference stores](checks/fixtures.json) came from a
separate invocation on the same files. Paths and file modification
times are part of some records. Across independently prepared SciFact
fixtures the verifier also compares embeddings, chunk manifests, owners
and PLAID with the [unfused reference](../../release/checks/unfused.json).

### End-to-end time

Times are **p50 / p99 / p100 in seconds**. Each process runs one sync.
The small sample counts make p99 and p100 identical.

| Dataset                                    | Pairs |                    Dense |                   Packed | Paired speedup | Wins |
| ------------------------------------------ | ----: | -----------------------: | -----------------------: | -------------: | ---: |
| [SciFact BF16](index/scifact-sync.json.gz) |     8 | 15.841 / 16.716 / 16.716 | 12.751 / 14.068 / 14.068 |         1.234× |  8/8 |
| [SciDocs BF16](index/scidocs-sync.json.gz) |     8 | 56.304 / 60.522 / 60.522 | 45.604 / 50.413 / 50.413 |         1.219× |  8/8 |

SciFact took **19.5% less time at the median** for 5,183 papers and
9,000 chunks. SciDocs took **19.0% less time** for 25,657 papers and
37,567 chunks. Dividing the paper count by the median elapsed time gives
327 → 406 papers/s and 456 → 563 papers/s, respectively. These rates
include file processing and database writes.

Each candidate copied 71 packed submissions on SciFact and 294 on
SciDocs. All logical records and the full PLAID index matched, including
against a separate build from before the query and transfer changes.
Each build ran first four times on each corpus. Packing won in both
orders. Splitting the pairs by order, median dense/packed ratios were
1.234× with dense first and 1.217× with packed first on SciFact.
On SciDocs they were 1.269× and 1.199×.

### Same-build controls

The control passes the **same installed dense executable** to both
arms. Both arms rebuild from scratch. Times are **p50 / p99 / p100
in seconds**. Each row has four pairs.

| Corpus                                             |                        A |                        B | Paired A/B | B wins |
| -------------------------------------------------- | -----------------------: | -----------------------: | ---------: | -----: |
| [SciFact BF16](index/scifact-sync-control.json.gz) | 15.823 / 16.041 / 16.041 | 15.675 / 16.005 / 16.005 |     1.005× |    3/4 |
| [SciDocs BF16](index/scidocs-sync-control.json.gz) | 60.144 / 87.995 / 87.995 | 58.787 / 62.573 / 62.573 |     1.042× |    3/4 |

Pooled medians differed by 0.9% on SciFact and 2.3% on SciDocs.
One pair of identical SciDocs builds differed by 1.544×. The last
dense build took 87.995 s while host load was rising. The host counters
cannot isolate the cause. All completed runs are included. A single
pair or a sample maximum would be a poor estimate of the gain.

### Independent repeat

We repeated both corpora with four new pairs per comparison.
This time the control preceded the comparison on each corpus.
The reference was always the installed dense build. B was the
same executable in each control and the installed packed build in
each comparison. The files, checkpoint and precision stayed fixed.
Times are **p50 / p99 / p100 in seconds**.

| Corpus and run                                               |                        A |                        B | Paired A/B | B wins |
| ------------------------------------------------------------ | -----------------------: | -----------------------: | ---------: | -----: |
| [SciFact control](index/scifact-sync-control-repeat.json.gz) | 15.571 / 15.893 / 15.893 | 15.911 / 16.309 / 16.309 |     0.982× |    1/4 |
| [SciFact comparison](index/scifact-sync-repeat.json.gz)      | 15.776 / 15.845 / 15.845 | 12.862 / 12.928 / 12.928 |     1.229× |    4/4 |
| [SciDocs control](index/scidocs-sync-control-repeat.json.gz) | 57.483 / 61.301 / 61.301 | 57.449 / 58.325 / 58.325 |     1.002× |    2/4 |
| [SciDocs comparison](index/scidocs-sync-repeat.json.gz)      | 60.474 / 61.375 / 61.375 | 51.152 / 61.862 / 61.862 |     1.154× |    3/4 |

The repeat reduced median time by **18.5% on SciFact** and **15.4%
on SciDocs**. The same-build medians moved by 2.2% and 0.06%.
The first SciDocs pair was slower with packing. Its packed run
also set the maximum of the four, slightly above the dense maximum.
The one-minute host load rose during that run. The repeat does not
support a claim about improving the slowest build.

Across both rounds packing won **23 of 24** installed BF16 pairs,
12 of 12 on SciFact and 11 of 12 on SciDocs. The release claim uses
the two rounds separately. The 48 builds here, 32 same-build control
runs, four F32 builds and four preliminary builds give 88 fresh
indexes checked against their respective references.

### F32 check and preliminary measurement

The [SciFact F32 check](index/scifact-f32-sync.json.gz) ran two pairs
to test a second precision. Dense took 60.543 / 61.081 / 61.081 s and
packed took 58.590 / 59.233 / 59.233 s at p50 / p99 / p100. The kernel
handled all 71 submissions. Every stored record and the PLAID file
matched the F32 fixture. The sample is too small for a release claim
about F32 performance.

The [preliminary Cargo run](index/scifact-sync-smoke.json.gz) used only
two pairs. Its times were 21.424 / 21.520 / 21.520 s for dense and
14.441 / 15.573 / 15.573 s for packed transfers. Keep this exploratory
result separate from the installed package measurements.

### Transfer volume

The [shape study](../encoder/shapes.md) predicted how much data the CPU
actually needed. The [transfer probe](transfer.rs) ran on the tensors
from each real submission. For the dense layout it read each valid
token vector and walked the upper triangle by row. For the packed
layout it checked each offset and hashed the contiguous values. Both
used BLAKE3 over lengths and unrounded F32 bits in the same order.
This compared 1,602,186 token vectors and 173,612,677 similarities on
SciFact, then 5,958,655 vectors and 577,219,085 similarities on SciDocs.

The payload to the CPU includes a four-byte error flag per packed
submission. Each chunk also sends two U32 values in the other
direction. The scratch column is the largest plan plus packed output
for a single submission. It excludes the allocator, original tensors,
model weights and unrelated work.

| Corpus  | Submissions | Dense bytes to CPU | Packed bytes to CPU | Reduction | Plan bytes to GPU | Max scratch |
| ------- | ----------: | -----------------: | ------------------: | --------: | ----------------: | ----------: |
| SciFact |          71 |      4,617,965,056 |       1,514,770,224 |     67.2% |            72,000 |   22.55 MiB |
| SciDocs |         294 |     18,169,571,068 |       5,359,708,876 |     70.5% |           300,536 |   20.14 MiB |

### Readback and validation

Each trial starts after the encoder and full similarity matrix have
finished. It ends when all required data is available on the CPU and
checked for nonfinite values. The timer includes allocations and
synchronization. It excludes verification hashes, Ward linkage and
database writes. On the first submission, each method gets one warmup.
Each subsequent comparison runs twice per submission in opposite orders.
The first order alternates between submissions. Controls run the original
dense path on both sides. Calls are per arm, times are **p50 / p99 / p100
in ms** and ratios compare the two times in each pair.

| Dataset                                   | Comparison      | Calls |                         A |                        B | Paired speedup |    Wins |
| ----------------------------------------- | --------------- | ----: | ------------------------: | -----------------------: | -------------: | ------: |
| [SciFact](index/scifact-transfer.json.gz) | Dense vs packed |   142 |  54.186 / 81.803 / 84.958 |  1.792 / 10.822 / 13.656 |        30.150× | 142/142 |
| SciFact                                   | Dense control   |   142 | 54.407 / 97.926 / 117.600 | 53.966 / 93.216 / 94.077 |         1.004× |  79/142 |
| [SciDocs](index/scidocs-transfer.json.gz) | Dense vs packed |   588 | 51.403 / 75.938 / 105.190 |    1.464 / 2.420 / 2.941 |        34.894× | 588/588 |
| SciDocs                                   | Dense control   |   588 |  51.752 / 76.970 / 89.911 | 51.509 / 71.846 / 99.980 |         1.003× | 322/588 |

**These ratios apply only to readback and validation.** The
[original transfer](../../../../crates/docbert-core/src/embedding.rs)
calls `Tensor::to_vec1` on two dense tensors and scans both on the CPU.
In Candle 0.11.1, `candle-core/src/tensor.rs` first requests CPU storage,
then copies the selected slice into another vector. The packed path
checks every element on the GPU, reads back one smaller buffer directly
and checks its final flag on the CPU. Several types of work disappear
together. PCIe bandwidth alone cannot explain the elapsed times.

### Is the extra host copy the whole cost?

We repeated the same real submissions with a third method. The direct
copy keeps both dense tensors and scans every value on the CPU. It
uses `clone_dtoh` to avoid a second host allocation and copy. The
probe rotated the comparison order across submissions. Each method
produced the same hash for every input, including across both rounds.
Each row shows **p50 / p99 / p100 in ms** per readback and validation.

| Dataset                                          | Comparison       | Calls |                          A |                         B | Paired speedup |    Wins |
| ------------------------------------------------ | ---------------- | ----: | -------------------------: | ------------------------: | -------------: | ------: |
| [SciFact](index/scifact-transfer-direct.json.gz) | Dense vs packed  |   142 |   50.418 / 63.995 / 69.366 |   1.649 / 11.144 / 13.016 |        30.582× | 142/142 |
| SciFact                                          | Direct vs packed |   142 |   26.641 / 29.715 / 30.161 |     1.668 / 2.422 / 2.568 |        16.027× | 142/142 |
| SciFact                                          | Dense control    |   142 |   50.445 / 66.519 / 70.031 |  50.436 / 63.427 / 65.240 |         1.002× |  74/142 |
| [SciDocs](index/scidocs-transfer-direct.json.gz) | Dense vs packed  |   588 | 50.855 / 107.796 / 232.416 |     1.457 / 2.588 / 3.040 |        34.473× | 588/588 |
| SciDocs                                          | Direct vs packed |   588 |   26.770 / 36.512 / 65.576 |     1.472 / 2.559 / 5.125 |        17.838× | 588/588 |
| SciDocs                                          | Dense control    |   588 |  50.768 / 94.581 / 231.702 | 50.880 / 94.234 / 179.464 |         1.002× | 318/588 |

Avoiding the extra copy helped. Packing also avoided transferring
unused elements and moved the full finite-value scan onto the GPU.
It beat the direct copy in all 730 comparisons.

To estimate how much work remains, average the two packed times for
each submission, sum over the corpus and divide by the median packed
`sync` time from the first eight pairs. Across the three sets of
packed measurements, this gives **0.93–1.12%** for SciFact and
**0.97–0.99%** for SciDocs. These are separate experiments. The ratio
gives a sense of scale only. It cannot establish the fraction of
an actual sync spent waiting on the copy or predict a gain from
overlapping it with other work.

## Document embedding and small index builds

We measured two additional workloads with 128 generated inputs. Each
arm has 12 fresh processes, each with a warmup and ten repetitions.
Each timing distribution pools 120 observations per arm. The two
examples generate different text. Comparing their absolute times or
subtracting one from the other would mix workloads.

### Encoder alone

[`encode_speed`](../../../../crates/docbert-pylate/examples/encode_speed.rs)
takes 128 mixed-length documents with 17,205 valid tokens through the
public BF16 encoder. The timer includes tokenization and a device
synchronization. We read the results back after the timer and compared
lengths and F32 bits on **every** repetition. A precedes both changes
and B includes both. The packing kernel runs only in the indexer.

Times are **p50 / p99 / p100 in ms per 128 documents**. The rate
divides all 15,360 documents by the sum of the 120 elapsed times on
that side. It excludes model startup, verification and storage.

| Batch size                            |                           A |                           B | Documents/s A → B | Paired A/B | B wins |
| ------------------------------------- | --------------------------: | --------------------------: | ----------------: | ---------: | -----: |
| [64](index/batch64-documents.json.gz) | 107.325 / 111.759 / 116.492 | 107.520 / 111.574 / 111.790 | 1,190.8 → 1,188.9 |     0.997× |   5/12 |
| [16](index/batch16-documents.json.gz) | 117.339 / 121.888 / 123.475 | 117.206 / 123.105 / 126.923 | 1,090.5 → 1,089.4 |     1.001× |   6/12 |

This shows **no measurable gain in the raw document encoder**. B
processed about 159,800 valid tokens/s at batch 64 and 146,437 at
batch 16. Each size recovered its own
[earlier output hash](../encoder/verify_documents.py). They have
different hashes, so the batch size stayed fixed within each pair.

### Encoding through storage

[`index_speed`](../../../../crates/docbert-core/examples/index_speed.rs)
submits 128 chunks at once. The encoder splits them into batches of
64 or 16. The first stage includes encoding, transfer, Ward pooling and
LMDB writes. The second builds and persists PLAID. Total measures
both stages on each repetition. The basic unit is one fresh build,
after process and model warmup. It starts with text already in memory.
There is no file crawl, parsing or segmentation.

Outside the timer, the example loads every stored vector, includes
every byte from the PLAID file and reloads it for three searches.
IDs and F32 score bits are part of the output digest. The dense
and packed builds matched on all repetitions at each size. At batch
64 this also matched the [earlier QKV experiment](../qkv-index.json).

Times are **p50 / p99 / p100 in ms**. The controls use the dense
binary on both sides. The other rows compare dense A with packed B.

| Batch and run                                | Stage        |                           A |                               B | Paired A/B | B wins |
| -------------------------------------------- | ------------ | --------------------------: | ------------------------------: | ---------: | -----: |
| [64 comparison](index/batch64-index.json.gz) | Through LMDB | 279.960 / 331.999 / 488.502 |     229.199 / 377.855 / 383.644 |     1.215× |  12/12 |
| 64 comparison                                | PLAID        |    55.668 / 66.056 / 67.858 |       56.655 / 72.425 / 105.051 |     0.989× |   2/12 |
| 64 comparison                                | Total        | 336.209 / 399.857 / 554.558 |     286.370 / 438.652 / 443.769 |     1.171× |  12/12 |
| [64 control](index/batch64-control.json.gz)  | Through LMDB | 300.701 / 650.116 / 695.530 | 300.927 / 1,270.361 / 1,344.155 |     1.000× |   6/12 |
| 64 control                                   | PLAID        |   56.721 / 85.299 / 282.525 |        56.489 / 78.849 / 96.570 |     0.998× |   5/12 |
| 64 control                                   | Total        | 357.733 / 749.643 / 932.641 | 359.780 / 1,326.996 / 1,401.635 |     1.003× |   7/12 |
| [16 comparison](index/batch16-index.json.gz) | Through LMDB | 312.308 / 506.121 / 538.711 |     243.565 / 521.988 / 573.327 |     1.257× |  12/12 |
| 16 comparison                                | PLAID        |  55.910 / 158.507 / 164.403 |        55.765 / 78.592 / 81.395 |     1.006× |   8/12 |
| 16 comparison                                | Total        | 368.215 / 647.320 / 655.922 |     299.621 / 576.828 / 628.451 |     1.214× |  12/12 |
| [16 control](index/batch16-control.json.gz)  | Through LMDB | 308.343 / 572.193 / 693.853 |     309.864 / 471.468 / 564.580 |     1.010× |   7/12 |
| 16 control                                   | PLAID        |  56.498 / 105.554 / 109.224 |      55.180 / 115.200 / 123.927 |     1.018× |  10/12 |
| 16 control                                   | Total        | 363.775 / 652.344 / 770.425 |     364.286 / 595.395 / 619.666 |     1.020× |   7/12 |

The median total fell **14.8% at batch 64** and **18.6% at batch 16**.
All 24 paired medians improved through LMDB and through PLAID. The
PLAID stage alone had no consistent gain. The first stage accounts
for the change. The control medians differed by under 0.6% at both
batch sizes.

Total p99 increased at batch 64 and fell at 16. The largest total
times on both sides of the batch 64 control came from pair seven.
Large delays occurred even with the same code on both sides. These
observations support a median improvement in this workload. They
do not establish a tail improvement.
