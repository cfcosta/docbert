# CUDA query embedding and document indexing

DocBERT now has two independent paths for faster inference and indexing.

- For a long-running GTE server, [opt into query replay](../../../mcp.md#cuda-query-replay)
  with `DOCBERT_CUDA_QUERY_GRAPH=1`. The first eligible query records
  the operations. Later queries can submit the entire sequence in one
  launch. This saves work on the CPU between GPU operations. The feature
  is off by default because capture costs time and memory and the slowest
  requests can take longer.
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
observed crossings ranged from query 14 to query 140. This is why the
flag suits a long-lived server better than an isolated command.

One query on each dataset filled all 48 positions and took the eager
path. The public API checked the exact launch count after each call.
Every pass reproduced the saved lengths and 3,065,216 F32 components
across 1,300 distinct inputs. The two experiments use the same queries
on every pass. The [F32 reference](checks/reference.json) measures
differences due to encoder arithmetic independently of graph reuse.
