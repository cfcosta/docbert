# Automatic CUDA query replay, document encoding and scoring

[Release notes](../../../release-results.md) · [Latency by run](latency.csv) · [Warm calls across rounds](pooled.csv) ·
[Builds](builds.json) · [Reproduce or verify](reproduce.md) ·
[Host load](checks/load.csv.gz) · [Checksums](SHA256SUMS)

## What changed

A running server records the GPU operations on its first supported
BF16 GTE query and reuses the recording. Each launch supplies fresh
token IDs, a mask and the number of valid keys. A query with all 48
positions occupied now follows exactly the same path as a short one.
The output is copied before the next launch, so later queries cannot
change an earlier result. Indexing never starts the query worker.

For documents, the same encoder can process two independent batches
at once on the same GPU. A second stream gets its own copy of the
weights only when the encoder has a pair to process and enough free
memory. Neither optimization needs a flag. See the
[document timings and memory cost](#document-encoding).

The server scores every chunk on CUDA when the decoded vectors and
offsets fit **512 MiB**. Free memory determines whether the server keeps
those rows or streams them. It cannot change which chunks are scored.
Larger indexes, CPU and Metal retain the PLAID shortlist. The
[policy and fallback rules](../../../mcp.md#cuda-query-replay) describe
the 256 MiB headroom checks and how to diagnose a failed recording.

The application ignores the former replay, scoring and cache overrides.
The [migration test](checks/stale.json) ran all 2,600 judged tool calls
with the old variables set to request the opposite behavior. It matched
the previous defaults, including both response digests and retained
bytes on each index. No stored format changed.

## Reading the comparisons

Every latency triple gives **p50 / p99 / p100**. We pool individual calls
per arm, use the median at p50, nearest rank at p99, and keep the slowest
observed call as p100. For fewer than 100 samples the last two values
coincide. The change column compares the pooled medians. A negative
change means less time. For the paired A/B column we divide the A
median by the B median within each process pair, then take the median
of those ratios. A value above one favors B. Wins count pairs with a
lower median in B. For fresh indexing, each process runs one sync.

The timings come from one shared Linux desktop with an RTX 3080 Ti
(12 GiB), CUDA 13.2, cuBLASLt 130403 and GTE-ModernColBERT-v1 at BF16.
We ran each arm in a new process and alternated AB and BA. The control
runs compare the automatic executable with itself. The [latency tables](latency.csv)
link each measurement to its source file. For the complete release,
we also [rebuilt both indexes](#complete-release) with each package.

The [load log](checks/load.csv.gz) has 1,751 observations for 45
recordings. We sampled at process start, roughly every five seconds
and at exit. It includes total device memory, temperature, utilization,
CPU pressure and I/O pressure. The log covers the entire machine.
We ran one GPU benchmark at a time and kept all samples from each
completed comparison. The load monitor missed two intervals in the first
SciFact comparison against the historical server. The request clock
was independent. We kept every call and [repeated the run](#second-full-release-run-on-scifact).

The `cpu_some_60s` and `io_some_60s` columns are the 60-second
pressure averages from Linux, expressed as percentages. These reflect
the entire host, including unrelated work. They cannot identify the
cause of an individual slow response. Across the load samples, CPU
pressure was **0.12 / 9.55 / 22.52%**, I/O pressure was **57.37 / 78.54 /
79.83%** and GPU temperature was **76 / 86 / 86 °C** at p50 / p99 / p100.
The longer runs contribute more readings.

## Warm queries on the same index

A used the previous release candidate's default encoder. B used the
automatic build. We kept the precision, checkpoint, tokenization and
scoring policy fixed. Both servers read the same index bytes and
returned the same ranked IDs, scores and complete MCP responses.
The encoder clock covers tokenization through a synchronized result,
including worker handoff and output copy. MCP timings cover the full
stdio round trip. These measurements overlap and cannot be added.

We ran two rounds after seeing variation in the slowest calls on
the same executable. In the second round we ran SciDocs first and
measured each control before its comparison. The figure and
[pooled results](pooled.csv) include every warm call from both A/B
rounds. The tables below separate the rounds. Each table lists calls
per build.

![Embedding and MCP latency at p50, p99 and p100](automatic.svg)

### Round 1

| Corpus                             |         Tool |  Calls |                   A, ms |                   B, ms | p50 change | Paired A/B |  Wins |
| ---------------------------------- | -----------: | -----: | ----------------------: | ----------------------: | ---------: | ---------: | ----: |
| [SciFact](encoder/scifact.json.gz) |      Encoder |  3,600 |   2.041 / 2.512 / 3.649 |   1.799 / 2.609 / 5.751 |     -11.8% |     1.124× | 12/12 |
| [SciFact](mcp/scifact.json.gz)     | MCP semantic |  2,400 | 4.061 / 14.181 / 29.366 |   3.784 / 5.303 / 8.820 |      -6.8% |     1.060× |   8/8 |
| [SciFact](mcp/scifact.json.gz)     |   MCP hybrid |  2,400 | 4.549 / 14.296 / 73.802 |  4.340 / 8.723 / 49.565 |      -4.6% |     1.041× |   7/8 |
| [SciDocs](encoder/scidocs.json.gz) |      Encoder | 12,000 |   1.998 / 2.844 / 9.907 |   1.747 / 2.557 / 4.062 |     -12.5% |     1.140× | 12/12 |
| [SciDocs](mcp/scidocs.json.gz)     | MCP semantic |  8,000 |  5.801 / 8.265 / 20.405 | 5.493 / 11.741 / 23.798 |      -5.3% |     1.043× |   7/8 |
| [SciDocs](mcp/scidocs.json.gz)     |   MCP hybrid |  8,000 | 7.617 / 11.630 / 23.544 | 7.371 / 14.015 / 23.411 |      -3.2% |     1.034× |   7/8 |

### Round 2

| Corpus                                    |         Tool |  Calls |                   A, ms |                   B, ms | p50 change | Paired A/B |  Wins |
| ----------------------------------------- | -----------: | -----: | ----------------------: | ----------------------: | ---------: | ---------: | ----: |
| [SciFact](encoder/scifact-repeat.json.gz) |      Encoder |  3,600 |   1.947 / 2.149 / 2.532 |   1.714 / 1.916 / 2.798 |     -12.0% |     1.135× | 12/12 |
| [SciFact](mcp/scifact-repeat.json.gz)     | MCP semantic |  2,400 |  4.000 / 4.991 / 10.175 |   3.763 / 4.777 / 7.275 |      -5.9% |     1.066× |   8/8 |
| [SciFact](mcp/scifact-repeat.json.gz)     |   MCP hybrid |  2,400 |  4.576 / 8.636 / 11.299 |  4.336 / 8.419 / 10.711 |      -5.2% |     1.056× |   6/8 |
| [SciDocs](encoder/scidocs-repeat.json.gz) |      Encoder | 12,000 |   1.951 / 2.160 / 2.742 |   1.720 / 1.928 / 5.822 |     -11.8% |     1.134× | 12/12 |
| [SciDocs](mcp/scidocs-repeat.json.gz)     | MCP semantic |  8,000 | 5.540 / 10.794 / 23.893 |  5.330 / 8.846 / 39.476 |      -3.8% |     1.036× |   7/8 |
| [SciDocs](mcp/scidocs-repeat.json.gz)     |   MCP hybrid |  8,000 | 7.344 / 11.023 / 15.044 | 7.171 / 24.164 / 46.740 |      -2.4% |     1.022× |   7/8 |

The encoder processes each judged query twice, in sorted query ID
order. Both tables use the second pass. For MCP we exclude five warmups
per tool. The server ran semantic search first, then hybrid search.
The automatic build performed **610** replays per SciFact process and
**2,010** per SciDocs process, including warmups, with zero bypasses.
Each corpus contains one judged query at the width limit.

In the [combined warm sample](pooled.csv), p50 embedding latency
fell **11.5% on SciFact and 11.9% on SciDocs**. These changes held
in both rounds. Counting each process pair separately, the encoder
had a lower p50 / p99 / p100 in **24 / 21 / 16** of 24 SciFact
pairs and **24 / 24 / 18** of 24 SciDocs pairs. The single slowest
SciFact query regressed, even as its median and p99 improved.

Warm MCP calls also improved at the median. The automatic build
had a lower median in 16/16 SciFact semantic pairs and 13/16 hybrid
pairs. On SciDocs the corresponding counts were 14/16 for each tool.
P99 and p100 improved in both pooled SciFact comparisons and got worse
in both SciDocs comparisons. We kept all observations and
[investigated the slowest calls](#where-the-slowest-calls-occurred).

### First use

For the encoder, the first call follows model loading. For MCP, the
first semantic request also loads weights and opens the index. The
first hybrid request in the same process already has both. These
diagnostics are separate from the warm samples.

#### Round 1

| Corpus                             |         Tool | Calls |                         A, ms |                       B, ms | p50 change |
| ---------------------------------- | -----------: | ----: | ----------------------------: | --------------------------: | ---------: |
| [SciFact](encoder/scifact.json.gz) |      Encoder |    12 |   139.411 / 168.780 / 168.780 | 148.470 / 288.182 / 288.182 |      +6.5% |
| [SciFact](mcp/scifact.json.gz)     | MCP semantic |     8 | 751.291 / 1188.886 / 1188.886 | 756.408 / 894.357 / 894.357 |      +0.7% |
| [SciFact](mcp/scifact.json.gz)     |   MCP hybrid |     8 |         4.553 / 8.343 / 8.343 |       4.151 / 4.458 / 4.458 |      -8.8% |
| [SciDocs](encoder/scidocs.json.gz) |      Encoder |    12 |   139.529 / 200.941 / 200.941 | 146.385 / 185.382 / 185.382 |      +4.9% |
| [SciDocs](mcp/scidocs.json.gz)     | MCP semantic |     8 |   798.340 / 892.647 / 892.647 | 801.644 / 853.132 / 853.132 |      +0.4% |
| [SciDocs](mcp/scidocs.json.gz)     |   MCP hybrid |     8 |       7.656 / 28.433 / 28.433 |     7.719 / 10.980 / 10.980 |      +0.8% |

#### Round 2

| Corpus                                    |         Tool | Calls |                       A, ms |                       B, ms | p50 change |
| ----------------------------------------- | -----------: | ----: | --------------------------: | --------------------------: | ---------: |
| [SciFact](encoder/scifact-repeat.json.gz) |      Encoder |    12 | 127.937 / 131.760 / 131.760 | 137.964 / 147.468 / 147.468 |      +7.8% |
| [SciFact](mcp/scifact-repeat.json.gz)     | MCP semantic |     8 | 766.690 / 813.687 / 813.687 | 758.957 / 795.554 / 795.554 |      -1.0% |
| [SciFact](mcp/scifact-repeat.json.gz)     |   MCP hybrid |     8 |       4.339 / 5.153 / 5.153 |       3.976 / 4.398 / 4.398 |      -8.4% |
| [SciDocs](encoder/scidocs-repeat.json.gz) |      Encoder |    12 | 129.577 / 174.547 / 174.547 | 136.185 / 144.058 / 144.058 |      +5.1% |
| [SciDocs](mcp/scidocs-repeat.json.gz)     | MCP semantic |     8 | 769.366 / 815.442 / 815.442 | 781.311 / 844.666 / 844.666 |      +1.6% |
| [SciDocs](mcp/scidocs-repeat.json.gz)     |   MCP hybrid |     8 |       7.353 / 9.717 / 9.717 |       7.476 / 9.768 / 9.768 |      +1.7% |

### Recovering the cost of recording

We summed elapsed encoder time from the first query in each pair.
The table gives the first query after which B stayed ahead through
the end of that pass. The three values are query counts at p50 /
p99 / p100 across pairs where B finished ahead. This estimates when
the initial recording paid for itself in these particular sequences.

| Corpus  | Pairs ahead at end |        Query count |
| ------- | -----------------: | -----------------: |
| SciFact |              10/12 | 40.5 / 70.0 / 70.0 |
| SciDocs |              12/12 | 18.0 / 78.0 / 78.0 |

The same calculation for round two gives the following counts.

| Corpus  | Pairs ahead at end |          Query count |
| ------- | -----------------: | -------------------: |
| SciFact |              12/12 | 37.5 / 102.0 / 102.0 |
| SciDocs |              12/12 |   29.0 / 82.0 / 82.0 |

Across both rounds B finished ahead in **22/24** pairs on SciFact and
**24/24** on SciDocs. The p50 / p99 / p100 query counts for those pairs
were **37.5 / 102 / 102** and **24.5 / 82 / 82**, respectively.
These counts depend on input order and desktop activity.

### GPU memory

These are individual process readings from `nvidia-smi` in separate
runs. We sampled after warmup and after the last measured request of
each tool. The four readings are in MiB and include the model, CUDA
context and allocator pools. The retained byte count covers only the
decoded index. These snapshots cannot establish peak usage.

| Corpus                                |     Build | Cached bytes | Semantic warm | Semantic end | Hybrid warm | Hybrid end |
| ------------------------------------- | --------: | -----------: | ------------: | -----------: | ----------: | ---------: |
| [SciFact](mcp/scifact-stock.json.gz)  |  Previous |  415,927,072 |         1,052 |        1,052 |       1,052 |      1,084 |
| [SciFact](mcp/scifact-memory.json.gz) | Automatic |  415,927,072 |         1,116 |        1,116 |       1,116 |      1,116 |
| [SciDocs](mcp/scidocs-stock.json.gz)  |  Previous |            0 |           700 |          764 |         764 |        764 |
| [SciDocs](mcp/scidocs-memory.json.gz) | Automatic |            0 |           732 |          732 |         732 |        732 |

### Same-program controls

A and B are both the automatic build in these tables. The controls
illustrate how much timings can vary on this host with identical code.

#### Round 1

| Corpus                                     |         Tool | Calls |                   A, ms |                   B, ms | p50 change | Paired A/B | Wins |
| ------------------------------------------ | -----------: | ----: | ----------------------: | ----------------------: | ---------: | ---------: | ---: |
| [SciFact](encoder/scifact-control.json.gz) |      Encoder | 1,200 |   1.763 / 2.237 / 8.060 |   1.744 / 2.108 / 3.028 |      -1.1% |     1.007× |  2/4 |
| [SciFact](mcp/scifact-control.json.gz)     | MCP semantic | 1,200 |   3.848 / 4.672 / 5.289 |   3.801 / 6.234 / 9.202 |      -1.2% |     0.999× |  2/4 |
| [SciFact](mcp/scifact-control.json.gz)     |   MCP hybrid | 1,200 |  4.365 / 8.794 / 12.860 | 4.572 / 12.393 / 18.732 |      +4.7% |     0.995× |  2/4 |
| [SciDocs](encoder/scidocs-control.json.gz) |      Encoder | 4,000 |   1.744 / 2.538 / 3.152 |   1.747 / 2.453 / 3.310 |      +0.2% |     0.998× |  1/4 |
| [SciDocs](mcp/scidocs-control.json.gz)     | MCP semantic | 4,000 |  5.474 / 8.637 / 74.132 |  5.537 / 8.527 / 12.305 |      +1.1% |     1.000× |  2/4 |
| [SciDocs](mcp/scidocs-control.json.gz)     |   MCP hybrid | 4,000 | 7.378 / 11.397 / 99.431 | 7.458 / 12.258 / 52.989 |      +1.1% |     0.980× |  1/4 |

#### Round 2

| Corpus                                            |         Tool | Calls |                   A, ms |                   B, ms | p50 change | Paired A/B | Wins |
| ------------------------------------------------- | -----------: | ----: | ----------------------: | ----------------------: | ---------: | ---------: | ---: |
| [SciFact](encoder/scifact-control-repeat.json.gz) |      Encoder | 1,200 |   1.713 / 1.888 / 2.272 |   1.718 / 1.907 / 2.272 |      +0.3% |     0.994× |  1/4 |
| [SciFact](mcp/scifact-control-repeat.json.gz)     | MCP semantic | 1,200 |   3.704 / 4.436 / 4.776 |   3.731 / 4.588 / 7.186 |      +0.7% |     0.988× |  2/4 |
| [SciFact](mcp/scifact-control-repeat.json.gz)     |   MCP hybrid | 1,200 |  4.308 / 8.390 / 10.594 |  4.392 / 8.823 / 14.638 |      +2.0% |     1.005× |  2/4 |
| [SciDocs](encoder/scidocs-control-repeat.json.gz) |      Encoder | 4,000 |   1.716 / 1.922 / 2.302 |   1.718 / 1.922 / 3.096 |      +0.1% |     0.999× |  1/4 |
| [SciDocs](mcp/scidocs-control-repeat.json.gz)     | MCP semantic | 4,000 |  5.487 / 8.403 / 22.153 |  5.489 / 8.914 / 15.308 |      +0.0% |     1.005× |  2/4 |
| [SciDocs](mcp/scidocs-control-repeat.json.gz)     |   MCP hybrid | 4,000 | 7.254 / 12.150 / 28.279 | 7.287 / 11.257 / 17.747 |      +0.5% |     0.999× |  1/4 |

### Where the slowest calls occurred

We counted requests strictly above each build's own pooled p99. In
the previous SciFact server, one process accounted for 47 of 48 such
semantic calls and 46 of 48 hybrid calls. In the automatic SciDocs
server, process 2 contributed 97 of 160 semantic calls above p99.
Process 14 contributed **152 of 160** hybrid calls above p99. These
numbers describe how times were distributed. They cannot explain
why a particular process slowed down.

To reduce time between comparisons we kept two servers resident.
The [diagnostic](adjacent.py) sent each query to both servers in
succession, waiting for each reply before sending the next request.
The order alternated after every query and reversed in the next
process pair. We used five warmups per tool. Every measured
response had to match both its partner and the original digest for
the full sequence. Each request had to use the expected scoring path
and each automatic server had to replay every query.

Each row gives warm calls per build. We also compared two copies of
B. Both servers hold GPU allocations at the same time. Switching
between them can add overhead, so we report these calls separately.

| Corpus                                      | Processes |         Tool | Calls |          First build, ms |         Second build, ms | p50 change | Paired A/B | Wins |
| ------------------------------------------- | --------: | -----------: | ----: | -----------------------: | -----------------------: | ---------: | ---------: | ---: |
| [SciFact](adjacent/scifact.json.gz)         |   A and B | MCP semantic | 2,400 |    3.998 / 4.739 / 6.465 |   3.810 / 4.570 / 10.537 |      -4.7% |     1.049× |  8/8 |
| [SciFact](adjacent/scifact.json.gz)         |   A and B |   MCP hybrid | 2,400 |    4.408 / 8.433 / 9.376 |   4.291 / 8.287 / 11.096 |      -2.6% |     1.026× |  8/8 |
| [SciFact](adjacent/scifact-control.json.gz) |   B and B | MCP semantic | 1,200 |    3.793 / 4.601 / 6.215 |    3.803 / 4.561 / 6.430 |      +0.3% |     0.994× |  1/4 |
| [SciFact](adjacent/scifact-control.json.gz) |   B and B |   MCP hybrid | 1,200 |   4.302 / 8.889 / 11.621 |   4.341 / 8.437 / 11.789 |      +0.9% |     0.998× |  0/4 |
| [SciDocs](adjacent/scidocs.json.gz)         |   A and B | MCP semantic | 8,000 | 5.789 / 7.544 / 2308.084 | 5.588 / 7.489 / 2606.214 |      -3.5% |     1.036× |  8/8 |
| [SciDocs](adjacent/scidocs.json.gz)         |   A and B |   MCP hybrid | 8,000 | 7.490 / 10.925 / 292.898 |  7.300 / 10.905 / 23.368 |      -2.5% |     1.026× |  8/8 |
| [SciDocs](adjacent/scidocs-control.json.gz) |   B and B | MCP semantic | 4,000 |  5.667 / 12.432 / 27.103 |  5.648 / 12.325 / 20.491 |      -0.3% |     1.003× |  4/4 |
| [SciDocs](adjacent/scidocs-control.json.gz) |   B and B |   MCP hybrid | 4,000 |  7.306 / 11.047 / 21.822 |  7.308 / 11.117 / 20.979 |      +0.0% |     1.001× |  3/4 |

The automatic server had a lower median for both tools in every
A/B pair on both corpora. The SciDocs p99 gap narrowed to 0.055 ms
for semantic calls and 0.020 ms for hybrid calls. The single-server
p99 regression did not recur in this diagnostic. The two-copy controls
also showed variation.

The worst requests still varied considerably. In the sixth SciDocs
pair, four semantic requests and one hybrid request exceeded 100 ms
across the two builds. None of the other seven SciDocs pairs had such
a request. Both servers had a semantic request take more than two
seconds. We kept these calls in the percentiles. This test supports
the improvement in median time. It does not establish a reliable
reduction in the slowest requests.

### Full-width and changing inputs

We also encoded the first 640 characters of all 5,183 SciFact papers as
queries. 5,183 reached the 48-position limit. Both passes matched at
every position. Each arm contributed 20,732 warm calls in four pairs.
This is a stress test with real text and has no relevance judgments.

| Workload                                           |          Previous, ms |         Automatic, ms | p50 change | Paired A/B | Wins |
| -------------------------------------------------- | --------------------: | --------------------: | ---------: | ---------: | ---: |
| [Paper prefixes](encoder/scifact-prefixes.json.gz) | 2.269 / 2.634 / 4.462 | 1.908 / 2.271 / 5.090 |     -15.9% |     1.190× |  4/4 |

For the [two extra probes](checks/widths.json) we took 640-character
prefixes from 512 SciFact papers, then alternated 300 of those with
all 300 judged queries. Both builds produced identical lengths and
F32 components on both passes. The automatic encoder recorded 1,024
and 1,200 successful launches, respectively. The mixed sequence had
301 full-width and 299 shorter inputs.

## Document encoding

![Time to encode 128 documents and build fresh indexes at p50, p99 and p100](documents.svg)

We first ran the previous encoder twice, with one and two copies of the
model. The extra copy had its own CUDA stream and encoded the second
batch in each pair. The test used 128 generated documents with 17,205
valid tokens per call. Batch 64 is DocBERT's default. Batch 32 is the
Rust library default. Smaller budgets can help on GPUs with little
free memory. Sorting lets more short documents fit in each batch.

Each row has 12 alternating process pairs. Each process timed ten
complete calls after warmup and a synchronization. The timer includes
tokenization through the synchronized result. The harness compared
every call after stopping the clock. All 120 samples per arm include
the same input lengths. Within each row the lengths, valid vectors
and padding matched bit for bit.

### Why the batch size stays fixed

The [same inputs across batch sizes](checks/batches.json) tell a
different story. With 64 as the reference, changing the batch size
changed valid components. The table gives absolute differences at
p50 / p99 / p100 across all 2,202,240 valid components. Both cases
use the same weights, input order and BF16 precision.

| Compared with 64 | Documents changed | Tokens changed | Components changed | Absolute difference           |
| ---------------- | ----------------: | -------------: | -----------------: | ----------------------------- |
| 32               |                33 |          1,825 |            233,599 | 0 / 0.001424111 / 0.013603416 |
| 16               |                18 |            778 |             99,584 | 0 / 0.000833154 / 0.012515184 |

This comparison does not identify a more accurate size. It shows
why changing batch boundaries to obtain a faster timing would
invalidate our exact-output test. It also explains why smaller
GPU memory budgets still have a batch setting.

### One model or two

| Batch                              |               One model, ms |              Two models, ms | p50 change | Paired A/B |  Wins |
| ---------------------------------- | --------------------------: | --------------------------: | ---------: | ---------: | ----: |
| [64](documents/workers-64.json.gz) | 112.343 / 145.620 / 146.695 | 110.384 / 142.020 / 144.225 |      -1.7% |     1.035× |  9/12 |
| [32](documents/workers-32.json.gz) | 111.080 / 133.623 / 134.973 | 105.682 / 112.393 / 119.759 |      -4.9% |     1.051× | 12/12 |
| [16](documents/workers-16.json.gz) | 120.084 / 125.942 / 134.516 | 102.179 / 107.091 / 107.758 |     -14.9% |     1.174× | 12/12 |

For each batch size we then ran four extra process pairs, polling
`nvidia-smi` for the encoder's PID. Each process contributed its
highest observed reading. Values are p50 / p99 / p100 across those
four readings. The actual peak may have occurred between polls.

| Batch                              |     One model, MiB |    Two models, MiB |
| ---------------------------------- | -----------------: | -----------------: |
| [64](documents/workers-64.json.gz) | 1012 / 1012 / 1012 | 1380 / 1412 / 1412 |
| [32](documents/workers-32.json.gz) |    852 / 884 / 884 | 1348 / 1380 / 1380 |
| [16](documents/workers-16.json.gz) |    756 / 756 / 756 | 1204 / 1220 / 1220 |

Two copies helped on this workload, especially at batch 16. Loading
the extra model up front added 368 MiB to the median sampled peak at
batch 64. It also put both copies on explicit streams, which ruled out
query replay. We removed that implementation. The automatic encoder
below keeps the primary stream and makes a copy only for documents.
The two experiments ran at different times. Compare A with B within
a row, since even the single-stream measurements moved between runs.

### Previous and automatic encoders

The previous encoder used one stream by default. The automatic build
starts the second one only when it has a pair of batches and at least
2 GiB free on the device. The extra set of weights is a device copy
of the original. Its cuBLAS handle and activation caches are separate.
The [audit](../../../cuda-audit.md#overlapping-document-batches)
describes the handoff and the retry after an allocation failure.

Warmup encoded 64 documents. At batch 64 the first timed call includes
creating the second stream and copying the weights. At batches 32 and
16 warmup already needed more than one batch. A timed call covers
128 documents in each case. We measured ten calls per process.

| Batch                              |                Previous, ms |               Automatic, ms | p50 change | Paired A/B |  Wins |
| ---------------------------------- | --------------------------: | --------------------------: | ---------: | ---------: | ----: |
| [64](documents/encoder-64.json.gz) | 105.250 / 136.018 / 143.450 | 100.120 / 130.287 / 151.490 |      -4.9% |     1.055× | 12/12 |
| [32](documents/encoder-32.json.gz) | 109.021 / 115.413 / 126.689 | 103.692 / 109.162 / 110.724 |      -4.9% |     1.052× | 12/12 |
| [16](documents/encoder-16.json.gz) | 116.105 / 121.156 / 125.164 |  98.367 / 102.713 / 103.512 |     -15.3% |     1.189× | 12/12 |

For throughput we divide 128 documents or 17,205 valid tokens by
the elapsed seconds for each call before taking p50 / p99 / p100.
These are rates for the generated corpus. Higher is faster in this
table. The p100 rate comes from the fastest call.

| Batch                              |     Build |           Documents/s |              Valid tokens/s |
| ---------------------------------- | --------: | --------------------: | --------------------------: |
| [64](documents/encoder-64.json.gz) |  Previous | 1,216 / 1,277 / 1,287 | 163,469 / 171,703 / 173,013 |
| [64](documents/encoder-64.json.gz) | Automatic | 1,278 / 1,343 / 1,350 | 171,843 / 180,550 / 181,399 |
| [32](documents/encoder-32.json.gz) |  Previous | 1,174 / 1,218 / 1,221 | 157,814 / 163,742 / 164,114 |
| [32](documents/encoder-32.json.gz) | Automatic | 1,234 / 1,292 / 1,337 | 165,925 / 173,619 / 179,660 |
| [16](documents/encoder-16.json.gz) |  Previous | 1,102 / 1,132 / 1,134 | 148,185 / 152,159 / 152,478 |
| [16](documents/encoder-16.json.gz) | Automatic | 1,301 / 1,370 / 1,376 | 174,906 / 184,150 / 184,912 |

We [sampled GPU memory](checks/document-memory.json) on a separate
four pairs per size following the same procedure as above. One call
at batch 64 split the 128 documents into 79 and 49. Batch 32 gave 39,
56 and 33. Batch 16 gave 19, 22, 28, 41 and 18. The automatic build
reported the expected number of completed pairs in every process.
The last unpaired batch uses the same kernels on the primary stream.

| Batch | Pairs per call in B |      Previous, MiB |     Automatic, MiB |
| ----- | ------------------: | -----------------: | -----------------: |
| 64    |                   1 | 1012 / 1012 / 1012 | 1340 / 1372 / 1372 |
| 32    |                   1 |    852 / 852 / 852 | 1324 / 1340 / 1340 |
| 16    |                   2 |    756 / 756 / 756 | 1148 / 1180 / 1180 |

The first 128-document call and the subsequent nine calls per
process expose the setup cost in the measurements above.

| Batch                              | Calls | Samples |                Previous, ms |               Automatic, ms | p50 change |
| ---------------------------------- | ----: | ------: | --------------------------: | --------------------------: | ---------: |
| [64](documents/encoder-64.json.gz) | First |      12 | 104.440 / 110.891 / 110.891 | 116.683 / 151.490 / 151.490 |     +11.7% |
| [64](documents/encoder-64.json.gz) | Later |     108 | 105.295 / 136.018 / 143.450 |  99.848 / 115.091 / 130.287 |      -5.2% |
| [32](documents/encoder-32.json.gz) | First |      12 | 108.423 / 115.312 / 115.312 | 105.185 / 107.056 / 107.056 |      -3.0% |
| [32](documents/encoder-32.json.gz) | Later |     108 | 109.152 / 115.413 / 126.689 | 103.622 / 109.162 / 110.724 |      -5.1% |
| [16](documents/encoder-16.json.gz) | First |      12 | 115.419 / 125.164 / 125.164 |  98.481 / 101.820 / 101.820 |     -14.7% |
| [16](documents/encoder-16.json.gz) | Later |     108 | 116.267 / 120.568 / 121.156 |  98.351 / 102.713 / 103.512 |     -15.4% |

The following control runs used the same automatic executable for
both arms. Each has four process pairs and 40 calls per arm.

| Batch                              |             Automatic A, ms |             Automatic B, ms | p50 change | Paired A/B | Wins |
| ---------------------------------- | --------------------------: | --------------------------: | ---------: | ---------: | ---: |
| [64](documents/control-64.json.gz) | 100.580 / 124.146 / 124.146 | 100.115 / 117.583 / 117.583 |      -0.5% |     1.015× |  3/4 |
| [32](documents/control-32.json.gz) | 103.287 / 106.854 / 106.854 | 103.845 / 107.388 / 107.388 |      +0.5% |     0.994× |  1/4 |
| [16](documents/control-16.json.gz) |  97.598 / 105.111 / 105.111 |  98.331 / 102.502 / 102.502 |      +0.8% |     0.991× |  1/4 |

The automatic encoder had a lower median in all 36 pairs. The
same-program controls moved by at most 0.8% at p50. At batch 64 the
median sampled peak grew by 328 MiB and the slowest call included
setup. All three percentiles fell for the subsequent calls. A single
small batch still runs on the primary stream and pays no setup cost.

### Fresh indexes at batch 64

Every process started with an empty data directory and the same
source files. The clock covers `docbert sync` including process
startup, model loading, CPU pooling and writing both indexes. The
collection registration and byte checks are outside the timer.
Each preliminary trial and control has four pairs. The first
comparison of the packaged builds has four pairs and its repeat has eight. Here a win
means a faster complete sync. In all these rows p99 and p100 both
select the slowest build.

We added a repeat after the initial same-binary control on SciFact
moved 3.1% at p50, larger than the measured 2.0% reduction. For the repeat
we reversed the dataset order and ran each control before the measured
comparison. Every reported run uses a new empty data directory.

| Corpus                                                   |                   Comparison |                     A, s |                     B, s | p50 change | Paired A/B | Wins |
| -------------------------------------------------------- | ---------------------------: | -----------------------: | -----------------------: | ---------: | ---------: | ---: |
| [SciFact](documents/scifact-workers-sync.json.gz)        |         One → two at startup | 12.890 / 14.264 / 14.264 | 12.384 / 12.438 / 12.438 |      -3.9% |     1.045× |  4/4 |
| [SciFact](documents/scifact-pilot-sync.json.gz)          |        One → on-demand pilot | 13.118 / 13.457 / 13.457 | 12.801 / 12.967 / 12.967 |      -2.4% |     1.049× |  3/4 |
| [SciFact](documents/scifact-sync.json.gz)                |         Previous → automatic | 12.894 / 13.153 / 13.153 | 12.632 / 12.917 / 12.917 |      -2.0% |     1.008× |  3/4 |
| [SciFact](documents/scifact-control-sync.json.gz)        |        Automatic → automatic | 12.879 / 13.191 / 13.191 | 13.277 / 13.588 / 13.588 |      +3.1% |     0.970× |  1/4 |
| [SciFact](documents/scifact-repeat-sync.json.gz)         | Previous → automatic, repeat | 12.169 / 12.551 / 12.551 | 11.566 / 11.792 / 11.792 |      -5.0% |     1.052× |  8/8 |
| [SciFact](documents/scifact-control-repeat-sync.json.gz) |              Control, repeat | 11.540 / 11.651 / 11.651 | 11.559 / 11.705 / 11.705 |      +0.2% |     0.999× |  2/4 |
| [SciDocs](documents/scidocs-workers-sync.json.gz)        |         One → two at startup | 45.077 / 45.951 / 45.951 | 44.116 / 44.899 / 44.899 |      -2.1% |     1.034× |  3/4 |
| [SciDocs](documents/scidocs-pilot-sync.json.gz)          |        One → on-demand pilot | 46.030 / 46.524 / 46.524 | 45.490 / 49.001 / 49.001 |      -1.2% |     1.016× |  3/4 |
| [SciDocs](documents/scidocs-sync.json.gz)                |         Previous → automatic | 45.171 / 47.059 / 47.059 | 43.518 / 53.601 / 53.601 |      -3.7% |     1.059× |  3/4 |
| [SciDocs](documents/scidocs-control-sync.json.gz)        |        Automatic → automatic | 46.328 / 48.603 / 48.603 | 44.017 / 46.150 / 46.150 |      -5.0% |     1.031× |  3/4 |
| [SciDocs](documents/scidocs-repeat-sync.json.gz)         | Previous → automatic, repeat | 42.146 / 46.959 / 46.959 | 39.937 / 41.902 / 41.902 |      -5.2% |     1.057× |  7/8 |
| [SciDocs](documents/scidocs-control-repeat-sync.json.gz) |              Control, repeat | 41.129 / 45.033 / 45.033 | 41.250 / 43.192 / 43.192 |      +0.3% |     1.008× |  3/4 |

The two-model trial added one builder call in a disposable copy of
the previous application. For the [pilot](overlap.patch) we compared
a single stream at `c28a29e0395a` to a test build that first copied
the loaded weights when it had two batches to run. The final comparison
uses the actual A and B packages, including all memory checks and
failure recovery. Every run had to use the packed GPU transfer
for every chunk. We compared each LMDB table by hashing the keys and
values in order within each comparison. All builds also reproduced the
earlier embeddings, chunk manifests, chunk owners and complete PLAID
files on both corpora. File timestamps and local paths can change
between machines.

Only the automatic package paired batches in the A/B runs. It
completed 70 pairs in every SciFact sync and 293 in every SciDocs sync.
It won 6 of the first 8 comparisons and 15 of the next 16. In the
first round both median changes were smaller than the shifts in their
controls. The slowest SciDocs run took longer with overlap. In the
repeat, median time fell 5.0% on SciFact and 5.2% on SciDocs, while the
control medians moved 0.2% and 0.3%. The two rounds ran under different
host loads. The repeated comparison gives stronger evidence for a
benefit on this GPU. It does not establish a fixed percentage for
other machines.

## Correctness checks

- The [offline verifier](verify.py) reproduced 224 timing summaries
  from 45 recordings. The [negative controls](reproduce.md#test-the-verifier)
  test the response, dispatch, input and timing checks by introducing
  known errors in memory.
- The [original CPU checkpoint](checks/reference.json) independently
  tokenized and encoded 1,300 queries. The [BF16 versus F32 comparison](../../../cuda-audit.md#query-replay)
  matched all 1,300 lengths and checked 23,947 token vectors
  (3,065,216 components).
  Both CUDA builds produced identical vectors at the same precision.
  Against the F32 checkpoint, absolute component error at p50 / p99 /
  p100 was **0.000384729 / 0.002092591 / 0.032724394** on SciFact and
  **0.000408769 / 0.001837781 / 0.030660562** on SciDocs. The
  [earlier document audit](../../../cuda-audit.md#independent-encoder-reference)
  found ranking changes at lower precision. This is why precision
  remains a separate choice.
- For each of BF16, F32 and F16, we compared [three additional dumps](checks/compatibility.txt)
  from the previous and automatic encoders. Each matched byte for byte.
  These include 32 single queries and 65 documents in each of two
  length distributions at batch 31. This checks compatibility at each
  precision. F16 remains experimental.
- The [SciFact](checks/scifact-scores.json) and [SciDocs](checks/scidocs-scores.json)
  exports matched bit for bit across the builds. We also decoded the
  files independently on CPU and checked all **40,267,000** exhaustive
  MaxSim scores. Absolute error on each dataset at p50 / p99 / p100
  was **0 / 0.000003815 / 0.000019074**. All 1,300 exhaustive semantic
  top tens matched the CPU calculation in order. This tests scoring
  given the same query vectors.
- We [simulated low GPU memory](checks/headroom.json) in a separate
  test build by raising three free-memory thresholds. Both servers
  skipped replay and caching. SciFact still scored every chunk and
  SciDocs still used the shortlist. All 2,600 judged calls matched.
  A fresh SciFact sync ran without overlap and reproduced all table
  hashes and the complete index. The [audit](../../../cuda-audit.md#what-happens-with-little-free-gpu-memory)
  distinguishes this preflight test from a failure during execution.
- In a [live reload](checks/reload.json) we queued eight requests at a
  time, swapped two equal-length indexes, removed the file and restored
  it. All 2,400 successful responses matched fresh reference processes,
  with 2,400 launches, no bypasses and two expected missing-index errors.
- Both CPU packages returned identical F32 responses on each corpus.
  Both CUDA packages also matched at F32. Comparing **across devices**
  failed the strict SciDocs check on both builds. All 2,000 top tens had
  the same members. One hybrid result swapped ranks 5 and 6. Four fused
  scores changed across three queries. The [numerical audit](../../../cuda-audit.md#one-cross-device-f32-ranking-difference)
  traces the small semantic margins and their effect on reciprocal rank
  fusion. We kept the original threshold.
- The [test log](checks/validation.json) records 756 CPU tests, 809
  CUDA tests, two example tests, 43 Python tests and the installed CLI
  and MCP smoke tests. Both workspace builds passed Clippy with
  warnings denied.
- In the [mixed workload](checks/interleave.json) a single encoder moved
  between threads while alternating queries and documents. With both
  one and six Rayon threads, the run processed 2,384 documents, completed
  28 pairs and replayed 25 queries. All tensors and document lengths
  matched an independent encoder on a single explicit stream.
- [Compute Sanitizer](checks/sanitizer.txt) checked four query tests,
  three document-order tests and two document-stream tests. Memcheck
  passed all nine together. An earlier combined initcheck exhausted
  GPU memory. Running each document size in its own process, the
  query tests together and the stream tests together passed all nine
  with zero reported errors. Synccheck passed the same nine tests
  in five processes. The [commands](reproduce.md#check-full-width-inputs-and-document-order)
  keep the full inputs and assertions.

## Complete release

We returned to the package built from `13d1a8e144da` before the CUDA
corrections and speed work. A used that package and B used the current
one. Each built its own index. The two SciFact indexes have 9,000 chunks
each. The SciDocs indexes have 37,567. Only SciFact fits the decoded
cache budget. The historical package always used a shortlist.

This measures the entire release. Scoring policy, kernel arithmetic
and stored vectors can all change the ranking. Every repetition had
to reproduce its own build's answers. The earlier release study also
recorded the same two sets of answers. These timings include automatic
replay in B.

![SciFact warm search, p50, p99, p100 and recall](release/scifact.svg)

| Corpus                                          |         Tool | Calls |                       A, ms |                   B, ms | p50 change | Paired A/B | Wins |
| ----------------------------------------------- | -----------: | ----: | --------------------------: | ----------------------: | ---------: | ---------: | ---: |
| [SciFact](release/scifact-bf16-history.json.gz) | MCP semantic | 2,400 |  64.343 / 186.085 / 437.847 | 3.660 / 14.790 / 32.556 |     -94.3% |    17.058× |  8/8 |
| [SciFact](release/scifact-bf16-history.json.gz) |   MCP hybrid | 2,400 | 76.143 / 236.101 / 1007.663 |  4.367 / 9.257 / 25.825 |     -94.3% |    17.561× |  8/8 |
| [SciDocs](release/scidocs-bf16-history.json.gz) | MCP semantic | 4,000 | 267.939 / 499.507 / 785.408 | 5.496 / 10.248 / 27.165 |     -97.9% |    48.950× |  4/4 |
| [SciDocs](release/scidocs-bf16-history.json.gz) |   MCP hybrid | 4,000 | 278.310 / 518.935 / 631.376 | 7.440 / 14.148 / 33.660 |     -97.3% |    38.051× |  4/4 |

| Corpus                                          |         Tool |       Recall@10 |         nDCG@10 |
| ----------------------------------------------- | -----------: | --------------: | --------------: |
| [SciFact](release/scifact-bf16-history.json.gz) | MCP semantic | 55.61% → 86.89% | 0.5085 → 0.7520 |
| [SciFact](release/scifact-bf16-history.json.gz) |   MCP hybrid | 73.68% → 85.79% | 0.6417 → 0.7401 |
| [SciDocs](release/scidocs-bf16-history.json.gz) | MCP semantic |   6.41% → 6.47% | 0.0668 → 0.0673 |
| [SciDocs](release/scidocs-bf16-history.json.gz) |   MCP hybrid | 10.71% → 10.67% | 0.1035 → 0.1033 |

First calls at p50 / p99 / p100 follow the same protocol as above.

| Corpus                                          |         Tool | Calls |                          A, ms |                         B, ms | p50 change |
| ----------------------------------------------- | -----------: | ----: | -----------------------------: | ----------------------------: | ---------: |
| [SciFact](release/scifact-bf16-history.json.gz) | MCP semantic |     8 |  783.452 / 1042.262 / 1042.262 | 758.334 / 1251.847 / 1251.847 |      -3.2% |
| [SciFact](release/scifact-bf16-history.json.gz) |   MCP hybrid |     8 |     65.858 / 113.933 / 113.933 |       3.878 / 10.620 / 10.620 |     -94.1% |
| [SciDocs](release/scidocs-bf16-history.json.gz) | MCP semantic |     4 | 1097.024 / 1607.323 / 1607.323 |   842.738 / 856.705 / 856.705 |     -23.2% |
| [SciDocs](release/scidocs-bf16-history.json.gz) |   MCP hybrid |     4 |    278.313 / 523.310 / 523.310 |       7.379 / 21.318 / 21.318 |     -97.3% |

### Second full release run on SciFact

Two intervals in the machine load trace lasted 33.9 and 12.6 seconds
when the sampling process stopped and was restarted. The separate
client recorded all 2,400 warm calls per tool and build, including those
intervals. We kept that comparison in the chart. We repeated all eight
pairs using the same executables and files to collect a second trace.

Warm calls in the repeat follow.

| Corpus                                                 |         Tool | Calls |                      A, ms |                   B, ms | p50 change | Paired A/B | Wins |
| ------------------------------------------------------ | -----------: | ----: | -------------------------: | ----------------------: | ---------: | ---------: | ---: |
| [SciFact](release/scifact-bf16-history-repeat.json.gz) | MCP semantic | 2,400 | 62.160 / 101.701 / 126.801 |   3.770 / 6.034 / 8.720 |     -93.9% |    16.270× |  8/8 |
| [SciFact](release/scifact-bf16-history-repeat.json.gz) |   MCP hybrid | 2,400 |  73.327 / 98.661 / 136.952 | 4.385 / 13.360 / 26.828 |     -94.0% |    17.114× |  8/8 |

First calls in the repeat follow.

| Corpus                                                 |         Tool | Calls |                         A, ms |                         B, ms | p50 change |
| ------------------------------------------------------ | -----------: | ----: | ----------------------------: | ----------------------------: | ---------: |
| [SciFact](release/scifact-bf16-history-repeat.json.gz) | MCP semantic |     8 | 807.132 / 1188.022 / 1188.022 | 781.220 / 1163.861 / 1163.861 |      -3.2% |
| [SciFact](release/scifact-bf16-history-repeat.json.gz) |   MCP hybrid |     8 |      64.975 / 66.594 / 66.594 |         4.193 / 7.130 / 7.130 |     -93.5% |

The longest interval between load samples was 5.3 seconds in
the repeat. The indexes, build hashes, model, launch counts, rankings
and complete response digests matched the first run for each arm.
Each build had similar warm medians across both trials. The extreme
values varied more, particularly on the historical build. All 16
SciFact process pairs favored the automatic build at p50 for both tools.

The [SciFact](release/scifact.csv) and [SciDocs](release/scidocs.csv)
tables include the index and response hashes. The [earlier study](../../../release-results.md#timing-with-identical-full-responses)
also isolated the cost of scoring using an identical shortlist on the
original index. The current package chooses its scoring policy automatically.
