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
