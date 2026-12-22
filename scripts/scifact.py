"""Full-corpus retrieval diagnostic for check-encoder-reference.py."""

import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from zipfile import ZipFile

SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"


def cases(archive, tokenizer, config):
    """Pair each BEIR test query with every document, without candidate pruning."""
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("unexpected BEIR SciFact archive")
    with ZipFile(archive) as data:
        judgments = defaultdict(list)
        with data.open("scifact/qrels/test.tsv") as src:
            for row in csv.DictReader(io.TextIOWrapper(src), delimiter="\t"):
                if int(row["score"]) != 1:
                    raise ValueError("expected binary positive judgments")
                judgments[row["query-id"]].append(row["corpus-id"])
        with data.open("scifact/queries.jsonl") as src:
            queries = {q["_id"]: q["text"] for q in map(json.loads, src)}
        with data.open("scifact/corpus.jsonl") as src:
            corpus = {
                d["_id"]: (d["title"] + " " + d["text"]).strip()
                for d in map(json.loads, src)
            }
    if len(judgments) != 300 or len(corpus) != 5183:
        raise ValueError("incomplete SciFact test set")

    # Sorting puts short examples together. A long companion document
    # would hide attention errors that depend on the width of the batch.
    prefix = config["document_prefix"] + config.get("prompts", {}).get("document", "")
    tokenizer.enable_truncation(max_length=config["document_length"])
    tokens = tokenizer.encode_batch([prefix + doc for doc in corpus.values()])
    doc_ids = [
        name
        for _, name in sorted(
            (len(t.ids), name) for name, t in zip(corpus, tokens, strict=True)
        )
    ]
    query_ids = sorted(judgments)
    batches = []
    for kind, ids, texts in (("q", query_ids, queries), ("d", doc_ids, corpus)):
        for i in range(0, len(ids), 16):
            batches.append(
                {
                    "name": f"{kind}{i:04d}",
                    "query": kind == "q",
                    "texts": [texts[name] for name in ids[i : i + 16]],
                }
            )
    return batches, {
        "archive": SHA256,
        "queries": query_ids,
        "documents": doc_ids,
        "judgments": judgments,
    }


def scores(outputs, reference, batches):
    """Score all valid tokens. Bound the temporary by one document batch."""
    import torch

    def packed(batch):
        name = batch["name"]
        x = outputs[name]
        lens = reference[name + ".lengths"]
        return x[torch.arange(x.shape[1])[None, :] < lens[:, None]], lens

    queries, query_lengths = zip(
        *(packed(b) for b in batches if b["query"]), strict=True
    )
    questions = torch.cat(queries).T
    lengths = torch.cat(query_lengths)
    result = []
    for batch in batches:
        if batch["query"]:
            continue
        docs, doc_lengths = packed(batch)
        dots = docs @ questions
        best = torch.stack([part.amax(0) for part in dots.split(doc_lengths.tolist())])
        per_query = torch.segment_reduce(
            best.T.contiguous(), reduce="sum", lengths=lengths
        )
        result.append(per_query)
    return torch.cat(result, dim=1)


def metrics(workload, expected, actual):
    import torch

    queries, docs = workload["queries"], workload["documents"]
    if expected.shape != actual.shape or actual.shape != (len(queries), len(docs)):
        raise ValueError("wrong retrieval score matrix shape")
    if not actual.isfinite().all() or not expected.isfinite().all():
        raise ValueError("nonfinite retrieval scores")
    judgments = workload["judgments"]
    index = {name: i for i, name in enumerate(docs)}
    labels = torch.zeros_like(expected, dtype=torch.float64)
    for i, qid in enumerate(queries):
        labels[i, [index[d] for d in judgments[qid]]] = 1

    def ranks(matrix):
        # Same deterministic corpus order breaks exact score ties in both runs.
        order = matrix.argsort(dim=-1, descending=True, stable=True)[:, :100]
        hits = labels.gather(1, order)
        counts = labels.sum(dim=1)
        weights = torch.arange(2, 12, dtype=torch.float64).log2().reciprocal()
        ideal = weights.cumsum(0)[counts.long().clamp(max=10) - 1]
        return order, {
            "ndcg10": ((hits[:, :10] @ weights) / ideal).mean().item(),
            **{
                f"recall{k}": (hits[:, :k].sum(dim=1) / counts).mean().item()
                for k in (10, 100)
            },
        }

    left, original = ranks(expected)
    right, candidate = ranks(actual)
    overlap = (left[:, :10, None] == right[:, None, :10]).any(dim=2).double().mean()
    changes = []
    for i in (left[:, 0] != right[:, 0]).nonzero().flatten().tolist():
        a, b = left[i, 0].item(), right[i, 0].item()
        changes.append(
            {
                "query": queries[i],
                "before": docs[a],
                "after": docs[b],
                "reference_margin": (expected[i, a] - expected[i, b]).item(),
                "candidate_margin": (actual[i, b] - actual[i, a]).item(),
            }
        )
    delta = (actual - expected).abs()
    return {
        "queries": len(queries),
        "documents": len(docs),
        "pairs": actual.numel(),
        "reference": original,
        "candidate": candidate,
        "overlap10": overlap.item(),
        "changed": changes,
        "mean_score_delta": delta.mean().item(),
        "p99_score_delta": delta.quantile(0.99).item(),
    }


def compare(workload, batches, ref, actual, results):
    if workload["archive"] != SHA256:
        raise ValueError("unexpected SciFact workload")
    print("Scoring SciFact reference", file=sys.stderr, flush=True)
    expected = scores(ref, ref, batches)
    print("Scoring SciFact candidate", file=sys.stderr, flush=True)
    got = scores(actual, ref, batches)
    summary = {}
    for role, query in [("queries", True), ("documents", False)]:
        rows = [results[b["name"]] for b in batches if b["query"] == query]
        tokens = sum(row["tokens"] for row in rows)
        summary[role] = {
            "tokens": tokens,
            "min_cos": min(row["min_cos"] for row in rows),
            "mean_cos": sum(row["tokens"] * row["mean_cos"] for row in rows) / tokens,
            "max_abs": max(row["max_abs"] for row in rows),
        }
    digest = hashlib.sha256()
    for batch in batches:
        name = batch["name"]
        digest.update(ref[name + ".lengths"].numpy().tobytes())
        digest.update(actual[name].numpy().tobytes())
    report = metrics(workload, expected, got)
    report["embedding_sha256"] = digest.hexdigest()
    return expected, got, summary, report
