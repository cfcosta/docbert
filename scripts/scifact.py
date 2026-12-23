"""Full-corpus retrieval diagnostic for check-encoder-reference.py."""

import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from zipfile import ZipFile

SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"


# Archive digest, document count, judged queries and positive judgments.
DATASETS = {
    "scifact": (SHA256, 5183, 300, 339),
    "scidocs": (
        "96640201687767c9b1fcc5af7a80b90fb325b37fa25329c2586c25edcfa17ef1",
        25657,
        1000,
        4928,
    ),
}


def read_archive(archive, dataset="scifact"):
    """Read the pinned corpus, original query strings and positive test judgments."""
    checksum, documents, tests, positives = DATASETS[dataset]
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"unexpected BEIR {dataset} archive")
    with ZipFile(archive) as data:
        judgments = defaultdict(list)
        with data.open(f"{dataset}/qrels/test.tsv") as src:
            for row in csv.DictReader(io.TextIOWrapper(src), delimiter="\t"):
                relevance = int(row["score"])
                if relevance == 0:
                    continue
                if relevance != 1:
                    raise ValueError("expected binary judgments")
                judgments[row["query-id"]].append(row["corpus-id"])
        with data.open(f"{dataset}/queries.jsonl") as src:
            queries = {q["_id"]: q["text"] for q in map(json.loads, src)}
        with data.open(f"{dataset}/corpus.jsonl") as src:
            corpus = {
                d["_id"]: (d["title"] + " " + d["text"]).strip()
                for d in map(json.loads, src)
            }
    if (
        len(judgments) != tests
        or len(corpus) != documents
        or sum(map(len, judgments.values())) != positives
        or not judgments.keys() <= queries.keys()
        or any(
            len(set(ids)) != len(ids) or any(i not in corpus for i in ids)
            for ids in judgments.values()
        )
    ):
        raise ValueError(f"incomplete {dataset} test set")

    return corpus, queries, judgments


def cases(archive, tokenizer, config):
    """Pair each BEIR test query with every document, without candidate pruning."""
    corpus, queries, judgments = read_archive(archive)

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

    def digest(outputs):
        hasher = hashlib.sha256()
        for batch in batches:
            name = batch["name"]
            hasher.update(ref[name + ".lengths"].numpy().tobytes())
            hasher.update(outputs[name].numpy().tobytes())
        return hasher.hexdigest()

    report = metrics(workload, expected, got)
    report["reference_embedding_sha256"] = digest(ref)
    report["embedding_sha256"] = digest(actual)
    return expected, got, summary, report


def replay_metrics(workload, exhaustive, top10, top100, semantic=None, hybrid=None):
    """Score ranked (corpus position, F32 bits) lists from retrieval_speed."""
    import math
    import statistics
    import struct

    queries, docs = workload["queries"], workload["documents"]

    def ranked(hits, limit):
        if len(hits) > limit:
            raise ValueError("too many hits")
        last = None
        scores = {}
        for i, bits in hits:
            if not 0 <= i < len(docs) or i in scores:
                raise ValueError("invalid or duplicate corpus position")
            value = struct.unpack("<f", struct.pack("<I", bits))[0]
            key = (-value, i)
            if not math.isfinite(value) or (last is not None and key < last):
                raise ValueError("nonfinite or unsorted score")
            last = key
            scores[i] = value
        return scores

    def dcg(hits):
        return sum(v / math.log2(rank + 2) for rank, v in enumerate(hits[:10]))

    def summarize(rows, limit):
        measures = defaultdict(list)
        differences, changed, max_delta = 0, 0, 0.0
        for qid, full, hits in zip(queries, exhaustive, rows, strict=True):
            reference = ranked(full, len(docs))
            if len(reference) != len(docs):
                raise ValueError("missing exhaustive result")
            actual = ranked(hits, limit)
            truth = set(workload["judgments"][qid])
            labels = [docs[i] in truth for i in list(actual)[:100]]
            measures["ndcg10"].append(dcg(labels) / dcg([1] * len(truth)))
            for k in (10, 100):
                if limit >= k:
                    measures[f"recall{k}"].append(sum(labels[:k]) / len(truth))
            top = list(reference)[:10]
            measures["overlap10"].append(len(set(top) & set(list(actual)[:10])) / 10)
            changed += next(iter(actual), None) != top[0]
            for i, score in actual.items():
                delta = abs(score - reference[i])
                differences += delta != 0
                max_delta = max(max_delta, delta)
        return {
            **{key: statistics.fmean(x) for key, x in measures.items()},
            "hits": sum(map(len, rows)),
            "empty": sum(not r for r in rows),
            "top1_changes": changed,
            "shared_score_changes": differences,
            "max_shared_score_delta": max_delta,
        }

    report = {
        "exhaustive": summarize(exhaustive, len(docs)),
        "top10": summarize(top10, 10),
        "top100": summarize(top100, 100),
    }
    if semantic is not None:
        report["semantic"] = summarize(semantic, 80)
    if hybrid is not None:
        report["hybrid_candidates"] = summarize(hybrid, 800)
    return report


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Score SciFact PLAID replay outputs")
    parser.add_argument("workload", type=Path)
    for name in ("exhaustive", "top10", "top100"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--semantic", type=Path)
    parser.add_argument("--hybrid", type=Path)
    args = parser.parse_args()
    workload = json.loads(args.workload.read_bytes())
    if workload["archive"] != SHA256:
        parser.error("unexpected SciFact workload")
    paths = [args.exhaustive, args.top10, args.top100, args.semantic, args.hybrid]
    files = [p.read_bytes() if p else None for p in paths]
    report = replay_metrics(
        workload, *(json.loads(f) if f is not None else None for f in files)
    )
    names = ("exhaustive", "top10", "top100", "semantic", "hybrid_candidates")
    for name, data in zip(names, files, strict=True):
        if data is not None:
            report[name]["sha256"] = hashlib.sha256(data).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))
