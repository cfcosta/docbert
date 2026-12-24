"""Check semantic MCP results against CPU MaxSim on the actual v3 index.

Pass mcp_scores, the BEIR ZIP, a --default-model fixture and two
--samples reports in shortlist, exhaustive order. The CUDA example
supplies the query vectors, chunk owners and scores. NumPy and CPU
PyTorch decode the stored bytes and recompute every chunk score.
Use --compare-eager with an earlier executable to compare the complete
BF16 exports from the two builds with their default query paths.
"""

import argparse
import hashlib
import itertools
import json
import os
import struct
import subprocess
import tempfile
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from bench_fixture import DEFAULT_MODEL, check_default, digest, read_report
from scifact import DATASETS, read_archive


def decode(path):
    with path.open("rb") as f:
        magic, version, dim, bits, k, _, n = struct.unpack("<8sIIIIIQ", f.read(36))
        if (magic, version) != (b"PLAIDIDX", 3) or bits not in (1, 2, 4, 8):
            raise ValueError("expected a v3 index")
        centers = np.fromfile(f, "<f4", k * dim).reshape(k, dim)
        f.seek(((1 << bits) - 1) * 4, 1)
        weights = np.fromfile(f, "<f4", 1 << bits)
        ids = np.fromfile(f, "<u8", n)
        lengths = np.fromfile(f, "<u4", n).astype(np.int64)
        rows = int(lengths.sum())
        codes = np.fromfile(f, "<u4", rows)
        slots = 8 // bits
        stride = (dim + slots - 1) // slots
        packed = np.fromfile(f, "u1").reshape(rows, stride)
    if len(lengths) != n or not lengths.all() or codes.max() >= k:
        raise ValueError("invalid chunks")
    values = torch.empty((rows, dim), dtype=torch.float32)
    shifts = np.arange(0, 8, bits, dtype=np.uint8)
    for start in range(0, rows, 32768):
        part = slice(start, min(rows, start + 32768))
        buckets = ((packed[part, :, None] >> shifts) & ((1 << bits) - 1)).reshape(
            -1, stride * slots
        )
        raw = torch.from_numpy(centers[codes[part]] + weights[buckets[:, :dim]])
        values[part] = raw / raw.square().sum(1, keepdim=True).sqrt().clamp_min(1e-12)
    return ids, torch.from_numpy(lengths), values


def maxsim(rows, lengths, queries):
    """Bound temporary memory, keeping chunk boundaries and query order."""
    vectors = torch.cat(queries).T.contiguous()
    maxima = []
    start = 0
    for sizes in lengths.split(2048):
        stop = start + int(sizes.sum())
        dots = rows[start:stop] @ vectors
        maxima.append(torch.segment_reduce(dots, "max", lengths=sizes))
        start = stop
    for group in torch.cat(maxima).split(list(map(len, queries)), dim=1):
        total = torch.zeros(len(lengths), dtype=torch.float32)
        for column in group.unbind(1):
            total += column
        yield total.numpy()


def check_errors(reference, scores, histogram):
    errors = np.abs(reference - scores)
    error = float(errors.max())
    if not error <= 1e-4:
        raise ValueError(f"excessive MaxSim error {error}")
    # Keep every observed F32 difference, including exact matches. This
    # avoids storing one Python object per query/chunk pair.
    values, counts = np.unique(errors, return_counts=True)
    histogram.update(dict(zip(values.tolist(), counts.tolist(), strict=True)))


def error_summary(histogram):
    values = sorted(histogram)
    cumulative = list(itertools.accumulate(histogram[v] for v in values))
    count = cumulative[-1]

    def rank(n):
        return values[bisect_left(cumulative, n)]

    return {
        "samples": count,
        "p50": (rank((count + 1) // 2) + rank(count // 2 + 1)) / 2,
        "p99": rank((99 * count + 99) // 100),
        "p100": values[-1],
        "frequencies": [[v, histogram[v]] for v in values],
    }


def compare_exports(eager, candidate):
    """Compare the complete export, including metadata and nonwinning scores."""
    signature = hashlib.sha256()
    size = 0
    eager.seek(0)
    candidate.seek(0)
    while True:
        chunk = eager.read(1024 * 1024)
        if candidate.read(1024 * 1024) != chunk:
            raise ValueError(f"different CUDA exports in block starting at {size}")
        if not chunk:
            break
        size += len(chunk)
        signature.update(chunk)
    if not size:
        raise ValueError("empty CUDA export")
    return {"bytes": size, "sha256": signature.hexdigest()}


def verify(stream, directory, manifest, corpus, judgments, reports):
    info = json.loads(stream.readline())
    ids, lengths, rows = decode(directory / "data/plaid.idx")
    if info["dtype"] != manifest["dtype"] or ids.tolist() != info["chunk_ids"]:
        raise ValueError("encoder or chunk mismatch")
    # Keep metadata in numeric ID order for stable score ties.
    documents = sorted(info["documents"])
    names = [path.removesuffix(".md") for _, _, path in documents]
    if (
        any(c != manifest["collection"] for _, c, _ in documents)
        or len(names) != len(corpus)
        or len({doc[0] for doc in documents}) != len(names)
        or set(names) != corpus.keys()
        or len(info["owners"]) != len(ids)
        or not all(info["owners"])
    ):
        raise ValueError("unexpected metadata or missing owner")
    lookup = {doc[0]: i for i, doc in enumerate(documents)}
    owner = np.array([lookup[d] for chunk in info["owners"] for d in chunk])
    chunk = np.repeat(np.arange(len(ids)), list(map(len, info["owners"])))

    def rank(scores):
        best = np.full(len(names), -np.inf, dtype=np.float32)
        np.maximum.at(best, owner, scores[chunk])
        ordered = np.argsort(-best, stable=True)
        return [names[i] for i in ordered[np.isfinite(best[ordered])]]

    def limited(indices, scores):
        candidates = np.full(len(ids), -np.inf, dtype=np.float32)
        candidates[indices] = scores
        return rank(candidates)[:10]

    expected = [r["responses"]["semantic_search"]["ranked"] for r in reports]
    if any(answers.keys() != judgments.keys() for answers in expected):
        raise ValueError("expected a result for every judged query")
    errors, shared_errors = Counter(), Counter()
    first, different_order, different_set, losses = [], [], [], {}
    keys = sorted(judgments)
    queries = hashlib.sha256()
    for group in itertools.batched(keys, 8):
        batch = [json.loads(stream.readline()) for _ in group]
        vectors = [
            torch.tensor(r["query"], dtype=torch.float32).reshape(-1, rows.shape[1])
            for r in batch
        ]
        # Same length-prefixed format as the public query_replay encoder.
        for vector in vectors:
            queries.update(struct.pack("<I", len(vector)))
            queries.update(vector.numpy().astype("<f4", copy=False).tobytes())
        for key, record, cpu in zip(
            group, batch, maxsim(rows, lengths, vectors), strict=True
        ):
            full = np.asarray(record["full"], dtype=np.float32)
            if record["key"] != key or full.shape != (len(ids),):
                raise ValueError("wrong query or chunk count")
            check_errors(cpu, full, errors)
            selected, scores = zip(*record["shortlist"], strict=True)
            taken = np.asarray(selected)
            scores = np.asarray(scores, dtype=np.float32)
            if not (0 <= taken.min() <= taken.max() < len(ids)) or len(
                set(selected)
            ) != len(selected):
                raise ValueError("invalid shortlist")
            check_errors(full[taken], scores, shared_errors)
            prefix = np.lexsort((ids, -full))[:80]
            a, b = limited(taken, scores), limited(prefix, full[prefix])
            if a != expected[0][key] or b != expected[1][key]:
                raise ValueError(f"CUDA scores do not reproduce MCP ranking on {key}")
            reference = rank(cpu)
            if b[:1] != reference[:1]:
                first.append(key)
            if b != reference[:10]:
                different_order.append(key)
            if set(b) != set(reference[:10]):
                different_set.append(key)
            relevant = set(judgments[key])
            if len(relevant.intersection(a)) > len(relevant.intersection(b)):
                all_docs = rank(full)
                losses[key] = {
                    d: [a.index(d) + 1, all_docs.index(d) + 1, reference.index(d) + 1]
                    for d in sorted(relevant.intersection(a).difference(b))
                }
    if stream.read(1):
        raise ValueError("unexpected additional queries")
    return {
        "index": manifest["index"],
        "dtype": info["dtype"],
        "queries": len(keys),
        "query_sha256": queries.hexdigest(),
        "scores": len(keys) * len(ids),
        "max_abs_cpu_cuda": max(errors),
        "max_abs_shortlist_full_cuda": max(shared_errors),
        "absolute_errors": {
            "cpu_cuda": error_summary(errors),
            "shortlist_full_cuda": error_summary(shared_errors),
        },
        "different_cpu_top1": first,
        "different_cpu_top10_order": different_order,
        "different_cpu_top10_set": different_set,
        "recall_losses_shortlist_full_cpu_ranks": losses,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "archive", "directory", "shortlist", "exhaustive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--compare-eager", type=Path, metavar="BASELINE_EXE")
    args = parser.parse_args()
    fixture = json.loads((args.directory / "fixture.json").read_text())
    dataset = fixture["collection"]
    corpus, queries, judgments = read_archive(args.archive, dataset)
    reports = [read_report(p) for p in (args.shortlist, args.exhaustive)]
    check_default(args.directory, fixture, (args.directory / DEFAULT_MODEL).resolve())
    if (
        digest(args.directory / "data/plaid.idx") != fixture["index"]
        or fixture["dataset"] != DATASETS[dataset][0]
        or any(any(r[k] != v for k, v in fixture.items()) for r in reports)
    ):
        raise ValueError("fixture mismatch")
    env = dict(os.environ, HF_HUB_OFFLINE="1", DOCBERT_EMBEDDING_DTYPE=fixture["dtype"])
    env.pop("DOCBERT_MODEL", None)
    env.pop("DOCBERT_CUDA_QUERY_GRAPH", None)  # Older reference executables
    payload = json.dumps({k: queries[k] for k in judgments}).encode()

    def export(executable, stream):
        subprocess.run(
            [executable.resolve()],
            cwd=args.directory,
            check=True,
            env=env,
            stdout=stream,
            input=payload,
        )

    with tempfile.TemporaryFile() as stream:
        if args.compare_eager:
            if fixture["dtype"] != "bf16":
                parser.error("--compare-eager requires a BF16 fixture")
            if digest(args.compare_eager) == digest(args.exe):
                parser.error("compare two different builds")
            with tempfile.TemporaryFile() as eager:
                export(args.compare_eager, eager)
                export(args.exe, stream)
                comparison = compare_exports(eager, stream)
        else:
            export(args.exe, stream)
        stream.seek(0)
        result = verify(stream, args.directory, fixture, corpus, judgments, reports)
        if args.compare_eager:
            result["matching_exports"] = {
                **comparison,
                "eager": digest(args.compare_eager),
                "automatic": digest(args.exe),
            }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
