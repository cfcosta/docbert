"""Reconstruct the SciFact shortlist from a persisted DocBERT v3 fixture."""

import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from scifact import SHA256

# Probe count, score threshold and number of survivors before refinement.
PROFILES = {10: (1, 0.50, 256), 80: (2, 0.45, 1024), 800: (4, 0.40, 4096)}


def read_index(path):
    with path.open("rb") as f:
        magic, version, dim, bits, k, _, n = struct.unpack("<8sIIIIIQ", f.read(36))
        if (magic, version) != (b"PLAIDIDX", 3) or bits not in (1, 2, 4, 8):
            raise ValueError("expected a DocBERT v3 index")
        centers = np.fromfile(f, "<f4", k * dim).reshape(k, dim)
        f.seek(((2 << bits) - 1) * 4, 1)
        if not np.array_equal(np.fromfile(f, "<u8", n), np.arange(n)):
            raise ValueError("expected document IDs in corpus order")
        lengths = np.fromfile(f, "<u4", n)
        if not lengths.all() or len(lengths) != n:
            raise ValueError("expected one nonempty chunk per document")
        offsets = np.cumsum(lengths, dtype=np.int64) - lengths
        codes = np.fromfile(f, "<u4", int(lengths.sum()))
        if codes.max() >= k or path.stat().st_size - f.tell() != len(codes) * (
            (dim * bits + 7) // 8
        ):
            raise ValueError("inconsistent index contents")
    by_doc = np.zeros((n, k), dtype=bool)
    by_doc[np.repeat(np.arange(n), lengths), codes] = True
    return centers, offsets, codes, by_doc


def trace(workload, folder, exhaustive, replays):
    centers, offsets, codes, presence = read_index(folder / "plaid.idx")
    k, dim = centers.shape
    queries = json.loads((folder / "queries.json").read_bytes())
    docs = workload["documents"]
    if workload["archive"] != SHA256 or len(docs) != len(offsets):
        raise ValueError("workload mismatch")
    stats = {m: defaultdict(list) for m in PROFILES}
    for i, (qid, raw, full) in enumerate(
        zip(workload["queries"], queries, exhaustive, strict=True)
    ):
        query = np.asarray(raw, "<u4").view("<f4").reshape(-1, dim)
        relevant = {docs.index(d) for d in workload["judgments"][qid]}
        if len(full) != len(docs):
            raise ValueError("expected exhaustive ranking")
        # Preserve the scalar dot product's F32 accumulation order.
        qc = np.zeros((len(query), k), dtype=np.float32)
        for j in range(dim):
            qc += query[:, j, None] * centers[None, :, j]
        ranked = np.argsort(-qc, axis=1, stable=True)

        def approx(scores):
            total = np.zeros(len(docs), dtype=np.float32)
            for row in scores:
                total += np.maximum.reduceat(row[codes], offsets)
            return total

        exact_centers = approx(qc)
        for limit, (probes, threshold, keep) in PROFILES.items():
            row = stats[limit]
            active = qc.max(axis=0) >= np.float32(threshold)
            row["active_centers"].append(int(active.sum()))
            selected = np.unique(ranked[:, :probes])
            candidates = np.flatnonzero(
                presence[:, selected[active[selected]]].any(axis=1)
            )
            masked = (
                exact_centers if active.all() else approx(np.where(active, qc, -np.inf))
            )

            def trim(ids, scores, n):
                if len(ids) <= n:
                    return ids
                return ids[np.lexsort((ids, -scores[ids]))[:n]]

            first = trim(candidates, masked, keep)
            last = trim(first, exact_centers, keep // 4)
            for stage, ids in (
                ("probe", candidates),
                ("masked", first),
                ("refined", last),
            ):
                kept = set(ids.tolist())
                row[stage + "_count"].append(len(kept))
                row[stage + "_recall"].append(len(kept & relevant) / len(relevant))
                row[stage + "_lost_winner"].append(int(full[0][0] not in kept))
            returned = {d for d, _ in replays[limit][i]}
            if not returned.issubset(kept) or len(returned) != min(limit, len(kept)):
                raise ValueError(f"shortlist disagrees with replay for {qid=} {limit=}")
            row["winner_in_results"].append(int(full[0][0] in returned))
    return {
        limit: {
            name: (
                sum(values)
                if name.endswith(("winner", "results"))
                else sum(values) / len(values)
            )
            for name, values in counts.items()
        }
        for limit, counts in stats.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workload", "fixture", "exhaustive", "top10", "semantic", "hybrid"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    def read(p):
        return json.loads(p.read_bytes())

    cases = {10: read(args.top10), 80: read(args.semantic), 800: read(args.hybrid)}
    report = trace(read(args.workload), args.fixture, read(args.exhaustive), cases)
    print(json.dumps(report, allow_nan=False, indent=2))
