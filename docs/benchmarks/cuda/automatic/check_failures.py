"""Confirm that the offline release check rejects damaged evidence in memory."""

import argparse
from pathlib import Path
from unittest.mock import patch

import verify

# File, field path, replacement and expected reason for rejection.
CASES = [
    ("encoder/scifact-prefixes.json.gz", "pairs.0.b.launches", 0, "launches"),
    ("encoder/scifact-prefixes.json.gz", "pairs.1.a.sha256", "0" * 64, "output"),
    ("encoder/scifact-prefixes.json.gz", "pairs.0.a.ns.0", [1], "sample"),
    ("checks/stale.json", "scifact.retained_index_bytes", 0, "stale"),
    ("mcp/scifact-f32-b.json.gz", "responses.search.digest", "0" * 64, "digest"),
    ("encoder/scifact.json.gz", "summary.warm.latency.b.p100_ms", 0, "timings"),
    ("mcp/scifact.json.gz", "summary.semantic_search.latency.b.p100_ms", 0, "latency"),
    ("mcp/scifact.json.gz", "query_graph.b.bypasses", 1, "graph"),
    ("encoder/scidocs-repeat.json.gz", "pairs.3.b.launches", 0, "launches"),
    ("mcp/scifact-control-repeat.json.gz", "query_graph.a.bypasses", 1, "graph"),
    ("adjacent/scifact.json.gz", "pairs.0.a.search", [42], "samples"),
    ("adjacent/scifact-control.json.gz", "pairs.1.a.cached", 0, "cache"),
    ("adjacent/scidocs.json.gz", "pairs.1.b.digests.search", "0" * 64, "responses"),
    ("release/scifact-bf16-history.json.gz", "baseline.index", "0" * 64, "release"),
    (
        "release/scifact-bf16-history-repeat.json.gz",
        "commands.b",
        "0" * 64,
        "another executable",
    ),
    ("checks/scifact-scores.json", "matching_exports.sha256", "0" * 64, "export"),
    ("documents/scifact-sync.json.gz", "transfer.submissions", 1, "transfer"),
    ("checks/scidocs-f32-summary.json", "search.changed_scores", 0, "score"),
    ("checks/scidocs-f32-margins.json", "cases", {}, "F32"),
    ("documents/scifact-sync.json.gz", "document_pairs.b", 0, "overlap"),
    ("documents/scidocs-control-sync.json.gz", "document_pairs.a", 0, "overlap"),
    ("documents/scidocs-repeat-sync.json.gz", "document_pairs.a", 293, "overlap"),
    ("checks/batches.json", "compared_to_64.16.changed_components", 0, "sensitivity"),
    ("checks/document-memory.json", "batches.16.memory_mib.0.a", [1], "memory"),
    ("documents/encoder-64.json.gz", "document_pairs.b", 0, "builds"),
    ("documents/workers-16.json.gz", "runtime.docs", 127, "workload"),
    ("documents/encoder-32.json.gz", "dump_sha256", "0" * 64, "workload"),
    ("documents/workers-64.json.gz", "pairs.0.b.0", -1, "latency"),
    ("checks/interleave.json", "0.document_pairs", 0, "interleaved"),
    ("checks/headroom.json", "scifact.streamed", 0, "low-memory search"),
    ("checks/headroom.json", "sync.document_pairs", 70, "low-memory build"),
    ("checks/reload.json", "matched_responses", 0, "replacement"),
]


def reject(archives, name, field, replacement, reason):
    read = verify.read_report
    changed = False

    def altered_report(path):
        nonlocal changed
        data = read(path)
        if path == verify.HERE / name:
            row = data
            *parents, last = field.split(".")
            for key in parents:
                row = row[int(key) if isinstance(row, list) else key]
            key = int(last) if isinstance(row, list) else last
            if row[key] == replacement:
                raise AssertionError(f"unchanged mutation in {name} {field}")
            row[key] = replacement
            changed = True
        return data

    with patch.object(verify, "read_report", altered_report):
        try:
            list(verify.recordings(verify.HERE, archives))
        except ValueError as error:
            if changed and reason in str(error):
                return
            raise
    raise AssertionError(f"accepted {name} {field}")


def reject_duplicate_round():
    read = verify.read_report

    def duplicate(path):
        if path == verify.HERE / "encoder/scifact-repeat.json.gz":
            path = path.with_name("scifact.json.gz")
        return read(path)

    with patch.object(verify, "read_report", duplicate):
        try:
            list(verify.pooled(verify.HERE))
        except ValueError as error:
            if "repeated or missing timings" in str(error):
                return
            raise
    raise AssertionError("accepted a duplicate round")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    archives = parser.parse_args().archives
    # The unmodified recordings must pass before any expected failures.
    list(verify.recordings(verify.HERE, archives))
    list(verify.pooled(verify.HERE))
    for case in CASES:
        reject(archives, *case)
    reject_duplicate_round()
    print(f"Rejected {len(CASES)} altered fields and one duplicated round")
