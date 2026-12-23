"""Verify CUDA index replacement in a single long-lived MCP session on Unix.

Use the two SciFact BF16 fixtures from docs/benchmarks/release. Only
disposable copies change. The reference replays stream every chunk.
"""

import argparse
import itertools
import json
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from bench_fixture import DEFAULT_MODEL, digest
from scifact import read_archive

bench = runpy.run_path(str(Path(__file__).with_name("bench-mcp.py")))
request = bench["request"]


def canonical(response):
    return json.dumps(response, sort_keys=True, allow_nan=False)


def hits(response):
    return [row["path"] for row in response["structuredContent"]["results"]]


def publish(index, source, modified):
    pending = index.with_suffix(".pending")
    shutil.copyfile(source, pending)
    os.utime(pending, ns=(modified, modified))
    before = index.stat() if index.exists() else None
    pending.replace(index)
    after = index.stat()
    if before is not None and (
        before.st_ino == after.st_ino
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_size != after.st_size
    ):
        raise ValueError("expected only the file identity to change")


def check_pending(server, seq, tool, batch, queries):
    """Match each outstanding request to its own reference, in any reply order."""
    pending = {}
    for key, expected in batch:
        number = next(seq)
        pending[number] = (key, expected)
        message = {
            "jsonrpc": "2.0",
            "id": number,
            "method": "tools/call",
            "params": {"name": tool, "arguments": {"query": queries[key], "limit": 10}},
        }
        server.stdin.write(json.dumps(message) + "\n")
    server.stdin.flush()
    while pending:
        raw = server.stdout.readline()
        if not raw:
            raise ValueError("server closed with requests outstanding")
        reply = json.loads(raw)
        if "id" not in reply and "method" in reply:
            continue
        if reply.get("id") not in pending or "error" in reply:
            raise ValueError(f"unexpected reply: {reply}")
        key, expected = pending.pop(reply["id"])
        if canonical(reply["result"]) != canonical(expected):
            raise ValueError(f"queued {tool} {key} differed from streaming")


def check_live(server, index, sources, modified, reference, queries, *, queued=False):
    request(
        server,
        0,
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "docbert-reload", "version": "1"},
        },
    )
    request(server, None, "notifications/initialized", {})
    seq = itertools.count(1)

    def call(tool, query):
        return request(
            server,
            next(seq),
            "tools/call",
            {"name": tool, "arguments": {"query": query, "limit": 10}},
        )

    def check(label):
        for tool, answers in reference[label].items():
            if queued:
                for batch in itertools.batched(answers.items(), 8):
                    check_pending(server, seq, tool, batch, queries)
                continue
            for key, expected in answers.items():
                got = call(tool, queries[key])
                if canonical(got) != canonical(expected):
                    raise ValueError(f"{label} {tool} {key} differed from streaming")

    # Preserve the mtime across both index replacements.
    check("fresh")
    for label in ("historical", "fresh"):
        publish(index, sources[label], modified)
        check(label)
    # Reuse the very same inode after removing the index from view.
    saved = index.with_suffix(".saved")
    index.rename(saved)
    for tool in reference["fresh"]:
        try:
            call(tool, queries[min(reference["fresh"][tool])])
        except ValueError as e:
            if "PLAID semantic index is not built" not in str(e):
                raise
        else:
            raise ValueError(f"{tool} returned a stale response without an index")
    saved.rename(index)
    check("fresh")


def compare(args, root):
    corpus, queries, judgments = read_archive(args.archive)
    settings = SimpleNamespace(
        dataset="scifact",
        default_model=True,
        model=args.snapshot,
        dtype="bf16",
        count=len(judgments),
        tools=("semantic_search", "search"),
        cache_mib=None,
        memory=False,
        pairs=0,
        samples=False,
    )
    inputs = {"fresh": args.fresh, "historical": args.historical}
    sources = {label: folder / "data/plaid.idx" for label, folder in inputs.items()}
    fixtures = {
        label: bench["fixture"](settings, folder, corpus)
        for label, folder in inputs.items()
    }
    if (
        fixtures["fresh"]["index"] == fixtures["historical"]["index"]
        or fixtures["fresh"]["layout"] != fixtures["historical"]["layout"]
    ):
        raise ValueError("expected two different indexes of the same layout")
    settings.fits = fixtures["fresh"]["layout"]["cache_bound_bytes"] <= 512 << 20
    if not settings.fits:
        raise ValueError("expected an index eligible for the default CUDA cache")
    alias = root / DEFAULT_MODEL
    alias.parent.mkdir()
    alias.symlink_to(args.snapshot, target_is_directory=True)
    data = root / "data"
    data.mkdir()
    index = data / "plaid.idx"
    for name in ("config.db", "embeddings.db"):
        shutil.copyfile(args.fresh / "data" / name, data / name)
    shutil.copytree(args.fresh / "data/tantivy", data / "tantivy")
    env = dict(
        os.environ,
        DOCBERT_DATA_DIR=str(data),
        DOCBERT_EMBEDDING_DTYPE="bf16",
        HF_HUB_OFFLINE="1",
        DOCBERT_CUDA_QUERY_GRAPH="0",
        DOCBERT_LOG="warn,docbert_core::plaid=debug,docbert_core::model_manager=debug",
    )
    for key in (
        "DOCBERT_PLAID_SEARCH",
        "DOCBERT_PLAID_CACHE_MIB",
        "DOCBERT_EMBEDDING_BATCH_SIZE",
        "DOCBERT_MODEL",
    ):
        env.pop(key, None)
    modified = sources["fresh"].stat().st_mtime_ns
    reference = {}
    records = {}
    for label in ("historical", "fresh"):
        publish(index, sources[label], modified)
        capture = {}
        replay = bench["replay"](
            settings, env, args.exe, "stream", queries, judgments, capture=capture
        )
        reference[label] = capture
        records[label] = {
            "index": digest(index),
            "responses": {tool: replay[tool]["digest"] for tool in settings.tools},
        }
        if records[label]["index"] != fixtures[label]["index"]:
            raise ValueError("index changed during the check")

    def changed(view):
        return {
            tool: sum(
                view(reference["fresh"][tool][q])
                != view(reference["historical"][tool][q])
                for q in judgments
            )
            for tool in settings.tools
        }

    different = changed(canonical)
    if min(different.values()) == 0:
        raise ValueError("an unchanged response set cannot detect stale results")
    if args.query_graph:
        env["DOCBERT_CUDA_QUERY_GRAPH"] = "1"
    with (
        tempfile.TemporaryFile(mode="w+t") as log,
        subprocess.Popen(
            [args.exe, "mcp"],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            encoding="utf8",
            env=env,
        ) as server,
    ):
        try:
            check_live(
                server, index, sources, modified, reference, queries, queued=args.queued
            )
        finally:
            server.stdin.close()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
                raise
            log.seek(0)
            logs = log.read()
    successful = len(judgments) * len(settings.tools) * 4
    snapshots = logs.count("PLAID prepared CUDA snapshot")
    if (
        server.returncode
        or snapshots != 4
        or logs.count("PLAID exhaustive search with resident rows") != successful
    ):
        raise ValueError(
            f"unexpected dispatch, snapshots={snapshots}, log tail {logs[-500:]}"
        )
    dispatch = bench["graph_dispatch"](logs, successful, args.query_graph)
    return {
        **({"query_graph": dispatch} if args.query_graph else {}),
        **({"window": 8} if args.queued else {}),
        "binary_sha256": digest(args.exe),
        "collection": settings.dataset,
        "dtype": settings.dtype,
        "queries": len(judgments),
        "bytes": index.stat().st_size,
        "streamed": records,
        "changed_responses_by_tool": different,
        "changed_top_tens_by_tool": changed(hits),
        "live_order": ["fresh", "historical", "fresh", "missing", "restored"],
        "matched_responses": successful,
        "missing_index_errors": len(settings.tools),
        "snapshots": snapshots,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "snapshot", "archive", "fresh", "historical"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--query-graph",
        action="store_true",
        help="compare CUDA graph replay with eager streamed responses",
    )
    parser.add_argument(
        "--queued",
        action="store_true",
        help="send eight live requests before reading their replies",
    )
    args = parser.parse_args()
    args.exe = args.exe.absolute()
    args.snapshot = args.snapshot.absolute()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(compare(args, Path(tmp)), indent=2))
