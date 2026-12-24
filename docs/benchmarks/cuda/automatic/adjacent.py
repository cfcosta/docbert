"""Compare consecutive MCP requests for the same query on two resident servers."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

from cross import TOOLS, bench, digest, read_archive, read_report

request = bench["request"]


@contextmanager
def client(exe, directory, fixture, result, count, automatic):
    env = dict(
        os.environ,
        DOCBERT_DATA_DIR=str(directory / "data"),
        DOCBERT_LOG="warn,docbert_core::plaid=debug,docbert_core::model_manager=debug",
        HF_HUB_OFFLINE="1",
    )
    for name in (
        "MODEL",
        "EMBEDDING_DTYPE",
        "EMBEDDING_BATCH_SIZE",
        "PLAID_SEARCH",
        "PLAID_CACHE_MIB",
        "CUDA_QUERY_GRAPH",
    ):
        env.pop("DOCBERT_" + name, None)
    with (
        tempfile.TemporaryFile(mode="w+t") as log,
        subprocess.Popen(
            [exe, "mcp"],
            cwd=directory,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        ) as server,
    ):
        try:
            request(
                server,
                0,
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "docbert-adjacent", "version": "1"},
                },
            )
            request(server, None, "notifications/initialized", {})
            status = request(
                server, 1, "tools/call", {"name": "status", "arguments": {}}
            )["structuredContent"]
            if (
                status["documents"] != fixture["docs"]
                or status["model"] != fixture["model_id"]
            ):
                raise ValueError("wrong collection or model")
            yield server
        finally:
            server.stdin.close()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.seek(0)
            logs = log.read()
            if sys.exc_info()[0]:
                print(logs[-1500:], file=sys.stderr)
    if server.returncode:
        raise RuntimeError(logs[-1500:])
    result["query_graph"] = bench["graph_dispatch"](logs, count, automatic)
    fits = fixture["layout"]["cache_bound_bytes"] <= 512 << 20
    route = "exhaustive search with resident rows" if fits else "shortlist search"
    if logs.count("PLAID " + route) != count:
        raise ValueError("wrong scoring policy")
    result["cached"] = bench["snapshot_bytes"](logs, int(fits))


def compare(servers, queries, keys, pair, expected):
    seq = 1
    for tool in TOOLS:
        sha = hashlib.sha256()
        for pos, key in enumerate(keys[:5] + keys, start=-5):
            seq += 1
            payload = {"name": tool, "arguments": {"query": queries[key], "limit": 10}}
            answers = []
            # Each key goes to A first in half of the pairs. Alternate
            # the order within a process pair as well. Only one request
            # can be in flight. Compare responses after both timers stop.
            for side in reversed(servers) if pos % 2 else servers:
                start = time.perf_counter_ns()
                reply = request(servers[side], seq, "tools/call", payload)
                elapsed = time.perf_counter_ns() - start
                if pos >= 0:
                    pair[side][tool].append(elapsed)
                answers.append(reply)
            left, right = (
                json.dumps(r, sort_keys=True, allow_nan=False).encode() for r in answers
            )
            if left != right:
                raise ValueError(f"{key} changed result")
            if pos >= 0:
                sha.update(left + b"\n")
        if sha.hexdigest() != expected[tool]["digest"]:
            raise ValueError(f"{tool} changed complete responses")
        for row in pair.values():
            row["digests"][tool] = sha.hexdigest()


def measure(args):
    reference = read_report(args.reference)
    dataset = reference["collection"]
    corpus, queries, judgments = read_archive(args.archive, dataset)
    keys = sorted(judgments)
    cfg = SimpleNamespace(
        dataset=dataset, default_model=True, model=args.model, dtype="bf16"
    )
    fixture = bench["fixture"](cfg, args.directory, corpus)
    if any(fixture[key] != reference[key] for key in fixture):
        raise ValueError("changed fixture")
    programs = {"a": args.first, "b": args.second}
    commands = {side: digest(path) for side, path in programs.items()}
    control = commands["a"] == commands["b"]
    expected = reference["commands"].copy()
    if control:
        expected["a"] = expected["b"]
    if commands != expected:
        raise ValueError("wrong packages for this comparison")
    report = {"commands": commands, "index": fixture["index"], "pairs": []}
    for i in range(4 if control else 8):
        pair = {}
        with ExitStack() as stack:
            servers = {}
            for side in ("ab", "ba")[i % 2]:
                row = pair[side] = {"digests": {}, **{tool: [] for tool in TOOLS}}
                servers[side] = stack.enter_context(
                    client(
                        programs[side],
                        args.directory,
                        fixture,
                        row,
                        len(TOOLS) * (len(keys) + 5),
                        side == "b" or control,
                    )
                )
            compare(servers, queries, keys, pair, reference["responses"])
        report["pairs"].append(pair)
        print(dataset, i + 1, "".join(pair), file=sys.stderr, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "model", "archive", "directory", "reference"):
        parser.add_argument(key, type=lambda path: Path(path).resolve())
    print(json.dumps(measure(parser.parse_args())))
