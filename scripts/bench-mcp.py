"""Exercise a separate SciFact data directory through DocBERT's stdio tools.

Run prepare once with a fresh directory and an offline model snapshot.
Reuse the same files and model for all subsequent runs.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scifact import SHA256, read_archive


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(args, corpus, env):
    args.directory.mkdir(parents=True, exist_ok=False)
    root = args.directory / "scifact"
    root.mkdir()
    for key, text in corpus.items():
        if not key.isdecimal():
            raise ValueError("unexpected corpus id")
        (root / f"{key}.md").write_text(text, encoding="utf8")
    subprocess.run(
        [args.exe, "collection", "add", root, "--name", "scifact"],
        env=env,
        check=True,
        stdout=sys.stderr,
    )
    subprocess.run([args.exe, "sync"], env=env, check=True, stdout=sys.stderr)


def request(server, seq, method, params):
    envelope = {"jsonrpc": "2.0", "method": method, "params": params}
    if seq is not None:
        envelope["id"] = seq
    server.stdin.write(json.dumps(envelope) + "\n")
    server.stdin.flush()
    if seq is None:
        return
    while True:
        line = server.stdout.readline()
        if not line:
            raise RuntimeError("MCP server closed the pipe")
        response = json.loads(line)
        if "id" not in response and "method" in response:
            continue
        if response.get("id") != seq or "error" in response:
            raise ValueError(f"unexpected response: {response}")
        value = response["result"]
        if value.get("isError"):
            raise ValueError(value)
        return value


def evaluate(results, judgments):
    counts = [[], []]
    for key, names in results.items():
        truth = set(judgments[key])
        if len(set(names)) != len(names):
            raise ValueError("duplicate document")
        labels = [name in truth for name in names]
        counts[0].append(sum(labels) / len(truth))

        def dcg(items):
            return sum(x / math.log2(i + 2) for i, x in enumerate(items[:10]))

        counts[1].append(dcg(labels) / dcg([1] * len(truth)))
    return {
        "recall10": statistics.fmean(counts[0]),
        "ndcg10": statistics.fmean(counts[1]),
    }


def replay(args, env, exe, mode, queries, judgments):
    env = dict(
        env,
        DOCBERT_LOG="warn,docbert_core::plaid=debug",
        DOCBERT_PLAID_SEARCH={"stream": "exhaustive"}.get(mode, mode),
        DOCBERT_PLAID_CACHE_MIB="0" if mode == "stream" else "512",
    )
    output = {}
    with (
        tempfile.TemporaryFile(mode="w+t") as log,
        subprocess.Popen(
            [exe, "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            encoding="utf8",
            env=env,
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
                    "clientInfo": {"name": "docbert-benchmark", "version": "1"},
                },
            )
            request(server, None, "notifications/initialized", {})
            status = request(
                server, 1, "tools/call", {"name": "status", "arguments": {}}
            )["structuredContent"]
            if status["documents"] != 5183:
                raise ValueError(status)
            seq = 1
            for tool in args.tools:
                keys = sorted(judgments)[: args.count]
                values = []
                samples = {}
                answers = {}
                digest = hashlib.sha256()
                timings = []
                for i, key in enumerate(keys[:5] + keys):
                    seq += 1
                    arguments = {"query": queries[key], "limit": 10}
                    start = time.perf_counter_ns()
                    result = request(
                        server,
                        seq,
                        "tools/call",
                        {"name": tool, "arguments": arguments},
                    )
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    data = result["structuredContent"]
                    hits = data["results"]
                    if (
                        data["query"] != queries[key]
                        or len(hits) != data["resultCount"]
                        or len(hits) > 10
                    ):
                        raise ValueError("bad data")
                    for hit in hits:
                        if (
                            not math.isfinite(hit["score"])
                            or hit["collection"] != "scifact"
                            or not hit["path"].endswith(".md")
                        ):
                            raise ValueError("invalid result")
                    if any(
                        a["score"] < b["score"] for a, b in itertools.pairwise(hits)
                    ):
                        raise ValueError("unsorted hits")
                    encoded = json.dumps(
                        result, sort_keys=True, allow_nan=False
                    ).encode()
                    if i < 5:
                        values.append(elapsed)
                        samples[key] = encoded
                        continue
                    if key in samples and encoded != samples[key]:
                        raise ValueError(
                            f"{tool} repeated query {key} returned different data"
                        )
                    timings.append(elapsed)
                    answers[key] = [hit["path"][:-3] for hit in hits]
                    digest.update(encoded + b"\n")
                if not any(answers.values()):
                    raise ValueError("empty run")
                output[tool] = dict(
                    queries=len(timings),
                    hits=sum(map(len, answers.values())),
                    p50=statistics.median(timings),
                    p95=sorted(timings)[len(timings) * 95 // 100],
                    total_ms=sum(timings),
                    first_ms=values[0],
                    digest=digest.hexdigest(),
                    **evaluate(answers, judgments),
                )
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
                print(logs[-3000:], file=sys.stderr)
    if server.returncode:
        raise RuntimeError(logs[-3000:])
    expected = {
        "auto": "exhaustive search with resident rows",
        "shortlist": "shortlist search",
        "stream": "exhaustive search with streamed rows",
    }[mode]
    if logs.count("PLAID " + expected) != seq - 1:
        raise ValueError(f"expected {seq - 1} {expected} dispatches. {logs[-1500:]}")
    if mode == "auto" and logs.count("PLAID prepared CUDA snapshot") != 1:
        raise ValueError("expected exactly one preparation")
    return output


def paired(args, env, queries, judgments):
    a = args.baseline.resolve() if args.baseline else args.exe
    modes = {"a": args.baseline_mode or args.mode, "b": args.mode}
    exes = {"a": a, "b": args.exe}
    result = {
        "modes": modes,
        "commands": {key: digest(path) for key, path in exes.items()},
        "pairs": [],
        "responses": {},
    }
    for i in range(args.pairs):
        pair = {}
        for side in "ab" if i % 2 == 0 else "ba":
            run = replay(args, env, exes[side], modes[side], queries, judgments)
            pair[side] = {}
            for tool, row in run.items():
                pair[side][tool] = {
                    k: row.pop(k) for k in ("first_ms", "p50", "p95", "total_ms")
                }
                expected = result["responses"].setdefault(tool, row)
                if row != expected:
                    raise ValueError(
                        f"{tool} responses changed in pair {i + 1}{side} at fixed precision: {expected} vs {row}"
                    )
        print(
            i + 1,
            {
                k: {name: round(r["p50"], 3) for name, r in run.items()}
                for k, run in pair.items()
            },
            file=sys.stderr,
            flush=True,
        )
        result["pairs"].append(pair)
    result["summary"] = {}
    for tool in args.tools:
        summary = result["summary"][tool] = {}
        for k in ("first_ms", "p50", "p95", "total_ms"):
            a = [pair["a"][tool][k] for pair in result["pairs"]]
            b = [pair["b"][tool][k] for pair in result["pairs"]]
            ratios = [x / y for x, y in zip(a, b, strict=True)]
            summary[k] = {
                "a": statistics.median(a),
                "b": statistics.median(b),
                "median_speedup": statistics.median(ratios),
                "wins": sum(v > 1 for v in ratios),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "replay"))
    parser.add_argument("exe", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "f32"))
    parser.add_argument(
        "--tools",
        nargs="+",
        default=["semantic_search", "search"],
        choices=("semantic_search", "search"),
    )
    parser.add_argument("--count", type=int, default=300)
    modes = ("auto", "shortlist", "stream")
    parser.add_argument("--mode", choices=modes, default="auto")
    parser.add_argument(
        "--pairs",
        type=int,
        default=0,
        help="alternate baseline and candidate, requiring identical complete output",
    )
    parser.add_argument(
        "--baseline", type=Path, help="binary for A (defaults to the same binary)"
    )
    parser.add_argument(
        "--baseline-mode", choices=modes, help="mode for A (defaults to the same mode)"
    )
    args = parser.parse_args()
    if len(set(args.tools)) != len(args.tools) or not 5 <= args.count <= 300:
        parser.error("use distinct tools and 5 to 300 queries")
    if (
        args.pairs < 0
        or args.pairs % 2
        or ((args.baseline or args.baseline_mode) and not args.pairs)
    ):
        parser.error("use a positive even number of pairs for comparisons")
    if args.action == "prepare" and args.pairs:
        parser.error("pair only replay runs")
    if not args.model.is_dir():
        parser.error("use a local model snapshot")
    args.exe = args.exe.resolve()
    args.directory = args.directory.resolve()
    corpus, queries, judgments = read_archive(args.archive)
    env = dict(
        os.environ,
        DOCBERT_MODEL=str(args.model.resolve()),
        DOCBERT_DATA_DIR=str(args.directory / "data"),
        DOCBERT_EMBEDDING_DTYPE=args.dtype,
        HF_HUB_OFFLINE="1",
    )
    for exe in {args.exe, (args.baseline or args.exe).resolve()}:
        doctor = json.loads(subprocess.check_output([exe, "doctor", "--json"], env=env))
        if doctor["selected_device"] != "cuda" or not doctor["cuda"]["usable"]:
            raise RuntimeError("requires CUDA")
    if args.action == "prepare":
        prepare(args, corpus, env)
    index = args.directory / "data/plaid.idx"
    report = {
        "dataset": SHA256,
        "model": args.model.name,
        "dtype": args.dtype,
        "docs": len(corpus),
        "index": digest(index),
        "device": "cuda",
    }
    if args.action == "replay" and args.pairs:
        report.update(paired(args, env, queries, judgments))
    else:
        report["command"] = digest(args.exe)
        if args.action == "replay":
            report.update(
                mode=args.mode,
                responses=replay(args, env, args.exe, args.mode, queries, judgments),
            )
    if report["index"] != digest(index):
        raise RuntimeError("index changed during replay")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
