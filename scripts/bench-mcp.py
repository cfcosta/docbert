"""Exercise an isolated BEIR data directory through DocBERT's stdio tools.

Run prepare once with a fresh directory and an offline model snapshot.
Reuse the same files and model for all subsequent runs.
Use cpu-policy with a CPU-only executable and a small F32 CUDA fixture
to compare automatic dispatch and a forced shortlist without timing claims.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

from bench_fixture import DEFAULT_MODEL, DEFAULT_REVISION, digest, model_files
from latency import percentiles_ms
from scifact import DATASETS, read_archive


def index_layout(path):
    """Measure the v3 shape independently of diagnostic logging."""
    size = path.stat().st_size
    with path.open("rb") as file:
        magic, version, dim, bits, k, _, n = struct.unpack("<8sIIIIIQ", file.read(36))
        if (magic, version) != (b"PLAIDIDX", 3) or bits not in (1, 2, 4, 8):
            raise ValueError("expected a DocBERT v3 index")
        file.seek(4 * (k * dim + (2 << bits) - 1) + n * 8, 1)
        if not n or not k or not dim or file.tell() + n * 4 > size:
            raise ValueError("invalid index dimensions")
        counts = struct.unpack(f"<{n}I", file.read(n * 4))
        rows = sum(counts)
        if not all(counts) or file.tell() + rows * (4 + (dim * bits + 7) // 8) != size:
            raise ValueError("invalid token counts or file length")
    return {
        "chunks": n,
        "tokens": rows,
        "dim": dim,
        "bits": bits,
        "centers": k,
        "file_bytes": size,
        "cache_bound_bytes": rows * dim * 4 + 8 * n,
    }


def fixture(args, directory, corpus, *, preparing=False):
    root = directory / args.dataset
    if len(list(root.iterdir())) != len(corpus) or any(
        (root / f"{key}.md").read_bytes() != text.encode()
        for key, text in corpus.items()
    ):
        raise ValueError("the input files differ from the pinned archive")
    index = directory / "data/plaid.idx"
    data = {
        "dataset": DATASETS[args.dataset][0],
        "collection": args.dataset,
        "docs": len(corpus),
        "dtype": args.dtype,
        "model": args.model.name,
        "model_files": model_files(args.model),
        "device": "cuda",
        "index": digest(index),
        "layout": index_layout(index),
    }
    if args.default_model:
        # The literal model ID is part of every chunk key. A symlink
        # lets the unmodified default name resolve offline on any host.
        if not (directory / DEFAULT_MODEL).samefile(args.model):
            raise ValueError("the default model alias changed")
        data["model_id"] = DEFAULT_MODEL
    manifest = directory / "fixture.json"
    if preparing:
        data["prepared_by"] = digest(args.exe)
        manifest.write_text(json.dumps(data, indent=2))
    else:
        expected = json.loads(manifest.read_text())
        data["prepared_by"] = expected["prepared_by"]
        if data != expected:
            raise ValueError("fixture changed or does not match this model and dtype")
    return data


def prepare(args, corpus, env):
    args.directory.mkdir(parents=True, exist_ok=False)
    if args.default_model:
        alias = args.directory / DEFAULT_MODEL
        alias.parent.mkdir()
        alias.symlink_to(args.model, target_is_directory=True)
    root = args.directory / args.dataset
    root.mkdir()
    for key, text in corpus.items():
        if not re.fullmatch("[a-f0-9]+", key):
            raise ValueError("unexpected corpus id")
        (root / f"{key}.md").write_text(text, encoding="utf8")
    subprocess.run(
        [args.exe, "collection", "add", root, "--name", args.dataset],
        cwd=args.directory,
        env=env,
        check=True,
        stdout=sys.stderr,
    )
    sync = subprocess.run(
        [args.exe, "sync"],
        cwd=args.directory,
        env=env,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(sync.stdout, file=sys.stderr)
    if (
        sync.returncode
        or f"device=cuda, dtype={args.dtype}" not in sync.stdout
        or "Sync complete" not in sync.stdout
        or (args.default_model and "Using document_length 300" not in sync.stdout)
    ):
        raise ValueError("expected a successful CUDA sync at the requested precision")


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


def server_memory_mib(pid):
    """Read this server's allocation, excluding other jobs on the GPU."""
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    values = []
    for row in rows.splitlines():
        if row.strip():
            owner, value = row.split(",")
            if owner.strip() == str(pid):
                values.append(int(value))
    if len(values) != 1 or values[0] <= 0:
        raise ValueError("expected a single GPU allocation for the MCP server")
    return values[0]


def snapshot_bytes(logs, count, budget_mib=512):
    plain = re.sub(r"\x1b\[[0-9;]*m", "", logs)
    sizes = re.findall(r"PLAID prepared CUDA snapshot\s+bytes=(\d+)", plain)
    if len(sizes) != count or any(not 0 < int(s) <= budget_mib << 20 for s in sizes):
        raise ValueError("missing or over-budget CUDA snapshot size")
    return int(sizes[0]) if sizes else 0


def graph_dispatch(logs, requests, enabled):
    launches = logs.count("CUDA query graph replay")
    bypasses = logs.count("CUDA query graph bypass")
    if enabled:
        if (
            logs.count("CUDA query graph enabled") != 1
            or not launches
            or launches + bypasses != requests
            or "CUDA query graph disabled" in logs
        ):
            raise ValueError(f"missing CUDA query graph dispatches. {logs[-1500:]}")
    elif launches or bypasses or "CUDA query graph enabled" in logs:
        raise ValueError("unexpected CUDA query graph activity")
    return {"launches": launches, "bypasses": bypasses}


def replay(args, env, exe, mode, queries, judgments, *, capture=None, graph=None):
    env = dict(
        env,
        DOCBERT_LOG="warn,docbert_core::plaid=debug,docbert_core::model_manager=debug",
        DOCBERT_PLAID_SEARCH={"stream": "exhaustive"}.get(mode, mode),
        DOCBERT_PLAID_CACHE_MIB="0" if mode == "stream" else "512",
    )
    # The original revision predates the policy and dispatch diagnostics.
    # Only the baseline can use it. A same-index replay still checks
    # every response against the candidate's forced shortlist.
    if mode in ("auto", "original"):
        del env["DOCBERT_PLAID_SEARCH"]
        del env["DOCBERT_PLAID_CACHE_MIB"]
    if mode == "auto" and args.cache_mib is not None:
        env["DOCBERT_PLAID_CACHE_MIB"] = str(args.cache_mib)
    if mode == "original":
        help_text = subprocess.check_output(
            [exe, "rebuild", "--help"], env=env, text=True
        )
        if "--refresh-embeddings" in help_text:
            raise ValueError("expected the pre-audit revision")
    output = {}
    with (
        tempfile.TemporaryFile(mode="w+t") as log,
        subprocess.Popen(
            [exe, "mcp"],
            cwd=Path(env["DOCBERT_DATA_DIR"]).parent,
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
            if status["documents"] != DATASETS[args.dataset][1] or (
                args.default_model and status["model"] != DEFAULT_MODEL
            ):
                raise ValueError(status)
            seq = 1
            for tool in args.tools:
                keys = sorted(judgments)[: args.count]
                values = []
                samples = {}
                answers = {}
                digest = hashlib.sha256()
                timings = []
                memory = {}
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
                    elapsed_ns = time.perf_counter_ns() - start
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
                            or hit["collection"] != args.dataset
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
                        values.append(elapsed_ns)
                        samples[key] = encoded
                        if i == 4 and args.memory:
                            memory["after_warmup_mib"] = server_memory_mib(server.pid)
                        continue
                    if key in samples and encoded != samples[key]:
                        raise ValueError(
                            f"{tool} repeated query {key} returned different data"
                        )
                    timings.append(elapsed_ns)
                    answers[key] = [hit["path"][:-3] for hit in hits]
                    digest.update(encoded + b"\n")
                    if capture is not None:
                        capture.setdefault(tool, {})[key] = result
                if not any(answers.values()):
                    raise ValueError("empty run")
                output[tool] = dict(
                    queries=len(timings),
                    hits=sum(map(len, answers.values())),
                    p50=statistics.median(timings) / 1e6,
                    p95=sorted(timings)[len(timings) * 95 // 100] / 1e6,
                    total_ms=sum(timings) / 1e6,
                    first_ms=values[0] / 1e6,
                    digest=digest.hexdigest(),
                    **evaluate(answers, judgments),
                )
                if not args.pairs:
                    output[tool]["latency"] = percentiles_ms(timings, ns=True)
                if args.samples or args.pairs:
                    # Timing order follows the sorted query IDs, even after
                    # reformatting the report with a key-sorting JSON tool.
                    output[tool]["elapsed_ns"] = timings
                if args.samples:
                    output[tool]["ranked"] = answers
                if args.memory:
                    memory["after_replay_mib"] = server_memory_mib(server.pid)
                    output[tool]["memory"] = memory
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
    dispatch = graph_dispatch(logs, seq - 1, env.get("DOCBERT_CUDA_QUERY_GRAPH") == "1")
    if graph is not None:
        graph.update(dispatch)
    if mode == "original":
        if "PLAID exhaustive search" in logs or "PLAID shortlist search" in logs:
            raise ValueError("the original executable predates policy dispatch")
        return output
    expected = {
        "auto": "exhaustive search with resident rows"
        if args.fits
        else "shortlist search",
        "shortlist": "shortlist search",
        "stream": "exhaustive search with streamed rows",
    }[mode]
    if logs.count("PLAID " + expected) != seq - 1:
        raise ValueError(f"expected {seq - 1} {expected} dispatches. {logs[-1500:]}")
    preparations = int(mode == "auto" and args.fits)
    if logs.count("PLAID prepared CUDA snapshot") != preparations:
        raise ValueError(f"expected {preparations} snapshot preparations")
    if args.memory:
        budget = 512 if args.cache_mib is None else args.cache_mib
        size = snapshot_bytes(logs, preparations, budget)
        for row in output.values():
            row["memory"]["retained_index_bytes"] = size
    return output


def paired(args, env, queries, judgments):
    pools = {tool: {"a": [], "b": []} for tool in args.tools}
    a = args.baseline.resolve() if args.baseline else args.exe
    modes = {"a": args.baseline_mode or args.mode, "b": args.mode}
    exes = {"a": a, "b": args.exe}
    historical = args.action == "release"
    if historical:
        modes["a"] = "original"
    result = {
        "modes": modes,
        "commands": {key: digest(path) for key, path in exes.items()},
        "pairs": [],
        "responses": {},
    }
    if args.query_graph:
        result["query_graph"] = {}
    for i in range(args.pairs):
        pair = {}
        for side in "ab" if i % 2 == 0 else "ba":
            side_env = env
            expected_rows = result["responses"]
            if historical:
                # Independent indexes and a changed ranking policy. Require
                # repeatability within each build. Never report an equal-output
                # speedup for this comparison.
                expected_rows = expected_rows.setdefault(side, {})
                if side == "a":
                    side_env = dict(
                        env, DOCBERT_DATA_DIR=str(args.baseline_directory / "data")
                    )
            graph = None
            if args.query_graph:
                graph = {}
                side_env = dict(
                    side_env, DOCBERT_CUDA_QUERY_GRAPH="1" if side == "b" else "0"
                )
            run = replay(
                args, side_env, exes[side], modes[side], queries, judgments, graph=graph
            )
            if (
                graph is not None
                and result["query_graph"].setdefault(side, graph) != graph
            ):
                raise ValueError("graph coverage changed between processes")
            pair[side] = {}
            for tool, row in run.items():
                pair[side][tool] = {
                    k: row.pop(k) for k in ("first_ms", "p50", "p95", "total_ms")
                }
                timings = row.pop("elapsed_ns")
                pools[tool][side].extend(timings)
                if args.samples:
                    pair[side][tool]["elapsed_ns"] = timings
                expected = expected_rows.setdefault(tool, row)
                if row != expected:
                    raise ValueError(
                        f"{tool} responses changed in pair {i + 1}{side} at fixed precision: "
                        f"{expected['digest']} vs {row['digest']}"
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
        summary["latency"] = {
            side: percentiles_ms(pools[tool][side], ns=True) for side in "ab"
        }
        for k in ("first_ms", "p50", "p95", "total_ms"):
            a = [pair["a"][tool][k] for pair in result["pairs"]]
            b = [pair["b"][tool][k] for pair in result["pairs"]]
            if historical:
                summary[k] = {"a": statistics.median(a), "b": statistics.median(b)}
                continue
            ratios = [x / y for x, y in zip(a, b, strict=True)]
            summary[k] = {
                "a": statistics.median(a),
                "b": statistics.median(b),
                "median_speedup": statistics.median(ratios),
                "wins": sum(v > 1 for v in ratios),
            }
    return result


def device_errors(cpu, cuda):
    """Compare two sets of complete responses, allowing only F32 score drift."""

    def separate_scores(result):
        metadata = deepcopy(result)
        content = metadata["content"][0]
        lines = content["text"].split("\n")
        rows = metadata["structuredContent"]["results"]
        expected = [f"{r['docId']} {r['score']:.3f} {r['file']}" for r in rows]
        if lines[1:] != expected:
            raise ValueError("summary disagrees with the structured scores")
        content["text"] = lines[0]
        scores = [r.pop("score") for r in rows]
        return metadata, scores

    if not cpu or cpu.keys() != cuda.keys():
        raise ValueError("different or empty query sets")
    errors = []
    changed_text = 0
    for key, left in cpu.items():
        right = cuda[key]
        a, x = separate_scores(left)
        b, y = separate_scores(right)
        if a != b:
            raise ValueError(f"different rankings or metadata for {key}")
        changed_text += left["content"] != right["content"]
        errors.extend(abs(u - v) for u, v in zip(x, y, strict=True))
    if not errors or any(not math.isfinite(e) or e > 1e-4 for e in errors):
        raise ValueError("missing or out-of-tolerance scores")
    return {
        "matching_rankings_and_metadata": len(cpu),
        "changed_summaries": changed_text,
        "scores": len(errors),
        "changed_scores": len(errors) - errors.count(0),
        "max_abs": max(errors),
        "mean_abs": statistics.fmean(errors),
    }


def cpu_policy(args, env, queries, judgments, data):
    """The same small index that qualifies on CUDA must still shortlist on CPU."""
    if not 0 < data["layout"]["cache_bound_bytes"] <= 512 << 20:
        raise ValueError("expected an index that fits the default CUDA budget")
    args.fits = False
    result = {
        "index": data["index"],
        "executable": digest(args.exe),
        "device": "cpu",
        "prepared_device": data["device"],
        "dtype": data["dtype"],
        "mode": "auto",
        "checked_against": "shortlist",
        "queries": args.count,
    }
    cpu = {} if args.compare_cuda else None
    for mode in ("auto", "shortlist"):
        run = replay(
            args,
            env,
            args.exe,
            mode,
            queries,
            judgments,
            capture=cpu if mode == "shortlist" else None,
        )
        for tool in args.tools:
            summary = {
                k: run[tool][k]
                for k in ("queries", "hits", "digest", "recall10", "ndcg10")
            }
            if result.setdefault(tool, summary) != summary:
                raise ValueError(
                    f"{tool} CPU responses differ between auto and shortlist"
                )
    if args.compare_cuda:
        exe = args.compare_cuda.resolve()
        doctor = json.loads(subprocess.check_output([exe, "doctor", "--json"], env=env))
        if doctor["selected_device"] != "cuda" or not doctor["cuda"]["usable"]:
            raise RuntimeError("comparison requires CUDA")
        cuda = {}
        run = replay(args, env, exe, "shortlist", queries, judgments, capture=cuda)
        result["cuda_shortlist"] = {"executable": digest(exe)}
        for tool in args.tools:
            result["cuda_shortlist"][tool] = {
                "digest": run[tool]["digest"],
                **device_errors(cpu[tool], cuda[tool]),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "replay", "release", "cpu-policy")
    )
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
    parser.add_argument("--dataset", choices=DATASETS, default="scifact")
    parser.add_argument(
        "--compare-cuda",
        type=Path,
        help="also check the CPU shortlist against this CUDA binary in cpu-policy",
    )
    parser.add_argument(
        "--query-graph",
        action="store_true",
        help="require BF16 CUDA query replay in the candidate (B) or single process",
    )
    parser.add_argument(
        "--default-model",
        action="store_true",
        help="use the built-in GTE model ID with the pinned local snapshot",
    )
    parser.add_argument(
        "--samples",
        action="store_true",
        help="include ranked document IDs and individual warm timings in sorted query ID order",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="sample process VRAM with nvidia-smi during a separate unpaired replay",
    )
    parser.add_argument(
        "--cache-mib",
        type=int,
        help="override the automatic CUDA cache budget in this replay only",
    )
    parser.add_argument(
        "--count", type=int, help="number of judged queries (default all)"
    )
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
        "--baseline-mode",
        choices=(*modes, "original"),
        help="mode for A. Use original with --mode shortlist on the pre-audit index",
    )
    parser.add_argument(
        "--baseline-directory",
        type=Path,
        help="separate pre-audit fixture for the release action only",
    )
    args = parser.parse_args()
    if args.query_graph and (args.action != "replay" or args.dtype != "bf16"):
        parser.error("--query-graph requires a BF16 replay")
    if args.cache_mib is not None and (
        args.action != "replay" or args.mode != "auto" or args.cache_mib < 0
    ):
        parser.error("--cache-mib needs a nonnegative budget and an auto replay")
    if args.memory and (args.action != "replay" or args.pairs):
        parser.error("--memory requires a separate replay without --pairs")
    original = args.baseline_mode == "original"
    if original and (
        args.action != "replay" or not args.baseline or args.mode != "shortlist"
    ):
        parser.error("original requires replay with --baseline and --mode shortlist")
    if args.action == "release":
        if (
            not args.baseline
            or not args.baseline_directory
            or args.baseline_mode
            or not args.pairs
        ):
            parser.error(
                "release requires --baseline, --baseline-directory and --pairs, with no --baseline-mode"
            )
        args.baseline_directory = args.baseline_directory.resolve()
        if args.directory.resolve() == args.baseline_directory:
            parser.error("release needs separate data directories")
    elif args.baseline_directory:
        parser.error("use --baseline-directory only with release")
    total = DATASETS[args.dataset][2]
    if args.count is None:
        args.count = total
    if len(set(args.tools)) != len(args.tools) or not 5 <= args.count <= total:
        parser.error(f"use distinct tools and 5 to {total} queries")
    if (
        args.pairs < 0
        or args.pairs % 2
        or ((args.baseline or args.baseline_mode) and not args.pairs)
    ):
        parser.error("use a positive even number of pairs for comparisons")
    if args.action == "prepare" and (args.pairs or args.samples):
        parser.error("collect samples and pairs during replay or release")
    cpu = args.action == "cpu-policy"
    if args.compare_cuda and not cpu:
        parser.error("use --compare-cuda only with cpu-policy")
    if cpu and (
        args.pairs or args.samples or args.dtype != "f32" or args.mode != "auto"
    ):
        parser.error(
            "cpu-policy needs --dtype f32 without pairs, samples or mode overrides"
        )
    if not args.model.is_dir():
        parser.error("use a local model snapshot")
    args.model = args.model.resolve()
    if args.default_model and args.model.name != DEFAULT_REVISION:
        parser.error(f"--default-model requires snapshot {DEFAULT_REVISION}")
    args.exe = args.exe.resolve()
    args.directory = args.directory.resolve()
    corpus, queries, judgments = read_archive(args.archive, args.dataset)
    env = dict(
        os.environ,
        DOCBERT_MODEL=str(args.model.resolve()),
        DOCBERT_DATA_DIR=str(args.directory / "data"),
        DOCBERT_EMBEDDING_DTYPE=args.dtype,
        DOCBERT_CUDA_QUERY_GRAPH="1" if args.query_graph else "0",
        HF_HUB_OFFLINE="1",
    )
    if args.default_model:
        del env["DOCBERT_MODEL"]
        env.pop("DOCBERT_EMBEDDING_BATCH_SIZE", None)
    for exe in {args.exe, (args.baseline or args.exe).resolve()}:
        doctor = json.loads(subprocess.check_output([exe, "doctor", "--json"], env=env))
        if cpu:
            if doctor["selected_device"] != "cpu" or doctor["cuda"]["compiled"]:
                raise RuntimeError("requires a CPU-only executable")
        elif doctor["selected_device"] != "cuda" or not doctor["cuda"]["usable"]:
            raise RuntimeError("requires CUDA")
    if args.action == "prepare":
        prepare(args, corpus, env)
    report = fixture(args, args.directory, corpus, preparing=args.action == "prepare")
    if original and report["prepared_by"] != digest(args.baseline):
        raise ValueError("use the index prepared by the original executable")
    if args.cache_mib is not None:
        report["auto_cache_mib"] = args.cache_mib
    args.fits = (
        report["layout"]["cache_bound_bytes"] <= report.get("auto_cache_mib", 512) << 20
    )
    checks = [(args.directory, report)]
    if args.action == "release":
        baseline = fixture(args, args.baseline_directory, corpus)
        if baseline["prepared_by"] != digest(args.baseline) or report[
            "prepared_by"
        ] != digest(args.exe):
            raise ValueError(
                "each release fixture must be prepared by the corresponding executable"
            )
        report["baseline"] = baseline
        checks.append((args.baseline_directory, baseline))
        report["comparison"] = (
            "different indexes and ranking policies, stable responses within each arm"
        )
    if cpu:
        report = cpu_policy(args, env, queries, judgments, report)
    elif args.pairs:
        report.update(paired(args, env, queries, judgments))
    else:
        report["command"] = digest(args.exe)
        if args.action == "replay":
            report.update(
                mode=args.mode,
                responses=replay(
                    args,
                    env,
                    args.exe,
                    args.mode,
                    queries,
                    judgments,
                    graph=report.setdefault("query_graph", {})
                    if args.query_graph
                    else None,
                ),
            )
    for directory, data in checks:
        if data["index"] != digest(directory / "data/plaid.idx"):
            raise RuntimeError("index changed during replay")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
