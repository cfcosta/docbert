"""Compare fresh docbert sync runs on bench-mcp.py's prepared BEIR files.

Use the same source directory for both programs. Requires Python lmdb.
Every process gets its own empty data directory. Compare logical LMDB
records as serialized bytes, independent of page placement and txn IDs.
With the pinned default model require both executables to pack all CUDA
pooling inputs. Use the archived runner for historical dense baselines.
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from bench_fixture import check_default, digest
from latency import percentiles_ms
from scifact import DATASETS, read_archive


def tables(path):
    import lmdb

    result = {}
    with lmdb.open(
        str(path), subdir=False, create=False, readonly=True, max_dbs=16
    ) as env:
        with env.begin() as txn:
            names = list(txn.cursor().iternext(values=False))
        for name in names:
            hasher = hashlib.sha256()
            count = 0
            with env.begin(db=env.open_db(name, create=False)) as txn:
                for key, value in txn.cursor():
                    count += 1
                    for part in (key, value):
                        hasher.update(len(part).to_bytes(8, "little"))
                        hasher.update(part)
            result[name.decode()] = {"count": count, "sha256": hasher.hexdigest()}
    return result


def transfer_counts(logs, chunks):
    """Require an actual packed transfer for every indexed chunk."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", logs)
    marker = "CUDA packed pooling inputs"
    rows = [
        tuple(map(int, row))
        for row in re.findall(
            marker + r"\s+documents=(\d+)\s+dense=(\d+)\s+packed=(\d+)", plain
        )
    ]
    if (
        not rows
        or len(rows) != plain.count(marker)
        or sum(n for n, _, _ in rows) != chunks
        or any(not n or not 0 < packed < dense for n, dense, packed in rows)
    ):
        raise ValueError("missing or invalid CUDA packing diagnostics")
    return {
        "submissions": len(rows),
        "dense_bytes": 4 * sum(d for _, d, _ in rows),
        "selected_bytes": 4 * sum(p for _, _, p in rows),
        "flag_bytes": 4 * len(rows),
        "plan_bytes": 8 * chunks,
    }


def document_pairs(logs):
    """Older builds do not report overlap. Keep those separate by binary."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", logs)
    marker = "CUDA document pairs"
    counts = [int(x) for x in re.findall(marker + r"\s+pairs=(\d+)(?=\s|$)", plain)]
    if len(counts) != plain.count(marker) or any(n < 1 for n in counts):
        raise ValueError("invalid CUDA document pair diagnostics")
    return sum(counts)


def run(exe, args):
    with TemporaryDirectory() as tmp:
        data = Path(tmp)
        env = dict(
            os.environ,
            DOCBERT_MODEL=str(args.model.resolve()),
            DOCBERT_EMBEDDING_DTYPE=args.dtype,
            DOCBERT_DATA_DIR=tmp,
            HF_HUB_OFFLINE="1",
        )
        if args.default_model:
            env["DOCBERT_LOG"] = (
                "warn,docbert_core::embedding::cuda=debug,"
                "docbert_core::model_manager=debug"
            )
            del env["DOCBERT_MODEL"]
            env.pop("DOCBERT_EMBEDDING_BATCH_SIZE", None)
        cwd = args.source.parent if args.default_model else None
        subprocess.run(
            [exe, "collection", "add", args.source, "--name", args.dataset],
            cwd=cwd,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        start = time.perf_counter()
        process = subprocess.run(
            [exe, "sync"], cwd=cwd, env=env, check=False, capture_output=True, text=True
        )
        elapsed = time.perf_counter() - start
        logs = process.stdout + process.stderr
        if (
            process.returncode
            or f"device=cuda, dtype={args.dtype}" not in logs
            or "Sync complete" not in logs
            or (args.default_model and "Using document_length 300" not in logs)
        ):
            raise ValueError(f"expected a successful CUDA sync: {logs[-1500:]}")
        report = {
            "config": tables(data / "config.db"),
            "embedding": tables(data / "embeddings.db"),
            "index": digest(data / "plaid.idx"),
        }
        if any(
            report["config"][name]["count"] != DATASETS[args.dataset][1]
            for name in ["document_metadata", "doc_chunks"]
        ):
            raise ValueError("missing documents")
        count = report["embedding"]["embeddings"]["count"]
        if not count or count != report["config"]["chunk_owners"]["count"]:
            raise ValueError("unexpected owner count")
        transfer = transfer_counts(logs, count) if args.default_model else None
        return elapsed, report, transfer, document_pairs(logs)


def main():
    import lmdb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "source", type=Path, help="corpus subdirectory created by bench-mcp.py prepare"
    )
    parser.add_argument("--dataset", choices=DATASETS, default="scifact")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument(
        "--default-model",
        action="store_true",
        help="require the portable index made by bench-mcp.py prepare --default-model",
    )
    parser.add_argument("--dtype", choices=("bf16", "f32"), default="bf16")
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("use an even number of pairs")
    if not args.model.is_dir():
        parser.error("use a local model snapshot")
    args.source = args.source.resolve()
    args.model = args.model.resolve()
    corpus, _, _ = read_archive(args.archive, args.dataset)
    if len(list(args.source.iterdir())) != len(corpus) or any(
        (args.source / f"{key}.md").read_bytes() != text.encode()
        for key, text in corpus.items()
    ):
        parser.error("the source files differ from the pinned corpus")
    exes = {"a": args.baseline.resolve(), "b": args.candidate.resolve()}
    result = {
        "dataset": DATASETS[args.dataset][0],
        "dtype": args.dtype,
        "model": args.model.name,
        "commands": {key: digest(path) for key, path in exes.items()},
        "lmdb_version": lmdb.__version__,
        "pairs": [],
    }
    if args.default_model:
        directory = args.source.parent
        fixture = json.loads((directory / "fixture.json").read_bytes())
        check_default(directory, fixture, args.model)
        if fixture["dataset"] != result["dataset"] or fixture["dtype"] != args.dtype:
            parser.error("fixture dataset or dtype changed")
        result.update(model_id=fixture["model_id"], model_files=fixture["model_files"])
    ratios = []
    for i in range(args.pairs):
        pair = {}
        for key in "ab" if i % 2 == 0 else "ba":
            elapsed, data, transfer, pairs = run(exes[key], args)
            if result.setdefault("document_pairs", {}).setdefault(key, pairs) != pairs:
                raise ValueError("CUDA document pair count changed between runs")
            if (
                transfer is not None
                and result.setdefault("transfer", transfer) != transfer
            ):
                raise ValueError("transfer sizes changed between runs")
            if args.default_model and data["index"] != fixture["index"]:
                raise ValueError("fresh sync differs from the prepared MCP index")
            expected = result.setdefault("outputs", data)
            if expected != data:
                raise ValueError(
                    f"outputs differ for pair {i + 1} {key}: {expected} vs {data}"
                )
            pair[key] = elapsed
            print(i + 1, key, elapsed, file=sys.stderr, flush=True)
        result["pairs"].append(pair)
        ratios.append(pair["a"] / pair["b"])
    summary = {
        f"{side}_seconds": statistics.median(p[side] for p in result["pairs"])
        for side in exes
    }
    result["summary"] = {
        **summary,
        "latency": {
            side: percentiles_ms(p[side] * 1000 for p in result["pairs"])
            for side in exes
        },
        "median_speedup": statistics.median(ratios),
        "wins": sum(r > 1 for r in ratios),
    }
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
