"""Test the low-memory branches with a threshold-only build in a separate tree."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from cross import SCRIPTS, TOOLS, bench, digest, read_archive, read_report

request = bench["request"]
sync = runpy.run_path(str(SCRIPTS / "bench-sync.py"))


def responses(exe, root, dataset, queries, keys):
    env = dict(
        os.environ,
        DOCBERT_DATA_DIR=str(root / "data"),
        DOCBERT_LOG="warn,docbert_core::plaid=debug,docbert_core::model_manager=debug",
        HF_HUB_OFFLINE="1",
    )
    for key in (
        "DOCBERT_MODEL",
        "DOCBERT_EMBEDDING_DTYPE",
        "DOCBERT_EMBEDDING_BATCH_SIZE",
    ):
        env.pop(key, None)
    hashes = {}
    with (
        tempfile.TemporaryFile(mode="w+t") as log,
        subprocess.Popen(
            [exe, "mcp"],
            cwd=root,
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
                    "clientInfo": {"name": "docbert-headroom-test", "version": "1"},
                },
            )
            request(server, None, "notifications/initialized", {})
            seq = 0
            for tool in TOOLS:
                sha = hashlib.sha256()
                for i, key in enumerate(keys[:5] + keys):
                    seq += 1
                    response = request(
                        server,
                        seq,
                        "tools/call",
                        {
                            "name": tool,
                            "arguments": {"query": queries[key], "limit": 10},
                        },
                    )
                    if i >= 5:
                        sha.update(
                            json.dumps(
                                response, sort_keys=True, allow_nan=False
                            ).encode()
                            + b"\n"
                        )
                hashes[tool] = sha.hexdigest()
        finally:
            server.stdin.close()
            server.wait(timeout=20)
            log.seek(0)
            logs = log.read()
    counts = {
        "low_memory": logs.count("low CUDA memory before query graph capture"),
        "bypasses": logs.count("CUDA query graph bypass"),
        "launches": logs.count("CUDA query graph replay"),
        "preparations": logs.count("PLAID prepared CUDA snapshot"),
        "streamed": logs.count("PLAID exhaustive search with streamed rows"),
        "shortlist": logs.count("PLAID shortlist search"),
    }
    if server.returncode or counts != {
        "low_memory": 1,
        "bypasses": seq,
        "launches": 0,
        "preparations": 0,
        "streamed": seq if dataset == "scifact" else 0,
        "shortlist": seq if dataset == "scidocs" else 0,
    }:
        raise ValueError(f"unexpected dispatch: {counts}, {logs[-800:]}")
    return {"calls": seq, "digests": hashes, **counts}


def check(exe, model, work, results):
    report = {
        "executable": digest(exe),
        "patch": digest(Path(__file__).with_suffix(".patch")),
    }
    for dataset, folder in (("scifact", "bf16"), ("scidocs", "large")):
        root = work / folder
        corpus, queries, judged = read_archive(work / f"{dataset}.zip", dataset)
        args = SimpleNamespace(
            dataset=dataset,
            model=model,
            dtype="bf16",
            source=root / dataset,
            default_model=True,
        )
        fixture = bench["fixture"](args, root, corpus)
        normal = read_report(results / f"mcp/{dataset}-memory.json.gz")
        data = responses(exe, root, dataset, queries, sorted(judged))
        if fixture["index"] != normal["index"] or data["digests"] != {
            t: normal["responses"][t]["digest"] for t in TOOLS
        }:
            raise ValueError("response changed")
        report[dataset] = {"index": fixture["index"], **data}
        if dataset == "scifact":
            _, tables, transfer, pairs = sync["run"](exe, args)
            baseline = read_report(results / "documents/scifact-sync.json.gz")
            if (
                tables != baseline["outputs"]
                or transfer != baseline["transfer"]
                or pairs != 0
            ):
                raise ValueError("document pair ran or sync changed")
            report["sync"] = {
                "outputs": tables,
                "transfer": transfer,
                "document_pairs": pairs,
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "model", "work", "results"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            check(
                args.exe.resolve(),
                args.model.resolve(),
                args.work.resolve(),
                args.results.resolve(),
            ),
            indent=2,
        )
    )
