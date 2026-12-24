"""Trace the three F32 hybrid differences using the pre-change build.

Use tie.rs in a copy of the old source tree. Cross the two query encoders
and scorers without rounding an embedding through text. Repeat with query
vectors from the original checkpoint running on CPU.
"""

import argparse
import json
import os
import struct
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from cross import bench, digest, read_archive
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "embedding"))
from reference import oracle, read_report, singletons


def original(model, texts):
    if (
        oracle["fingerprint"](model)
        != read_report(HERE.parent / "embedding/builds.json")["model"]["model_files"]
    ):
        raise ValueError("unexpected checkpoint")
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        oracle["generate"](
            model, folder, make_cases=partial(singletons, texts.values())
        )
        rows = load_file(folder / "oracle.safetensors")
        return {
            key: rows[str(i)].ravel().view("<u4").tolist()
            for i, key in enumerate(texts)
        }


def decode(path):
    # Only decode the winning chunks for these six documents. Evaluate
    # the index formula in double precision, including normalization.
    with path.open("rb") as f:
        magic, version, dim, bits, k, _, n = struct.unpack("<8sIIIIIQ", f.read(36))
        if (magic, version, dim, bits) != (b"PLAIDIDX", 3, 128, 2):
            raise ValueError("unexpected SciDocs fixture")
        centers = np.fromfile(f, "<f4", k * dim).reshape(k, dim).astype(np.float64)
        f.seek(12, 1)
        weights = np.fromfile(f, "<f4", 4).astype(np.float64)
        ids = np.fromfile(f, "<u8", n)
        offsets = np.cumsum(np.r_[0, np.fromfile(f, "<u4", n)].astype(np.int64))
        codes = np.fromfile(f, "<u4", offsets[-1])
        packed = np.fromfile(f, "u1").reshape(offsets[-1], 32)

    def chunk(chunk_id):
        (i,) = np.flatnonzero(ids == chunk_id)
        part = slice(offsets[i], offsets[i + 1])
        buckets = (packed[part, :, None] >> np.arange(0, 8, 2)) & 3
        raw = centers[codes[part]] + weights[buckets.reshape(-1, dim)]
        return raw / np.linalg.norm(raw, axis=1, keepdims=True)

    return chunk


def details(exe, texts, opts):
    request = bench["request"]
    with subprocess.Popen(
        [exe, "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, **opts
    ) as server:
        request(
            server,
            0,
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "docbert-rrf", "version": "1"},
            },
        )
        request(server, None, "notifications/initialized", {})
        seq = 0
        rows = {}
        for key, text in texts.items():
            rows[key] = {}
            for tool in ("semantic_search", "bm25_search", "search"):
                seq += 1
                result = request(
                    server,
                    seq,
                    "tools/call",
                    {"name": tool, "arguments": {"query": text, "limit": 100}},
                )
                hits = result["structuredContent"]["results"]
                rows[key][tool] = {
                    r["path"][:-3]: (i, r["score"]) for i, r in enumerate(hits, 1)
                }
                if len(rows[key][tool]) != 100:
                    raise ValueError("expected 100 distinct documents")
        server.stdin.close()
        if server.wait(timeout=20):
            raise ValueError("server failed")
    return rows


def inspect(args):
    index = args.fixture / "data/plaid.idx"
    chunk = decode(index)
    _, queries, _ = read_archive(args.archive, "scidocs")
    texts = {
        k: queries[k]
        for k in sorted(read_report(args.summary)["search"]["over_tolerance"])
    }
    opts = {
        "cwd": args.fixture,
        "text": True,
        "env": dict(
            os.environ,
            DOCBERT_DATA_DIR=str(args.fixture / "data"),
            DOCBERT_EMBEDDING_DTYPE="f32",
            HF_HUB_OFFLINE="1",
        ),
    }
    for key in ("DOCBERT_MODEL", "DOCBERT_EMBEDDING_BATCH_SIZE"):
        opts["env"].pop(key, None)
    probes = {"cpu": args.cpu_probe, "cuda": args.cuda_probe}
    mcp = {s: details(getattr(args, s), texts, opts) for s in probes}

    def run(device, inputs):
        raw = subprocess.check_output(
            [probes[device]], input=json.dumps(inputs), **opts
        )
        rows = {r["key"]: r for r in map(json.loads, raw.splitlines())}
        if rows.keys() != texts.keys() or any(
            r["device"] != device or len(r["hits"]) != 800 for r in rows.values()
        ):
            raise ValueError("incomplete diagnostic")
        return rows

    trials = {}
    for encoder in (*probes, "original"):
        inputs = original(args.model, texts) if encoder == "original" else texts
        if encoder in probes:
            native = trials[encoder, encoder] = run(encoder, inputs)
            inputs = {key: r["query"] for key, r in native.items()}
        for device in probes:
            if device != encoder:
                trials[encoder, device] = run(device, inputs)
            if any(
                row["query"] != inputs[key]
                for key, row in trials[encoder, device].items()
            ):
                raise ValueError("different query bits")

    output = {
        "index": digest(index),
        "packages": {k: digest(getattr(args, k)) for k in probes},
        "cases": {},
    }
    for key in texts:
        cpu, gpu = (mcp[d][key] for d in probes)
        lexical = cpu["bm25_search"]
        if lexical != gpu["bm25_search"]:
            raise ValueError("BM25 differed")
        docs = [
            d
            for d, (rank, _) in cpu["semantic_search"].items()
            if rank != gpu["semantic_search"][d][0]
        ]
        if len(docs) != 2:
            raise ValueError("expected a single swapped pair in the top 100")
        record = output["cases"][key] = {
            "documents": docs,
            "bm25_ranks": [lexical.get(d, (None,))[0] for d in docs],
            "semantic": {},
            "hybrid": {},
            "scores": {},
        }
        for scorer in probes:
            hits = mcp[scorer][key]
            record["semantic"][scorer] = [hits["semantic_search"][d][0] for d in docs]
            record["hybrid"][scorer] = [hits["search"][d] for d in docs]
        for (encoder, scorer), rows in trials.items():
            best = {}
            for chunk_id, bits, owners in rows[key]["hits"]:
                for owner in owners:
                    best.setdefault(
                        owner,
                        (chunk_id, struct.unpack("<f", struct.pack("<I", bits))[0]),
                    )
            semantic = mcp[scorer][key]["semantic_search"]
            if encoder == scorer and any(
                best[d][1] != score for d, (_, score) in semantic.items()
            ):
                raise ValueError("probe disagrees with MCP")
            ids = [best[d][0] for d in docs]
            if record.setdefault("chunks", ids) != ids:
                raise ValueError("different winning chunks")
            values = record["scores"].setdefault(encoder, {})
            values[scorer] = [best[d][1] for d in docs]
            if scorer == "cpu":
                q = (
                    np.asarray(rows[key]["query"], dtype="<u4")
                    .view("<f4")
                    .reshape(-1, 128)
                    .astype(np.float64)
                )
                values["f64"] = [float((q @ chunk(i).T).max(axis=1).sum()) for i in ids]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "cpu",
        "cuda",
        "cpu_probe",
        "cuda_probe",
        "model",
        "archive",
        "fixture",
        "summary",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    for name, path in vars(args).items():
        setattr(args, name, path.resolve())
    print(json.dumps(inspect(args), indent=2, allow_nan=False))
