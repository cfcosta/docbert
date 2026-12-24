"""Check the packaged server when a client still exports the retired settings."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from cross import TOOLS, bench, digest, read_archive


def replay(exe, model, work, ds, directory, mode, limit):
    folder = work / directory
    corpus, queries, judgments = read_archive(work / f"{ds}.zip", ds)
    args = SimpleNamespace(
        dataset=ds,
        default_model=True,
        model=model,
        dtype="bf16",
        count=len(judgments),
        tools=TOOLS,
        memory=True,
        pairs=0,
        samples=True,
        exe=exe,
    )
    data = bench["fixture"](args, folder, corpus)
    args.fits = data["layout"]["cache_bound_bytes"] <= 512 << 20
    # Pass the environment straight through to the packaged process.
    # The normal benchmark strips these settings for historical builds.
    env = dict(
        os.environ,
        DOCBERT_PLAID_SEARCH=mode,
        DOCBERT_PLAID_CACHE_MIB=str(limit),
        DOCBERT_CUDA_QUERY_GRAPH="0",
        DOCBERT_DATA_DIR=str(folder / "data"),
    )
    for key in (
        "DOCBERT_MODEL",
        "DOCBERT_EMBEDDING_DTYPE",
        "DOCBERT_EMBEDDING_BATCH_SIZE",
    ):
        env.pop(key, None)
    graph = {}
    output = bench["replay"](args, env, exe, "auto", queries, judgments, graph=graph)
    return {
        "executable": digest(exe),
        "index": data["index"],
        "former_mode": mode,
        "former_mib": limit,
        "former_replay": 0,
        "query_graph": graph,
        "retained_index_bytes": output["semantic_search"]["memory"][
            "retained_index_bytes"
        ],
        "digests": {k: output[k]["digest"] for k in TOOLS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "model", "work"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = {}
    for name, folder, mode, limit in (
        ("scifact", "bf16", "shortlist", 0),
        ("scidocs", "large", "exhaustive", 1536),
    ):
        result[name] = replay(
            args.exe.resolve(),
            args.model.resolve(),
            args.work.resolve(),
            name,
            folder,
            mode,
            limit,
        )
    print(json.dumps(result, indent=2))
