"""Compare both singleton query dumps with the original GTE checkpoint on CPU."""

import argparse
import hashlib
import json
import math
import runpy
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[3] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from bench_fixture import read_report
from scifact import read_archive

oracle = runpy.run_path(str(SCRIPTS / "check-encoder-reference.py"))


def distribution(values):
    ordered = np.sort(values.ravel())
    return {
        "samples": len(ordered),
        "p50": float(np.median(ordered)),
        "p99": float(ordered[math.ceil(0.99 * len(ordered)) - 1]),
        "p100": float(ordered[-1]),
    }


def compare(dataset, keys, reference, eager, graph):
    measured = read_report(HERE / "encoder" / f"{dataset}-replay.json.gz")
    digest = hashlib.sha256(graph).hexdigest()
    if graph != eager or digest != measured["dump_sha256"]:
        raise ValueError("replay, eager and recorded query dumps must match")
    f32 = hashlib.sha256()
    queries = []
    errors = []
    cosine_errors = []
    offset = 0
    for i, (key, n) in enumerate(zip(keys, measured["lengths"], strict=True)):
        size = graph[offset : offset + 4]
        offset += 4
        if int.from_bytes(size, "little") != n or reference[
            f"{i}.lengths"
        ].tolist() != [n]:
            raise ValueError(f"query {key} length")
        original = reference[str(i)]
        if original.shape != (1, n, 128) or original.dtype != np.float32:
            raise ValueError(f"query {key} reference shape or dtype")
        f32.update(size)
        f32.update(original.astype("<f4", copy=False).tobytes())
        a = original[0].astype(np.float64)
        b = (
            np.frombuffer(graph, "<f4", n * 128, offset)
            .reshape(n, 128)
            .astype(np.float64)
        )
        offset += n * 128 * 4
        na, nb = (np.linalg.norm(x, axis=1) for x in (a, b))
        if not all(np.all(np.abs(norm - 1) <= 2e-5) for norm in (na, nb)):
            raise ValueError(f"query {key} non-finite or unnormalized rows")
        errors.append(np.abs(a - b))
        cosine_errors.append(1 - (a * b).sum(axis=1) / (na * nb))
        queries.extend((key, token) for token in range(n))
    if offset != len(graph):
        raise ValueError("trailing query data")
    distances = np.concatenate(cosine_errors)
    key, token = queries[int(distances.argmax())]
    return {
        "queries": len(keys),
        "cuda_bf16_sha256": digest,
        "cpu_f32_sha256": f32.hexdigest(),
        "component_absolute_error": distribution(np.concatenate(errors)),
        "token_cosine_distance": distribution(distances),
        "lowest_cosine": {
            "query": key,
            "token_offset": token,
            "cosine": float(1 - distances.max()),
        },
    }


def singletons(texts, _tokenizer, _config):
    for i, text in enumerate(texts):
        yield {"name": str(i), "query": True, "texts": [text]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "work", type=Path, help="directory with both BEIR ZIPs and query dumps"
    )
    args = parser.parse_args()
    model = read_report(HERE.parents[1] / "release/builds.json")["model"]
    if oracle["fingerprint"](args.snapshot) != model["model_files"]:
        raise ValueError("wrong checkpoint")
    results = {}
    for dataset in ("scifact", "scidocs"):
        _, queries, judgments = read_archive(args.work / f"{dataset}.zip", dataset)
        keys = sorted(judgments)

        make_cases = partial(singletons, [queries[key] for key in keys])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            oracle["generate"](args.snapshot, root, make_cases=make_cases)
            results[dataset] = compare(
                dataset,
                keys,
                load_file(root / "oracle.safetensors"),
                (args.work / f"{dataset}-eager.bin").read_bytes(),
                (args.work / f"{dataset}-graph.bin").read_bytes(),
            )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
