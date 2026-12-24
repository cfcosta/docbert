"""Compare the same valid F32 components across three document batch sizes."""

import argparse
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from bench_fixture import digest
from latency import error_summary


def load(path):
    raw = path.read_bytes()
    docs, width, dim = struct.unpack_from("<QQQ", raw)
    if (docs, width, dim) != (128, 241, 128):
        raise ValueError("different generated document dimensions")
    lengths = struct.unpack_from(f"<{docs}I", raw, 24)
    if sum(lengths) != 17205 or not all(0 < n <= width for n in lengths):
        raise ValueError("different document lengths")
    data = memoryview(raw)[24 + docs * 4 :]
    stride = dim * 4
    if len(data) != docs * width * stride:
        raise ValueError("unexpected dump size")
    rows = []
    for i, n in enumerate(lengths):
        start = i * width * stride
        end = start + n * stride
        if any(data[end : start + width * stride]):
            raise ValueError("expected zero padding")
        rows.append(data[start:end])
    return rows


def compare(reference, candidate):
    changed_docs = changed_rows = changed_values = 0
    errors = Counter()
    for a, b in zip(reference, candidate, strict=True):
        if len(a) != len(b):
            raise ValueError("the same document has different lengths")
        if a == b:
            errors[0.0] += len(a) // 4
            continue
        changed_docs += 1
        for start in range(0, len(a), 512):
            x, y = a[start : start + 512], b[start : start + 512]
            if x == y:
                errors[0.0] += 128
                continue
            changed_rows += 1
            for i in range(0, 512, 4):
                changed_values += x[i : i + 4] != y[i : i + 4]
                delta = abs(
                    struct.unpack_from("<f", x, i)[0]
                    - struct.unpack_from("<f", y, i)[0]
                )
                if not math.isfinite(delta):
                    raise ValueError("nonfinite difference")
                errors[delta] += 1
    summary = error_summary(errors)
    del summary["frequencies"]
    return {
        "changed_documents": changed_docs,
        "changed_tokens": changed_rows,
        "changed_components": changed_values,
        "absolute_errors": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dumps", type=Path, help="directory with 16.bin, 32.bin and 64.bin"
    )
    args = parser.parse_args()
    paths = {n: args.dumps / f"{n}.bin" for n in (16, 32, 64)}
    base = load(paths[64])
    report = {
        "dumps": {n: digest(path) for n, path in paths.items()},
        "compared_to_64": {n: compare(base, load(paths[n])) for n in (16, 32)},
    }
    print(json.dumps(report, indent=2, allow_nan=False))
