"""Run only in the archived tree with the pre-removal benchmark."""

import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, "scripts")
from latency import percentiles_ms

bench = runpy.run_path("scripts/bench-cuda.py")
memory = runpy.run_path("scripts/bench-mcp.py")["server_memory_mib"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("encoder", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("batch", type=int, choices=[16, 32, 64])
parser.add_argument("--pairs", type=int, default=12)
parser.add_argument("--repeats", type=int, default=10)
args = parser.parse_args()
if args.pairs < 2 or args.pairs % 2 or args.repeats < 1:
    parser.error("expected positive repeats and a positive even pair count")
flags = [
    "--model",
    str(args.model),
    "--batch-size",
    str(args.batch),
    "--docs",
    "128",
    "--repeats",
    str(args.repeats),
]
results = {
    "encoder": bench["sha256"](args.encoder),
    "model": args.model.name,
    "pairs": [],
}


def command(arm):
    return flags + (["--parallel-batches"] if arm == "b" else [])


def sample_memory(arm, dump):
    # Sampling the PID with nvidia-smi would perturb the latency comparison.
    # Use separate processes and check the output again.
    samples = []
    cmd = [args.encoder, "--timed-corpus", "--dump", dump, *command(arm)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        while process.poll() is None:
            try:
                samples.append(memory(process.pid))
            except ValueError:
                # The application can be loading or unloading its CUDA context.
                pass
        output = json.load(process.stdout)
    if (
        process.returncode
        or output["parallel_batches"] is not (arm == "b")
        or output["checked_samples"] != args.repeats
        or bench["sha256"](dump) != results["dump_sha256"]
        or len(samples) < 2
    ):
        raise ValueError("memory probe failed")
    dump.unlink()
    return samples


with TemporaryDirectory() as tmp:
    for i in range(args.pairs):
        pair = {}
        for arm in ("ab", "ba")[i % 2]:
            other = arm == "b"
            _, sha, runtime, _, samples = bench["run"](
                args.encoder,
                "documents",
                command(arm),
                Path(tmp) / "dump.bin",
            )
            if runtime.pop("parallel_batches") is not other:
                raise ValueError("wrong worker setting")
            if runtime != results.setdefault(
                "runtime", runtime
            ) or sha != results.setdefault("dump_sha256", sha):
                raise ValueError("different outputs or model")
            pair[arm] = samples
        results["pairs"].append(pair)
        print(
            i + 1,
            {k: percentiles_ms(v) for k, v in pair.items()},
            file=sys.stderr,
            flush=True,
        )
    results["memory_mib"] = [
        {arm: sample_memory(arm, Path(tmp) / "dump.bin") for arm in order}
        for order in ("ab", "ba", "ab", "ba")
    ]
results["latency"] = {
    s: percentiles_ms(t for p in results["pairs"] for t in p[s]) for s in "ab"
}
print(json.dumps(results, indent=2))
