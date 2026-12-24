"""Verify the automatic build against the previous release and emit latency.csv."""

import argparse
import csv
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "embedding"
sys.path.insert(0, str(PREVIOUS))
from cross import digest
from cross import summarize as cross_summary
from report import (
    check_mcp,
    check_pairs,
    check_score_errors,
    documents,
    index_samples,
    percentiles_ms,
    query_summary,
    read_archive,
    read_report,
    require,
    shapes,
    sync_samples,
)

TOOLS = ("semantic_search", "search")
QUANTILES = ("p50", "p99", "p100")


def same_replies(actual, expected):
    require(actual.keys() == expected.keys() == set(TOOLS), "missing search tool")
    for tool in TOOLS:
        for key in ("ranked", "digest", "recall10", "ndcg10", "queries", "hits"):
            require(actual[tool][key] == expected[tool][key], f"{tool} changed {key}")


def margins(probe, cross, changed, index):
    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    require(
        probe["index"] == index
        and probe["packages"] == cross["packages"]
        and probe["cases"].keys() == changed.keys(),
        "F32 probe inputs",
    )
    for key, case in probe["cases"].items():
        ranks = case["semantic"]
        a, b = ranks["cpu"]
        require(
            10 < a < b == a + 1 <= 100 and ranks["cuda"] == [b, a], "semantic rank flip"
        )
        expected = cross["search"]["rows"][key]
        docs = case["documents"]
        require(
            set(changed[key]) <= set(docs) and len(set(docs)) == 2, "affected documents"
        )
        require(set(case["scores"]) == {"cpu", "cuda", "original"}, "missing encoder")
        for samples in case["scores"].values():
            x, y = samples["f64"]
            require(x < y, "double-precision order changed")
            for device in ("cpu", "cuda"):
                for x, y in zip(samples[device], samples["f64"], strict=True):
                    require(abs(x - y) < 1e-4, "large score difference in top 100")
        for i, device in enumerate(("cpu", "cuda")):
            scores = case["scores"][device][device]
            require(scores[i] >= scores[1 - i], "unsorted semantic scores")
            # Rankings change the denominator even for a very small
            # score gap. Recreate the two reciprocal ranks in F32.
            for doc, rank, lexical, (position, score) in zip(
                docs,
                ranks[device],
                case["bm25_ranks"],
                case["hybrid"][device],
                strict=True,
            ):
                bm25 = f32(1 / (60 + lexical)) if lexical else 0
                require(f32(bm25 + f32(1 / (60 + rank))) == score, "RRF score")
                if position <= 10:
                    row = next(r for r in expected if r[0] == doc)
                    require(
                        row[i + 2] == score
                        and position == (row[1] if i else expected.index(row) + 1),
                        "observed hybrid rank or score",
                    )


def checks(root, ds, corpus, judgments, builds, launches):
    # The alternate ranking for the score oracle comes from the old build.
    # Never need to override the candidate's scoring or disable its graph.
    alternate = "shortlist" if ds == "scifact" else "stream"
    for case in ("stock", "memory", alternate, "f32-a", "f32-b"):
        name = f"mcp/{ds}-{case}.json.gz"
        data = read_report(root / name)
        check_mcp(data, corpus, judgments)
        arm = "b" if case in ("memory", "f32-b") else "a"
        require(
            data["command"] == builds[arm]["docbert"]
            and data["prepared_by"] == builds["a"]["docbert"]
            and data["mode"] == (case if case == alternate else "auto")
            and data.get("query_graph") == (launches if case == "memory" else None),
            f"{name} server, index builder or dispatch",
        )
        if case == "f32-a":
            reference = data
        elif case == "f32-b":
            require(
                reference["dtype"] == data["dtype"] == "f32"
                and reference["index"] == data["index"]
                and reference["model_files"] == data["model_files"],
                "F32 fixture",
            )
            same_replies(reference["responses"], data["responses"])
            cpu_a, cpu_b = [
                read_report(root / f"checks/{ds}-cpu-{arm}.json") for arm in "ab"
            ]
            for label, cpu in zip("ab", (cpu_a, cpu_b), strict=True):
                require(
                    cpu["executable"] == builds[label]["cpu"]
                    and cpu["index"] == data["index"]
                    and cpu["dtype"] == "f32"
                    and cpu["device"] == "cpu"
                    and cpu["scoring"] == "shortlist"
                    and cpu["queries"] == len(judgments),
                    f"{ds} CPU dispatch",
                )
            for tool in TOOLS:
                require(cpu_a[tool] == cpu_b[tool], f"{ds} CPU {tool} responses")
                if ds == "scifact":
                    original = read_report(PREVIOUS / "checks/cpu-policy.json")
                    require(cpu_a[tool] == original[tool], f"archived CPU {tool}")
            if ds == "scidocs":
                cross = read_report(root / "checks/scidocs-f32.json.gz")
                expected = read_report(root / "checks/scidocs-f32-summary.json")
                require(
                    cross["packages"]
                    == {"cpu": cpu_a["executable"], "cuda": reference["command"]},
                    "different cross-device packages",
                )
                for tool in TOOLS:
                    scores = cross[tool]
                    require(
                        scores["cpu"] == cpu_a[tool]["digest"]
                        and scores["cuda"] == reference["responses"][tool]["digest"]
                        and cross_summary(scores, reference["responses"][tool])
                        == expected[tool],
                        f"{tool} F32 rank or score differences",
                    )
                margins(
                    read_report(root / "checks/scidocs-f32-margins.json"),
                    cross,
                    expected["search"]["over_tolerance"],
                    data["index"],
                )
        else:
            original = read_report(PREVIOUS / name)
            require(data["index"] == original["index"], f"{name} index")
            same_replies(data["responses"], original["responses"])
            if case != alternate:
                for tool in TOOLS:
                    memory = data["responses"][tool]["memory"]
                    prior = original["responses"][tool]["memory"]
                    require(
                        memory["retained_index_bytes"] == prior["retained_index_bytes"]
                        and memory["after_warmup_mib"] > 0
                        and memory["after_replay_mib"] > 0,
                        f"{name} cached rows or process memory",
                    )
            if case == "memory":
                small = ds == "scifact"
                require(
                    read_report(root / "checks/stale.json")[ds]
                    == {
                        "executable": builds["b"]["docbert"],
                        "index": data["index"],
                        "former_mode": "shortlist" if small else "exhaustive",
                        "former_mib": 0 if small else 1536,
                        "former_replay": 0,
                        "query_graph": launches,
                        "retained_index_bytes": data["responses"]["semantic_search"][
                            "memory"
                        ]["retained_index_bytes"],
                        "digests": {k: data["responses"][k]["digest"] for k in TOOLS},
                    },
                    f"{ds} stale environment changed behavior",
                )


def encoder(run, name, ids, pairs):
    require(
        len(run["pairs"]) == pairs
        and run["executables"] == ids
        and query_summary(run) == run["summary"],
        f"{name} encoder build, coverage or timings",
    )
    for side in "ab":
        for stage in ("initial", "warm"):
            yield name, stage, side, run["summary"][stage]["latency"][side]
        yield name, "first", side, run["summary"]["initial"]["first_calls"][side]


def distribution(run, sample, unit=1):
    check_pairs(run["pairs"])
    for side in "ab":
        dist = percentiles_ms(
            t * unit for pair in run["pairs"] for t in sample(pair[side])
        )
        yield side, dist


def mcp_latencies(run, name):
    for tool in TOOLS:
        for side, dist in distribution(
            run, lambda row, key=tool: [row[key]["first_ms"]]
        ):
            yield name, tool + " first", side, dist
            yield name, tool, side, run["summary"][tool]["latency"][side]


def adjacent(root, ds, reference):
    """Check a separate diagnostic with both packages resident at once."""
    memory = read_report(root / f"mcp/{ds}-memory.json.gz")
    cached = memory["responses"]["search"]["memory"]["retained_index_bytes"]
    n = reference["responses"]["search"]["queries"]
    for suffix in ("", "-control"):
        name = f"adjacent/{ds}{suffix}.json.gz"
        run = read_report(root / name)
        check_pairs(run["pairs"])
        commands = reference["commands"].copy()
        if suffix:
            commands["a"] = commands["b"]
        require(
            len(run["pairs"]) == (4 if suffix else 8)
            and run["commands"] == commands
            and run["index"] == reference["index"],
            f"{name} packages or fixture",
        )
        for side in "ab":
            launches = (n + 5) * 2 if side == "b" or suffix else 0
            for pair in run["pairs"]:
                row = pair[side]
                require(
                    row["query_graph"] == {"launches": launches, "bypasses": 0}
                    and row["cached"] == cached,
                    f"{name} replay or cache",
                )
                for tool in TOOLS:
                    require(
                        row["digests"][tool] == reference["responses"][tool]["digest"]
                        and len(row[tool]) == n
                        and all(type(t) is int and t > 0 for t in row[tool]),
                        f"{name} responses or samples",
                    )
            for tool in TOOLS:
                dist = percentiles_ms(
                    (t for pair in run["pairs"] for t in pair[side][tool]), ns=True
                )
                yield name, tool, side, dist


def recordings(root, archives):
    builds = read_report(root / "builds.json")

    def binaries(program):
        return {side: builds[side][program] for side in "ab"}

    previous = read_report(PREVIOUS / "builds.json")
    two_models = builds["two_model_trial"]["docbert"]
    require(
        builds["a"]["docbert"] == previous["nix"]["packed"]["binary_sha256"]
        and len(
            {
                *binaries("docbert").values(),
                two_models,
                builds["history"],
                builds["single"],
                builds["pilot"],
            }
        )
        == 6
        and builds["sources"]["overlap_patch_sha256"] == digest(HERE / "overlap.patch")
        and builds["model"] == previous["model"]
        and all(
            builds["a"][k] != builds["b"][k]
            for k in ("docbert", "cpu", "mcp_scores", "query_replay", "encode_speed")
        ),
        "expected the previous package and a different automatic build",
    )
    require(
        read_report(root / "checks/reference.json")
        == read_report(PREVIOUS / "checks/reference.json"),
        "original F32 model comparison",
    )
    widths = read_report(root / "checks/widths.json")
    require(
        widths["archive"] == builds["archives"]["scifact"]
        and widths["binaries"] == binaries("query_replay"),
        "wrong full-width probe",
    )
    for name, counts in (("wide", (512, 512, 24576)), ("mixed", (600, 301, 20856))):
        batch = widths[name]
        require(
            (batch["queries"], batch["width_48"], batch["tokens"]) == counts
            and batch["launches"] == 2 * batch["queries"]
            and batch["bytes"] == 4 * (batch["queries"] + 128 * batch["tokens"])
            and len(bytes.fromhex(batch["dump_sha256"])) == 32,
            f"{name} query coverage",
        )
    name = "encoder/scifact-prefixes.json.gz"
    run = read_report(root / name)
    require(run["dataset"] == "scifact-prefixes", "paper prefixes")
    yield from encoder(run, name, binaries("query_replay"), 4)

    standby = {"launches": 0, "bypasses": 0}
    for ds in ("scifact", "scidocs"):
        require(builds["archives"][ds] == digest(archives / f"{ds}.zip"), "BEIR digest")
        corpus, _, judgments = read_archive(archives / f"{ds}.zip", ds)
        n = len(judgments)
        launches = {"launches": (n + 5) * 2, "bypasses": 0}
        checks(root, ds, corpus, judgments, builds, launches)
        prior = read_report(PREVIOUS / f"encoder/{ds}-replay.json.gz")
        old_mcp = read_report(PREVIOUS / f"mcp/{ds}-replay.json.gz")
        for suffix in ("", "-control", "-repeat", "-control-repeat"):
            control = suffix.startswith("-control")
            name = f"encoder/{ds}{suffix}.json.gz"
            run = read_report(root / name)
            ids = binaries("query_replay")
            if control:
                ids["a"] = ids["b"]
            require(
                run["dataset"] == ds
                and run["control"] is control
                and run["lengths"] == prior["lengths"]
                and run["dump_sha256"] == prior["dump_sha256"],
                f"{name} encoder outputs, coverage or timings",
            )
            yield from encoder(run, name, ids, 4 if control else 12)

            name = f"mcp/{ds}{suffix}.json.gz"
            run = read_report(root / name)
            check_mcp(run, corpus, judgments)
            ids = binaries("docbert")
            if control:
                ids["a"] = ids["b"]
            require(
                len(run["pairs"]) == (4 if control else 8)
                and run["commands"] == ids
                and run["prepared_by"] == builds["a"]["docbert"]
                and run["query_graph"]
                == {"a": launches if control else standby, "b": launches}
                and run["modes"] == {"a": "auto", "b": "auto"}
                and "auto_cache_mib" not in run,
                f"{name} package, policy or graph coverage",
            )
            for key in (
                "collection",
                "dataset",
                "dtype",
                "model",
                "model_id",
                "model_files",
                "index",
                "device",
                "layout",
                "responses",
            ):
                require(run[key] == old_mcp[key], f"{name} changed {key}")
            yield from mcp_latencies(run, name)

        yield from adjacent(root, ds, read_report(root / f"mcp/{ds}.json.gz"))

        # This comparison spans the entire release. Each package built
        # its own index, so require repeatability within each arm only.
        name = f"release/{ds}-bf16-history.json.gz"
        run = read_report(root / name)
        check_mcp(run, corpus, judgments)
        original = read_report(HERE.parents[1] / name)
        require(
            len(run["pairs"]) == (8 if ds == "scifact" else 4)
            and run["commands"] == {"a": builds["history"], "b": builds["b"]["docbert"]}
            and run["modes"] == {"a": "original", "b": "auto"}
            and run["query_graph"] == {"a": standby, "b": launches}
            and run["baseline"]["index"] == original["baseline"]["index"]
            and run["index"] == old_mcp["index"]
            and run["model_files"] == builds["model"]["model_files"],
            f"{ds} release fixtures or dispatch",
        )
        for side in "ab":
            same_replies(run["responses"][side], original["responses"][side])
        yield from mcp_latencies(run, name)
        if ds == "scifact":
            name = "release/scifact-bf16-history-repeat.json.gz"
            repeat = read_report(root / name)
            check_mcp(repeat, corpus, judgments)
            require(
                repeat.keys() == run.keys()
                and all(repeat[k] == run[k] for k in run.keys() - {"pairs", "summary"})
                and len(repeat["pairs"]) == len(run["pairs"])
                and repeat["pairs"] != run["pairs"],
                "SciFact release repeat changed the comparison or reused timings",
            )
            yield from mcp_latencies(repeat, name)

        scores = read_report(root / f"checks/{ds}-scores.json")
        before = read_report(PREVIOUS / f"checks/{ds}-scores.json")
        exported = scores.pop("matching_exports")
        original = before.pop("matching_exports")
        check_score_errors(scores, before)
        require(
            scores == before
            and scores["query_sha256"] == prior["dump_sha256"]
            and all(exported[k] == original[k] for k in ("bytes", "sha256"))
            and exported["eager"] == builds["a"]["mcp_scores"]
            and exported["automatic"] == builds["b"]["mcp_scores"],
            f"{ds} score export or independent CPU results",
        )

        before = read_report(PREVIOUS / f"index/{ds}-sync.json.gz")["outputs"]
        for suffix, commands in (
            ("", binaries("docbert")),
            ("-workers", {"a": builds["a"]["docbert"], "b": two_models}),
            ("-pilot", {"a": builds["single"], "b": builds["pilot"]}),
            ("-control", dict.fromkeys("ab", builds["b"]["docbert"])),
            ("-repeat", binaries("docbert")),
            ("-control-repeat", dict.fromkeys("ab", builds["b"]["docbert"])),
        ):
            name = f"documents/{ds}{suffix}-sync.json.gz"
            run = read_report(root / name)
            same_build = suffix.startswith("-control")
            require(
                len(run["pairs"]) == (8 if suffix == "-repeat" else 4)
                and run["commands"] == commands
                and "transfer" in run,
                f"{name} fixture",
            )
            if suffix in ("", "-repeat") or same_build:
                # Each complete 128-chunk submission splits at the
                # default 19,200-token budget. Both final tails fit.
                paired = {"scifact": 70, "scidocs": 293}[ds]
                require(
                    run["document_pairs"]
                    == {"a": paired if same_build else 0, "b": paired},
                    f"{name} document overlap",
                )
            for table, key in (
                ("embedding", "embeddings"),
                ("config", "doc_chunks"),
                ("config", "chunk_owners"),
            ):
                require(
                    run["outputs"][table][key] == before[table][key],
                    f"{name} changed {key}",
                )
            for metric, arm, dist in sync_samples(
                run, old_mcp, shapes[ds], packed_control=same_build
            ):
                yield name, metric, arm, dist

    # The earlier archive pins 16 and 64. At the library default of
    # 32 require the same bytes as the archived encoder in both trials.
    hashes = {
        **documents["DUMPS"],
        32: read_report(root / "documents/workers-32.json.gz")["dump_sha256"],
    }
    batches = read_report(root / "checks/batches.json")
    require(
        batches["dumps"] == {str(k): sha for k, sha in hashes.items()},
        "batch sensitivity dumps",
    )
    for n, docs, tokens, count in (("16", 18, 778, 99584), ("32", 33, 1825, 233599)):
        result = batches["compared_to_64"][n]
        errors = result["absolute_errors"]
        require(
            result["changed_documents"] == docs
            and result["changed_tokens"] == tokens
            and result["changed_components"] == count
            and errors["samples"] == 17205 * 128
            and errors["p50"] == 0 < errors["p99"] < errors["p100"] < 0.02,
            f"batch {n} component sensitivity",
        )
    footprint = read_report(root / "checks/document-memory.json")
    require(
        footprint["model"] == documents["MODEL"]
        and footprint["binaries"] == binaries("encode_speed"),
        "memory probe builds",
    )
    for size in (16, 32, 64):
        # The generated corpus takes five, three and two sorted batches.
        # Each process times ten calls after the initial warmup.
        dispatch = {"a": None, "b": 20 if size == 16 else 10}
        probe = footprint["batches"][str(size)]
        check_pairs(probe["memory_mib"])
        require(
            probe["dump_sha256"] == hashes[size]
            and probe["document_pairs"] == dispatch
            and len(probe["memory_mib"]) == 4
            and all(
                len(pair[k]) >= 2 and min(pair[k]) > 0
                for pair in probe["memory_mib"]
                for k in "ab"
            ),
            f"batch {size} process memory or overlap",
        )
        for kind in ("workers", "encoder", "control"):
            name = f"documents/{kind}-{size}.json.gz"
            run = read_report(root / name)
            config = run["runtime"]
            require(
                run["dump_sha256"] == hashes[size]
                and config["batch_size"] == size
                and config["checked_samples"] == config["repeats"] == 10
                and config["docs"] == 128
                and config["total_valid_tokens"] == 17205
                and not config["uniform"]
                and config["dtype"] == "bf16"
                and "cuda" in config["device"].lower(),
                f"{name} document embeddings or workload",
            )
            control = kind == "control"
            require(len(run["pairs"]) == (4 if control else 12), f"{name} pair count")
            if kind != "workers":
                ids = binaries("encode_speed")
                counts = dispatch.copy()
                if control:
                    ids["a"] = ids["b"]
                    counts["a"] = counts["b"]
                require(
                    run["binaries"] == ids
                    and "parallel_batches" not in config
                    and run["document_pairs"] == counts,
                    f"{name} encoder builds",
                )
                for _, arm, dist in index_samples(run, hashes):
                    yield name, "documents", arm, dist
                    samples = [pair[arm] for pair in run["samples_ms"]]
                    yield (
                        name,
                        "documents first",
                        arm,
                        percentiles_ms(p[0] for p in samples),
                    )
                    yield (
                        name,
                        "documents later",
                        arm,
                        percentiles_ms(t for p in samples for t in p[1:]),
                    )
                continue
            require(
                run["encoder"] == builds["a"]["encode_speed"]
                and run["model"] == documents["MODEL"]
                and len(run["memory_mib"]) == 4,
                f"{name} worker build",
            )
            check_pairs(run["memory_mib"])
            for side, dist in distribution(run, lambda times: times):
                require(
                    dist == run["latency"][side]
                    and all(len(p[side]) == 10 for p in run["pairs"])
                    and all(
                        len(p[side]) >= 2 and min(p[side]) > 0
                        for p in run["memory_mib"]
                    ),
                    f"{name} worker comparison",
                )
                yield name, "documents", side, dist

    require(
        builds["sources"]["interleave_sha256"] == digest(HERE / "interleave.rs")
        and read_report(root / "checks/interleave.json")
        == [
            {
                "threads": n,
                "documents": 2384,
                "launches": 25,
                "document_pairs": 28,
                "per_shape": [2, 1, 0, 1, 2, 1],
            }
            for n in (1, 6)
        ],
        "interleaved queries and documents",
    )
    pressure = read_report(root / "checks/headroom.json")
    prior_sync = read_report(root / "documents/scifact-sync.json.gz")
    require(
        pressure["executable"] == builds["pressure"] != builds["b"]["docbert"]
        and pressure["patch"] == digest(HERE / "headroom.patch")
        and pressure["sync"]
        == {
            "outputs": prior_sync["outputs"],
            "transfer": prior_sync["transfer"],
            "document_pairs": 0,
        },
        "low-memory build or document encoding",
    )
    for ds, count in (("scifact", 610), ("scidocs", 2010)):
        expected = read_report(root / f"mcp/{ds}-memory.json.gz")
        require(
            pressure[ds]
            == {
                "index": expected["index"],
                "calls": count,
                "digests": {k: expected["responses"][k]["digest"] for k in TOOLS},
                "low_memory": 1,
                "bypasses": count,
                "launches": 0,
                "preparations": 0,
                "streamed": count if ds == "scifact" else 0,
                "shortlist": count if ds == "scidocs" else 0,
            },
            f"{ds} low-memory search",
        )

    live = read_report(root / "checks/reload.json")
    prior = read_report(PREVIOUS / "checks/reload-installed.json")
    require(live.pop("fresh_processes") == prior.pop("streamed"), "reference processes")
    require(live.pop("binary_sha256") == builds["b"]["docbert"], "live server")
    prior.pop("binary_sha256")
    prior.pop("query_graph")
    require(live.pop("query_graph") == {"launches": 2400, "bypasses": 0}, "live graph")
    require(live == prior, "index replacement")


def pooled(root):
    """Combine warm calls from both measured rounds, excluding the controls."""
    for ds, n in (("scifact", 300), ("scidocs", 1000)):
        for directory, count in (("encoder", 12), ("mcp", 8)):
            stem = f"{directory}/{ds}"
            rounds = [
                read_report(root / f"{stem}{suffix}.json.gz")["pairs"]
                for suffix in ("", "-repeat")
            ]
            for metric in ("warm",) if directory == "encoder" else TOOLS:
                pooled_times = {}
                per_process = {}
                for side in "ab":
                    batches = [
                        pair[side]["ns"][1]
                        if metric == "warm"
                        else pair[side][metric]["elapsed_ns"]
                        for pairs in rounds
                        for pair in pairs
                    ]
                    require(
                        len(batches)
                        == len({tuple(times) for times in batches})
                        == 2 * count
                        and all(len(times) == n for times in batches),
                        f"{stem} {metric} {side} repeated or missing timings",
                    )
                    pooled_times[side] = percentiles_ms(
                        (t for times in batches for t in times), ns=True
                    )
                    # Use integer nanoseconds so a sample equal to p99
                    # cannot move above it after a floating point round trip.
                    threshold = round(pooled_times[side]["p99_ms"] * 1_000_000)
                    above = [sum(t > threshold for t in times) for times in batches]
                    pooled_times[side].update(
                        above_p99=sum(above),
                        most_in_one_process=max(above),
                        process_number=1 + above.index(max(above)),
                    )
                    per_process[side] = [
                        percentiles_ms(times, ns=True) for times in batches
                    ]
                for side, other in ("ab", "ba"):
                    dist = pooled_times[side]
                    dist["pairs"] = len(per_process[side])
                    for p in QUANTILES:
                        dist[f"lower_{p}"] = sum(
                            a[f"{p}_ms"] < b[f"{p}_ms"]
                            for a, b in zip(
                                per_process[side], per_process[other], strict=True
                            )
                        )
                    yield stem + "{,-repeat}.json.gz", metric, side, dist


def write_csv(stream, rows, *, pair_counts=False):
    writer = csv.writer(stream, lineterminator="\n")
    times = [f"{p}_ms" for p in QUANTILES]
    extra = (
        [
            "pairs",
            *(f"lower_{p}" for p in QUANTILES),
            "above_p99",
            "most_in_one_process",
            "process_number",
        ]
        if pair_counts
        else []
    )
    writer.writerow(["source", "measurement", "arm", "samples", *times, *extra])
    for name, metric, side, row in rows:
        writer.writerow(
            [
                name,
                metric,
                side,
                row["samples"],
                *(f"{row[k]:.6f}" for k in times),
                *(row[k] for k in extra),
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument(
        "--pooled", type=Path, help="also write warm calls across rounds"
    )
    args = parser.parse_args()
    rows = list(recordings(args.root, args.archives))
    combined = list(pooled(args.root))
    if args.pooled is not None:
        with args.pooled.open("w", newline="") as handle:
            write_csv(handle, combined, pair_counts=True)
    write_csv(sys.stdout, rows)
