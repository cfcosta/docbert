"""Check that release comparisons cannot silently pass the exact-output gate."""

import gzip
import importlib.util
import io
import itertools
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bench_fixture import check_default, read_report

spec = importlib.util.spec_from_file_location(
    "bench_mcp", Path(__file__).with_name("bench-mcp.py")
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
spec = importlib.util.spec_from_file_location(
    "check_mcp_results", Path(__file__).with_name("check-mcp-results.py")
)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
spec = importlib.util.spec_from_file_location(
    "check_mcp_reload", Path(__file__).with_name("check-mcp-reload.py")
)
reload_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reload_check)


class GraphDispatch(unittest.TestCase):
    def test_reject_silent_fallback_and_activity_in_control(self):
        messages = "CUDA query graph enabled" + "\nCUDA query graph replay" * 2
        self.assertEqual(
            bench.graph_dispatch(messages, 2, True), {"launches": 2, "bypasses": 0}
        )
        self.assertEqual(
            bench.graph_dispatch("", 2, False), {"launches": 0, "bypasses": 0}
        )
        for logs in [
            "",
            messages + "\nCUDA query graph disabled",
            messages + "\nCUDA query graph bypass",
            messages.replace("replay", "bypass", 1),
            messages.replace("replay", "unknown", 1),
        ]:
            with self.assertRaisesRegex(ValueError, "missing CUDA"):
                bench.graph_dispatch(logs, 2, True)
        with self.assertRaisesRegex(ValueError, "unexpected CUDA"):
            bench.graph_dispatch(messages, 2, False)


class IndexReplacement(unittest.TestCase):
    def test_pending_replies_follow_ids_and_require_each_id_once(self):
        def run(ids, values):
            log = "".join(
                json.dumps({"id": i, "result": {"value": v}}) + "\n"
                for i, v in zip(ids, values, strict=True)
            )
            server = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(log))
            batch = [(k, {"value": k}) for k in "ab"]
            reload_check.check_pending(
                server, itertools.count(1), "search", batch, {"a": "x", "b": "y"}
            )
            return [
                json.loads(line)["id"] for line in server.stdin.getvalue().splitlines()
            ]

        self.assertEqual(run([2, 1], "ba"), [1, 2])
        for ids, values in (([1, 1], "ab"), ([2, 1], "ab"), ([1], "a")):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                run(ids, values)

    def test_reject_stale_scores_and_missing_index_hits(self):
        # Same paths on both sides. Even a score-only change must be visible.
        reference = {
            key: {"search": {"q": {"path": "paper.md", "score": score}}}
            for key, score in (("fresh", 0.5), ("historical", 0.500001))
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root / "plaid.idx"
            sources = {"fresh": root / "a", "historical": root / "b"}
            for source in sources.values():
                source.write_text(source.name)
            timestamp = sources["fresh"].stat().st_mtime_ns

            def respond(server, seq, method, params):
                if method != "tools/call":
                    return None
                if not index.exists():
                    if server == "stale after removal":
                        return reference["fresh"]["search"]["q"]
                    raise ValueError("PLAID semantic index is not built")
                self.assertEqual(index.stat().st_mtime_ns, timestamp)
                if server == "stale after replacement" or index.read_text() == "a":
                    return reference["fresh"]["search"]["q"]
                return reference["historical"]["search"]["q"]

            def check_live(server):
                reload_check.publish(index, sources["fresh"], timestamp)
                with patch.object(reload_check, "request", respond):
                    reload_check.check_live(
                        server, index, sources, timestamp, reference, {"q": "paper"}
                    )

            check_live("current")
            with self.assertRaisesRegex(ValueError, "differed from the fresh process"):
                check_live("stale after replacement")
            with self.assertRaisesRegex(ValueError, "without an index"):
                check_live("stale after removal")


class CpuPolicy(unittest.TestCase):
    def test_device_control_rejects_other_changes_and_bad_scores(self):
        def results(score):
            return {
                "q": {
                    "content": [{"text": f"Header\n#7 {score:.3f} a.md"}],
                    "structuredContent": {
                        "results": [
                            {
                                "docId": "#7",
                                "score": score,
                                "file": "a.md",
                                "snippet": "abc",
                            }
                        ]
                    },
                }
            }

        a, b = results(0.999499), results(0.999501)
        row = bench.device_errors(a, b)
        self.assertEqual(row["changed_summaries"], 1)
        self.assertEqual(row["changed_scores"], 1)
        self.assertAlmostEqual(row["max_abs"], 0.000002)
        for percentile in ("p50", "p99", "p100"):
            self.assertEqual(row["absolute_errors"][percentile], row["max_abs"])
        identical = bench.device_errors(a, a)
        self.assertEqual(identical["changed_scores"], 0)
        self.assertEqual(identical["absolute_errors"]["frequencies"], [[0.0, 1]])
        for score in (1.001, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "tolerance"):
                bench.device_errors(a, results(score))
        b["q"]["structuredContent"]["results"][0]["snippet"] = "different"
        with self.assertRaisesRegex(ValueError, "metadata"):
            bench.device_errors(a, b)
        b["q"]["content"][0]["text"] = "Header\n#7 1.002 a.md"
        with self.assertRaisesRegex(ValueError, "summary"):
            bench.device_errors(a, b)

    def test_check_dispatch_on_a_cuda_eligible_index(self):
        args = SimpleNamespace(
            exe=Path(__file__), count=5, tools=["search"], fits=True, compare_cuda=None
        )
        data = {
            "index": "index",
            "layout": {"cache_bound_bytes": 512 << 20},
            "device": "cuda",
            "dtype": "f32",
        }

        def run(digest, latency):
            return {
                "search": {
                    "queries": 5,
                    "hits": 50,
                    "digest": digest,
                    "recall10": 1,
                    "ndcg10": 1,
                    "p50": latency,
                }
            }

        with patch.object(bench, "replay", return_value=run("a", 1)) as replay:
            result = bench.cpu_policy(args, {}, {}, {}, data)
            replay.assert_called_once()
            self.assertEqual(replay.call_args.args[3], "auto")
        self.assertFalse(args.fits)
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["prepared_device"], "cuda")
        self.assertNotIn("p50", result["search"])
        args.compare_cuda = Path(__file__)
        with self.assertRaisesRegex(ValueError, "above 512"):
            bench.cpu_policy(args, {}, {}, {}, data)


class Memory(unittest.TestCase):
    @patch.object(bench.subprocess, "check_output")
    def test_measure_only_the_server_on_one_device(self, smi):
        smi.return_value = "12, 997\n 2, 451 \n20, [N/A]\n"
        self.assertEqual(bench.server_memory_mib(2), 451)
        for rows in ("12, 400\n", "2, [N/A]", "2, 4\n2, 5", "2, 0", ""):
            smi.return_value = rows
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                bench.server_memory_mib(2)

    def test_check_retained_bytes_separately_from_process_memory(self):
        line = "DEBUG PLAID prepared CUDA snapshot \x1b[2mbytes\x1b[0m=415927072\n"
        self.assertEqual(bench.snapshot_bytes(line, 1), 415927072)
        self.assertEqual(bench.snapshot_bytes("streamed rows", 0), 0)
        self.assertEqual(bench.snapshot_bytes(line, 1, 397), 415927072)
        with self.assertRaisesRegex(ValueError, "over-budget"):
            bench.snapshot_bytes(line, 1, 396)
        for logs in ("", line * 2, line.replace("415927072", str((512 << 20) + 1))):
            with self.subTest(logs=logs), self.assertRaises(ValueError):
                bench.snapshot_bytes(logs, 1)


class Fixtures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(
            dataset="scifact",
            default_model=False,
            dtype="bf16",
            model=self.root / "model",
            exe=Path(__file__),
        )
        (self.root / "scifact").mkdir()
        self.source = self.root / "scifact" / "7.md"
        self.source.write_bytes(b"paper")
        self.args.model.mkdir()
        self.weight = self.args.model / "model.safetensors"
        self.weight.write_bytes(b"test checkpoint")
        (self.root / "data").mkdir()
        self.index = self.root / "data" / "plaid.idx"
        # 3 dimensions, two one-bit centers, two chunks of 2 and 1 rows.
        header = struct.pack("<8sIIIIIQ", b"PLAIDIDX", 3, 3, 1, 2, 20, 2)
        tables = bytes((2 * 3 + 1 + 2) * 4)
        chunks = struct.pack("<QQII", 7, 11, 2, 1)
        self.index.write_bytes(header + tables + chunks + bytes(3 * 5))
        self.corpus = {"7": "paper"}
        self.original = self.fixture(preparing=True)

    def fixture(self, preparing=False):
        return bench.fixture(self.args, self.root, self.corpus, preparing=preparing)

    def test_layout_and_unchanged_input(self):
        self.assertEqual(self.fixture(), self.original)
        layout = self.original["layout"]
        self.assertEqual(layout["tokens"], 3)
        self.assertEqual(layout["cache_bound_bytes"], 52)

    def test_compressed_release_copy_matches_raw_json(self):
        path = self.root / "fixture.json"
        compressed = path.with_suffix(".json.gz")
        compressed.write_bytes(gzip.compress(path.read_bytes()))
        self.assertEqual(read_report(path), self.original)
        self.assertEqual(read_report(compressed), self.original)
        compressed.write_bytes(compressed.read_bytes()[:-2])
        with self.assertRaises(EOFError):
            read_report(compressed)

    def test_wrong_precision(self):
        self.args.dtype = "f32"
        with self.assertRaisesRegex(ValueError, "fixture changed"):
            self.fixture()

    def test_same_length_substitutions(self):
        for path in (self.index, self.source, self.weight):
            with self.subTest(file=path):
                original = path.read_bytes()
                path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                with self.assertRaises(ValueError):
                    self.fixture()
                path.write_bytes(original)

    def test_truncated_index(self):
        self.index.write_bytes(self.index.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "token counts"):
            bench.index_layout(self.index)

    def test_default_model_identity_is_bound_to_the_fixture(self):
        alias = self.root / bench.DEFAULT_MODEL
        alias.parent.mkdir()
        alias.symlink_to(self.args.model, target_is_directory=True)
        self.args.default_model = True
        with self.assertRaisesRegex(ValueError, "fixture changed"):
            self.fixture()
        self.assertEqual(self.fixture(preparing=True)["model_id"], bench.DEFAULT_MODEL)
        self.assertEqual(self.fixture()["model_id"], bench.DEFAULT_MODEL)
        alias.unlink()
        alias.symlink_to(self.root / "data", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "model alias changed"):
            self.fixture()

    def test_sync_and_score_checks_reject_changes_to_the_pinned_weights(self):
        model = self.args.model.rename(self.root / bench.DEFAULT_REVISION)
        self.args.model = model
        self.args.default_model = True
        alias = self.root / bench.DEFAULT_MODEL
        alias.parent.mkdir()
        alias.symlink_to(model, target_is_directory=True)
        manifest = self.fixture(preparing=True)
        check_default(self.root, manifest, model)
        (model / self.weight.name).write_bytes(b"wrong model")
        with self.assertRaisesRegex(ValueError, "pinned GTE"):
            check_default(self.root, manifest, model)


class Release(unittest.TestCase):
    def setUp(self):
        model = {"model": "rev", "model_files": {"weights": "pinned"}}
        self.release = check.Release(
            {
                "packages": {
                    "candidate": {"binary_sha256": "new"},
                    "history": {"binary_sha256": "old"},
                },
                "replay": {"tools": ["search"], "limit": 2, "cache_mib": 512},
                "model": model,
                "comparisons": {
                    "history": {
                        "baseline": "history",
                        "a": "original",
                        "b": "auto",
                        "fresh": True,
                    },
                    "resident": {"baseline": "candidate", "a": "stream", "b": "auto"},
                    "original-index": {
                        "baseline": "history",
                        "a": "original",
                        "b": "shortlist",
                    },
                    "shortlist": {"b": "shortlist"},
                },
            }
        )
        self.layout = {"tokens": 2, "dim": 1, "chunks": 1, "cache_bound_bytes": 16}
        self.answers = {
            "search": {
                "queries": 1,
                "hits": 2,
                "digest": "a" * 64,
                "ranked": {"1": ["x", "y"]},
            }
        }
        self.candidate = dict(
            collection="corpus",
            dtype="bf16",
            device="cuda",
            **model,
            layout=self.layout,
            index="idx",
            prepared_by="new",
            pairs=[{"a": {}, "b": {}}, {"b": {}, "a": {}}],
            commands={"a": "new", "b": "new"},
            modes={"a": "stream", "b": "auto"},
            responses=self.answers,
        )
        self.name = "corpus-bf16-resident.json.gz"

    def test_same_recall_can_conceal_changed_ranking_or_full_response(self):
        other = deepcopy(self.answers)
        other["search"]["ranked"]["1"].reverse()
        history = dict(
            self.candidate,
            commands={"a": "old", "b": "new"},
            modes={"a": "original", "b": "auto"},
            baseline={"layout": self.layout, "index": "old-idx", "prepared_by": "old"},
            responses={"a": other, "b": self.answers},
        )
        self.release.check("corpus-bf16-history.json", history)
        self.release.check(self.name, self.candidate)
        original = dict(
            self.candidate,
            index="old-idx",
            prepared_by="old",
            commands=history["commands"],
            modes={"a": "original", "b": "shortlist"},
            responses=other,
        )
        self.release.check("corpus-bf16-original-index.json", original)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.release.check(
                "corpus-bf16-original-index.json",
                dict(original, responses=self.answers),
            )
        # Repeating the old shortlist is allowed to differ from exhaustive.
        single = dict(self.candidate, command="new", mode="shortlist", responses=other)
        for key in ("pairs", "commands", "modes"):
            single.pop(key)
        self.release.check("corpus-bf16-shortlist.json", single)
        for field, value in (("ranked", {"1": ["y", "x"]}), ("digest", "b" * 64)):
            changed = deepcopy(self.candidate)
            changed["responses"]["search"][field] = value
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                self.release.check(self.name, changed)

    def test_check_identity_modes_cache_bound_and_order(self):
        self.release.check(self.name, self.candidate)
        for key, value in (
            ("index", "other"),
            ("prepared_by", "old"),
            ("commands", {"a": "old", "b": "new"}),
            ("model_files", {"weights": "other"}),
            ("modes", {"a": "auto", "b": "auto"}),
            ("pairs", list(reversed(self.candidate["pairs"]))),
            ("layout", dict(self.layout, cache_bound_bytes=15)),
            ("auto_cache_mib", 0),
            ("dtype", "f32"),
            ("responses", {}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.release.check(self.name, {**self.candidate, key: value})


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            exe=Path(__file__),
            baseline=Path(__file__),
            pairs=2,
            tools=["search"],
            samples=False,
            action="replay",
            dtype="f32",
            baseline_directory=Path("original"),
        )

    def compare(self, digests):
        def sample(pair):
            i, digest = pair
            run = {
                "search": {
                    "digest": digest,
                    "p50": 2,
                    "p95": 3,
                    "first_ms": 9,
                    "total_ms": 4,
                    "elapsed_ns": [i * 1000],
                }
            }
            if self.args.samples:
                run["search"].update(ranked={"7": [digest]})
            return run

        with (
            patch.object(
                bench, "replay", side_effect=map(sample, enumerate(digests, 1))
            ),
            redirect_stderr(io.StringIO()),
        ):
            return bench.paired(self.args, {}, {}, {})

    def test_same_build_controls_use_the_same_automatic_dispatch(self):
        self.args.dtype = "bf16"

        def replay(args, env, *_, graph):
            self.assertEqual(env, {})
            graph.update(launches=1, bypasses=0)
            return {
                "search": {
                    "digest": "same",
                    "first_ms": 1,
                    "p50": 1,
                    "p95": 1,
                    "total_ms": 1,
                    "elapsed_ns": [1000000],
                }
            }

        with patch.object(bench, "replay", replay), redirect_stderr(io.StringIO()):
            run = bench.paired(self.args, {}, {}, {})
        self.assertEqual(run["query_graph"]["b"]["launches"], 1)
        self.assertEqual(run["query_graph"]["a"], run["query_graph"]["b"])
        self.assertEqual(run["modes"], {"a": "auto", "b": "auto"})

    def test_replay_requires_identical_output_every_time(self):
        result = self.compare("aaaa")
        self.assertEqual(result["summary"]["search"]["p50"]["median_speedup"], 1.0)
        for digests in ("abba", "aaab", "aaba"):
            with (
                self.subTest(digests=digests),
                self.assertRaisesRegex(ValueError, "responses changed"),
            ):
                self.compare(digests)

    def test_reject_inconsistent_graph_coverage_across_pairs(self):
        self.args.dtype = "bf16"
        counts = iter([1, 1, 2, 1])

        def replay(*_, graph):
            graph.update(launches=next(counts), bypasses=0)
            return {
                "search": {
                    "digest": "same",
                    "first_ms": 1,
                    "p50": 1,
                    "p95": 1,
                    "total_ms": 1,
                    "elapsed_ns": [1000000],
                }
            }

        with (
            patch.object(bench, "replay", replay),
            redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(ValueError, "graph coverage changed"),
        ):
            bench.paired(self.args, {}, {}, {})

    def test_release_keeps_arm_results_separate_and_checks_repeats(self):
        self.args.action = "release"
        data = self.compare("abba")
        self.assertEqual(data["responses"]["a"]["search"]["digest"], "a")
        self.assertEqual(data["responses"]["b"]["search"]["digest"], "b")
        self.assertEqual(data["summary"]["search"]["p50"], {"a": 2, "b": 2})
        for digests in ("abca", "abbc"):
            with (
                self.subTest(digests=digests),
                self.assertRaisesRegex(ValueError, "responses changed"),
            ):
                self.compare(digests)

    def test_sample_timings_vary_independently_of_results(self):
        self.args.samples = True
        report = self.compare("aaaa")
        self.assertEqual(report["responses"]["search"]["ranked"], {"7": ["a"]})
        self.assertNotIn("elapsed_ns", report["responses"]["search"])
        self.assertEqual(
            report["summary"]["search"]["latency"]["a"],
            {"samples": 2, "p50_ms": 0.0025, "p99_ms": 0.004, "p100_ms": 0.004},
        )
        for i, order in enumerate(("ab", "ba")):
            for j, arm in enumerate(order):
                row = report["pairs"][i][arm]["search"]
                self.assertEqual(row["elapsed_ns"], [(2 * i + j + 1) * 1000])
        with self.assertRaisesRegex(ValueError, "responses changed"):
            self.compare("aaab")

    def test_recompute_release_and_equal_output_runs(self):
        self.args.samples = True
        corpus = {"p", "q", "r"}
        judgments = {str(i): ["p", "q"] for i in range(20)}
        answers = {key: ["r", "p"] for key in judgments}

        def run(i):
            ns = [i * t for t in range(20, 0, -1)]
            return {
                "search": {
                    "digest": "same",
                    "ranked": answers,
                    "queries": 20,
                    "hits": 40,
                    **bench.evaluate(answers, judgments),
                    "elapsed_ns": ns,
                    "p50": i * 10.5 / 1e6,
                    "p95": i * 20 / 1e6,
                    "total_ms": i * 210 / 1e6,
                    "first_ms": 9,
                }
            }

        with (
            patch.object(bench, "replay", side_effect=map(run, [3, 2, 4, 1])),
            redirect_stderr(io.StringIO()),
        ):
            report = bench.paired(self.args, {}, {}, {})
        check.verify(report, corpus, judgments)
        original = deepcopy(report)
        original.update(
            modes={"a": "original", "b": "shortlist"},
            prepared_by="original",
            commands={"a": "original", "b": "new"},
        )
        check.verify(original, corpus, judgments)
        for mutation in (
            {"prepared_by": "new"},
            {"modes": {"a": "original", "b": "auto"}},
        ):
            with self.assertRaisesRegex(ValueError, "original index"):
                check.verify({**original, **mutation}, corpus, judgments)
        report.update(collection="sample", dtype="bf16", index="new")
        dispatch = {
            "a": {"launches": 0, "bypasses": 0},
            "b": {"launches": 24, "bypasses": 1},
        }
        check.verify(dict(report, query_graph=dispatch), corpus, judgments)
        control = dict(dispatch, a=dispatch["b"])
        check.verify(dict(report, query_graph=control), corpus, judgments)
        for side in ("a", "b"):
            changed = deepcopy(dispatch)
            changed[side]["launches"] += 1
            with self.subTest(side=side), self.assertRaisesRegex(ValueError, "graph"):
                check.verify(dict(report, query_graph=changed), corpus, judgments)
        a, b = check.release_rows("verified", report)
        self.assertEqual((a["pooled_samples"], b["pooled_samples"]), (40, 40))
        self.assertEqual(a["pooled_p100_ms"], 60 / 1e6)
        self.assertEqual(b["pooled_p99_ms"], 80 / 1e6)
        self.assertNotEqual(a["pooled_p50_ms"], a["p50_ms"])
        for key in ("samples", "p50_ms", "p99_ms", "p100_ms"):
            changed = deepcopy(report)
            changed["summary"]["search"]["latency"]["a"][key] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "pooled"):
                check.verify(changed, corpus, judgments)
        self.assertEqual((a["cache_mib"], b["cache_mib"]), (512, 512))
        report.update(auto_cache_mib=1536, modes={"a": "stream", "b": "auto"})
        stream, cached = check.release_rows("custom", report)
        self.assertEqual((stream["cache_mib"], cached["cache_mib"]), (0, 1536))
        self.assertIsNone(a["paired_p50_a_over_b"])
        self.assertEqual(a["p50_ms"], 2 * 10.5 / 1e6)
        self.assertEqual(b["p50_ms"], 3 * 10.5 / 1e6)
        self.assertEqual(b["p50_wins_b"], 1)
        self.assertAlmostEqual(b["paired_p50_a_over_b"], (3 / 2 + 1 / 4) / 2)
        raw = dict(run(1)["search"])
        report_single = {
            "collection": "sample",
            "dtype": "bf16",
            "index": "new",
            "command": "binary",
            "mode": "shortlist",
            "responses": {"search": raw},
        }
        (single,) = check.release_rows("single", report_single)
        self.assertEqual(single["p95_ms"], raw["p95"])
        self.assertEqual(single["pooled_p100_ms"], 20 / 1e6)
        raw["latency"] = bench.percentiles_ms(raw["elapsed_ns"], ns=True)
        check.verify(report_single, corpus, judgments)
        raw["latency"]["p100_ms"] += 1
        with self.assertRaisesRegex(ValueError, "single-run"):
            check.verify(report_single, corpus, judgments)
        self.assertIsNone(single["paired_p50_a_over_b"])
        for key in ("recall10", "ndcg10", "hits", "queries"):
            changed = deepcopy(report)
            changed["responses"]["search"][key] += 0.001
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check.verify(changed, corpus, judgments)
        for key in ("wins", "median_speedup", "a", "b"):
            changed = deepcopy(report)
            changed["summary"]["search"]["p50"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.verify(changed, corpus, judgments)
        changed = deepcopy(report)
        changed["pairs"][0]["b"]["search"]["elapsed_ns"].pop()
        with self.assertRaisesRegex(ValueError, "positive integer"):
            check.verify(changed, corpus, judgments)
        for docs in (["p", "p"], ["r", "mutated"], ["p"], ["p", "r"]):
            changed = deepcopy(report)
            changed["responses"]["search"]["ranked"]["5"] = docs
            with self.subTest(docs=docs), self.assertRaises(ValueError):
                check.verify(changed, corpus, judgments)

        self.args.action = "release"
        with (
            patch.object(bench, "replay", side_effect=map(run, [3, 2, 4, 1])),
            redirect_stderr(io.StringIO()),
        ):
            report = bench.paired(self.args, {}, {}, {})
        for key in (
            "collection",
            "dataset",
            "model",
            "model_files",
            "dtype",
            "device",
            "docs",
        ):
            report[key] = "test"
        report["prepared_by"] = report["commands"]["b"]
        report["baseline"] = deepcopy(report)
        check.verify(report, corpus, judgments)
        report["index"] = "new"
        report["baseline"]["index"] = "old"
        a, b = check.release_rows("historical", report)
        self.assertEqual((a["index_sha256"], b["index_sha256"]), ("old", "new"))
        self.assertEqual((a["mode"], b["mode"]), ("original", "auto"))
        self.assertIsNone(b["paired_p50_a_over_b"])
        self.assertIsNone(b["p50_wins_b"])
        report["model_id"] = bench.DEFAULT_MODEL
        with self.assertRaisesRegex(ValueError, "model_id"):
            check.verify(report, corpus, judgments)
        report["baseline"]["model_id"] = bench.DEFAULT_MODEL
        check.verify(report, corpus, judgments)
        report["summary"]["search"]["p50"]["median_speedup"] = 1
        with self.assertRaisesRegex(ValueError, "different policies"):
            check.verify(report, corpus, judgments)

    def test_policy_deltas_pair_queries_and_require_identical_inputs(self):
        judgments = {"1": ["a", "b"], "2": ["c"], "3": ["d"]}
        a = {
            "dataset": "test",
            "model": "m",
            "model_files": {},
            "dtype": "bf16",
            "device": "cuda",
            "index": "index",
            "layout": {"cache_bound_bytes": 512 << 20},
            "command": "abc",
            "mode": "shortlist",
            "responses": {"search": {"ranked": {"1": ["a"], "2": ["c"], "3": ["e"]}}},
        }
        b = deepcopy(a)
        b.update(pairs=[{}, {}], commands={"b": "abc"}, modes={"b": "auto"})
        b["responses"]["search"]["ranked"] = {"1": ["a", "b"], "2": ["b"], "3": ["f"]}
        expected = {
            "recall10_delta": -1 / 6,
            "recall10_bootstrap95": [-1.0, 0.5],
            "improved": 1,
            "unchanged": 1,
            "worse": 1,
        }
        self.assertEqual(check.policy_delta(a, b, judgments)["search"], expected)
        # One more hit out of three and one less out of five. The third
        # query is unchanged. Divide by the common denominator only once.
        uneven = {"1": list("abc"), "2": list("cdefg"), "3": ["d"]}
        self.assertEqual(
            check.policy_delta(a, b, uneven)["search"]["recall10_delta"], 2 / 45
        )
        for key in ("index", "model_files", "model_id", "dtype", "layout"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check.policy_delta({**a, key: "different"}, b, judgments)
        with self.assertRaisesRegex(ValueError, "executable"):
            check.policy_delta({**a, "command": "xyz"}, b, judgments)
        with self.assertRaisesRegex(ValueError, "shortlist then"):
            check.policy_delta(b, a, judgments)
        a["layout"]["cache_bound_bytes"] += 1
        b["layout"]["cache_bound_bytes"] += 1
        a["mode"] = "auto"
        b["modes"]["b"] = "stream"
        self.assertEqual(check.policy_delta(a, b, judgments)["search"], expected)
        b.update(auto_cache_mib=1536, modes={"b": "auto"})
        self.assertEqual(check.policy_delta(a, b, judgments)["search"], expected)
        b["auto_cache_mib"] = 0
        with self.assertRaisesRegex(ValueError, "shortlist then"):
            check.policy_delta(a, b, judgments)
