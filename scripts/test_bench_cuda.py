"""Negative controls for the exact-output benchmark harness."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "bench_cuda", Path(__file__).with_name("bench-cuda.py")
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class Transfer(unittest.TestCase):
    @staticmethod
    def load_sync():
        spec = importlib.util.spec_from_file_location(
            "bench_sync", Path(__file__).with_name("bench-sync.py")
        )
        sync = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sync)
        return sync

    def test_count_only_completed_cuda_pairs(self):
        sync = self.load_sync()
        line = "CUDA document pairs \x1b[1mpairs\x1b[0m=2\n"
        self.assertEqual(sync.document_pairs("other log"), 0)
        self.assertEqual(sync.document_pairs(line * 2), 4)
        for malformed in ("", "-2", "0", "2oops"):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                sync.document_pairs(line + line.replace("=2", "=" + malformed))

    def test_count_every_packed_chunk_and_include_metadata(self):
        sync = self.load_sync()
        line = "CUDA packed pooling inputs documents=2 dense=16 packed=10\n"
        self.assertEqual(
            sync.transfer_counts(line * 2, 4),
            {
                "submissions": 2,
                "dense_bytes": 128,
                "selected_bytes": 80,
                "flag_bytes": 8,
                "plan_bytes": 32,
            },
        )
        for logs in (
            "",
            line,
            line * 3,
            line * 2 + "CUDA packed pooling inputs",
            line.replace("10", "20") * 2,
        ):
            with (
                self.subTest(logs=logs),
                self.assertRaisesRegex(ValueError, "packing diagnostics"),
            ):
                sync.transfer_counts(logs, 4)


class Encoder(unittest.TestCase):
    def compare(self, samples, mode="documents", count=3, pairs=()):
        args = ["bench-cuda.py", mode, __file__, __file__, "2"]
        inputs = iter(samples)
        diagnostics = iter(pairs)

        def encode(cmd):
            cmd[3].write_bytes(b"same output")
            times = next(inputs)
            data = {"device": "cuda", "checked_samples": count, "repeats": count}
            if mode == "documents":
                data["wall_ms"] = times
                n = next(diagnostics, None)
                if n is not None:
                    data["cuda_document_pairs"] = n
            elif mode == "index":
                data.update(times)
            else:
                data.update(query_ms_p50=2, query_ms_p95=3)
                if times is not None:
                    data["query_ms"] = times
            return json.dumps(data)

        with (
            patch.object(bench.subprocess, "check_output", side_effect=encode),
            patch("sys.argv", args),
            redirect_stdout(io.StringIO()) as report,
            redirect_stderr(io.StringIO()),
        ):
            bench.main()
        return json.loads(report.getvalue())

    def test_preserve_different_dispatch_for_identical_outputs(self):
        times = [[1, 2, 3]] * 4
        report = self.compare(times, pairs=[None, 6, 6, None])
        self.assertEqual(report["document_pairs"], {"a": None, "b": 6})
        for n in (None, -3, 2, 0, 9, 6.0):
            with (
                self.subTest(pairs=n),
                self.assertRaisesRegex(ValueError, "pair count"),
            ):
                self.compare(times, pairs=[None, 6, n, None])

    def test_slowest_call_survives_per_process_reduction(self):
        report = self.compare([[1, 2, 50], [2, 3, 1], [1, 2, 3], [4, 5, 6]])
        self.assertEqual(report["samples_ms"][1], {"b": [1, 2, 3], "a": [4, 5, 6]})
        self.assertEqual(report["summary"]["wall_ms"]["a"], 3.5)
        self.assertEqual(
            report["latency"]["a"],
            {"samples": 6, "p50_ms": 4.5, "p99_ms": 50, "p100_ms": 50},
        )
        self.assertEqual(report["latency"]["b"]["p100_ms"], 3)

    def test_index_reports_every_repetition_in_each_stage(self):
        run = {"wall_ms": [1, 2, 30], "plaid_ms": [3, 2, 1], "total_ms": [4, 4, 31]}
        data = self.compare([run] * 4, "index")
        self.assertEqual(data["samples_ms"][0]["a"], run)
        for field, samples in run.items():
            self.assertEqual(
                data["latency"][field]["b"], bench.percentiles_ms(samples * 2)
            )
        for values in ([4, 4, 30], [4, 4], [4, 4, 0]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.compare([run] * 3 + [dict(run, total_ms=values)], "index")

    def test_require_every_checked_sample(self):
        for mode in ("documents", "queries"):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(ValueError, "disagree"),
            ):
                self.compare([[1, 2, 3]] * 4, mode, count=4)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "invalid"):
                self.compare([[0, 2, 3]] * 4, mode)

    def test_query_summaries_require_raw_samples_on_both_sides(self):
        self.assertNotIn("latency", self.compare([None] * 4, "queries"))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.compare([[1, 2, 3], None, None, [1, 2, 3]], "queries")
        report = self.compare([[1, 2, 3]] * 4, "queries")
        self.assertEqual(report["latency"]["a"]["samples"], 6)
        with self.assertRaisesRegex(ValueError, "query_ms_p50"):
            self.compare([[1, 3, 3]] * 4, "queries")


class Replay(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.fixture = Path(directory.name)
        for name in ("plaid.idx", "queries.json"):
            (self.fixture / name).write_bytes(b"fixture")

    def compare(self, *, cpu=False, device="cuda", outputs=b"aaaa", cache=0, mode="80"):
        args = ["bench-cuda.py"]
        if cpu:
            args.append("--cpu-replay")
        args.extend(["retrieval", __file__, __file__, "2", str(self.fixture), mode])
        samples = iter(outputs)

        def replay(cmd):
            _, action, dump, directory, k = cmd
            self.assertEqual(action, "replay-cpu" if cpu else "replay")
            self.assertEqual(Path(directory), self.fixture)
            self.assertEqual(k, mode)
            dump.write_bytes(bytes([next(samples)]))
            return json.dumps(
                {
                    "device": device,
                    "query_ms_p50": 1,
                    "query_ms_p95": 2,
                    "search_ms": 11,
                    "resident_bytes": cache,
                    "prepare_ms": 0,
                    "first_ms": 12,
                }
            )

        with (
            patch.object(bench.subprocess, "check_output", side_effect=replay),
            patch("sys.argv", args),
            redirect_stdout(io.StringIO()) as report,
            redirect_stderr(io.StringIO()),
        ):
            bench.main()
        return json.loads(report.getvalue())

    def test_cpu_opt_in_cannot_mask_a_device_change(self):
        self.assertEqual(self.compare()["runtime"]["device"], "cuda")
        self.assertEqual(
            self.compare(cpu=True, device="cpu")["runtime"]["device"], "cpu"
        )
        for cpu, device in [(True, "cuda"), (False, "cpu")]:
            with self.subTest(cpu=cpu), self.assertRaisesRegex(ValueError, "expected"):
                self.compare(cpu=cpu, device=device)

    def test_dispatch_and_outputs_are_checked_in_every_pair(self):
        with self.assertRaisesRegex(ValueError, "snapshot dispatch"):
            self.compare(cache=128)
        for samples in (b"abba", b"aaba", b"aaab"):
            with (
                self.subTest(samples=samples),
                self.assertRaisesRegex(ValueError, "output changed"),
            ):
                self.compare(outputs=samples)

    def test_limited_exhaustive_replays_still_require_the_cuda_snapshot(self):
        for mode in ("resident-80", "resident-800"):
            with self.subTest(mode=mode):
                report = self.compare(mode=mode, cache=128)
                self.assertEqual(report["args"][1], mode)
                with self.assertRaisesRegex(ValueError, "snapshot dispatch"):
                    self.compare(mode=mode)
                with self.assertRaises(SystemExit):
                    self.compare(mode=mode, cpu=True, device="cpu")
