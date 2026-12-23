"""Check that release comparisons cannot silently pass the exact-output gate."""

import importlib.util
import io
import struct
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "bench_mcp", Path(__file__).with_name("bench-mcp.py")
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class Fixtures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(
            dataset="scifact",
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


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            exe=Path(__file__),
            baseline=Path(__file__),
            mode="auto",
            baseline_mode=None,
            pairs=2,
            tools=["search"],
            samples=False,
            action="replay",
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
                }
            }
            if self.args.samples:
                run["search"].update(ranked={"7": [digest]}, elapsed_ns=[i * 1000])
            return run

        with (
            patch.object(
                bench, "replay", side_effect=map(sample, enumerate(digests, 1))
            ),
            redirect_stderr(io.StringIO()),
        ):
            return bench.paired(self.args, {}, {}, {})

    def test_replay_requires_identical_output_every_time(self):
        result = self.compare("aaaa")
        self.assertEqual(result["summary"]["search"]["p50"]["median_speedup"], 1.0)
        for digests in ("abba", "aaab", "aaba"):
            with (
                self.subTest(digests=digests),
                self.assertRaisesRegex(ValueError, "responses changed"),
            ):
                self.compare(digests)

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
        for i, order in enumerate(("ab", "ba")):
            for j, arm in enumerate(order):
                row = report["pairs"][i][arm]["search"]
                self.assertEqual(row["elapsed_ns"], [(2 * i + j + 1) * 1000])
        with self.assertRaisesRegex(ValueError, "responses changed"):
            self.compare("aaab")
