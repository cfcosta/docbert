"""Run with the CPU PyTorch environment used by the model audit."""

import hashlib
import importlib.util
import io
import json
import struct
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "check_scores", Path(__file__).with_name("check-mcp-scores.py")
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Scores(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "data").mkdir()

    def index(self, bits):
        path = self.root / "data/plaid.idx"
        with path.open("wb") as f:
            f.write(struct.pack("<8sIIIIIQ", b"PLAIDIDX", 3, 3, bits, 2, 1, 2))
            f.write(struct.pack("<6f", 1, 0, 0, 0, 0, 1))
            buckets = 1 << bits
            f.write(struct.pack(f"<{buckets - 1}f", *range(buckets - 1)))
            f.write(struct.pack(f"<{buckets}f", *range(buckets)))
            f.write(struct.pack("<2Q2I3I", 78, 15, 1, 2, 0, 1, 1))
            size = (bits * 3 + 7) // 8
            for value in (0, 0, (1 << bits) | (buckets - 1) << (bits * 3)):
                f.write((value % (1 << (size * 8))).to_bytes(size, "little"))
        return path

    def test_independent_unpacker_and_negative_maxima(self):
        for bits in (1, 2, 4, 8):
            ids, lengths, rows = audit.decode(self.index(bits))
            self.assertEqual(ids.tolist(), [78, 15])
            self.assertEqual(lengths.tolist(), [1, 2])
            torch.testing.assert_close(rows[2], torch.tensor([0, 0.5**0.5, 0.5**0.5]))
            queries = [torch.tensor([[-2.0, -1.0, -1.0]]), torch.eye(3)]
            a, b = audit.maxsim(rows, lengths, queries)
            self.assertEqual(a.tolist(), [-2, -1])
            self.assertAlmostEqual(b[1], 1 + 0.5**0.5, places=6)

    def test_exports_compare_every_byte_including_the_final_block(self):
        first = bytes(1024 * 1024)
        data = first + b"\x00"
        self.assertEqual(
            audit.compare_exports(io.BytesIO(data), io.BytesIO(data)),
            {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()},
        )
        for modified in (first, data + b"\x00", first + b"\x01"):
            with self.assertRaisesRegex(ValueError, "different CUDA exports"):
                audit.compare_exports(io.BytesIO(data), io.BytesIO(modified))
        with self.assertRaisesRegex(ValueError, "empty CUDA export"):
            audit.compare_exports(io.BytesIO(), io.BytesIO())

    def test_error_percentiles_weight_every_chunk_including_zeroes(self):
        counts = Counter()
        for values in ([0.0] * 50, [2.0**-20] * 49 + [2.0**-15]):
            measured = torch.tensor(values).numpy()
            audit.check_errors(measured * 0, measured, counts)
        self.assertEqual(
            audit.error_summary(counts),
            {
                "samples": 100,
                "p50": 2.0**-21,
                "p99": 2.0**-20,
                "p100": 2.0**-15,
                "frequencies": [[0.0, 50], [2.0**-20, 49], [2.0**-15, 1]],
            },
        )
        counts[0.0] += 1
        self.assertEqual(audit.error_summary(counts)["p50"], 0.0)
        self.assertEqual(audit.error_summary(Counter({0.0: 1}))["p99"], 0.0)

    def test_shared_owner_ranking_and_mutations(self):
        self.index(2)
        info = {
            "dtype": "bf16",
            "chunk_ids": [78, 15],
            "owners": [[5, 2], [2, 1]],
            "documents": [[5, "x", "five.md"], [1, "x", "one.md"], [2, "x", "two.md"]],
        }
        row = {"key": "q", "query": [1, 0, 0], "full": [1, 0], "shortlist": [[1, 0]]}

        def verify(data, order=None):
            reports = [
                {"responses": {"semantic_search": {"ranked": {"q": names}}}}
                for names in (["one", "two"], order or ["two", "five", "one"])
            ]
            return audit.verify(
                io.StringIO(json.dumps(info) + "\n" + json.dumps(data)),
                self.root,
                {"collection": "x", "dtype": "bf16", "index": "test"},
                dict.fromkeys(("one", "two", "five")),
                {"q": ["two"]},
                reports,
            )

        result = verify(row)
        self.assertEqual(
            result["query_sha256"],
            hashlib.sha256(struct.pack("<I3f", 1, 1, 0, 0)).hexdigest(),
        )
        self.assertEqual(result["max_abs_cpu_cuda"], 0)
        errors = result["absolute_errors"]
        self.assertEqual(errors["cpu_cuda"]["frequencies"], [[0.0, 2]])
        self.assertEqual(errors["shortlist_full_cuda"]["frequencies"], [[0.0, 1]])
        with self.assertRaisesRegex(ValueError, "ranking"):
            verify(row, ["five", "two", "one"])
        for mutation in (
            {"full": [1, 0.01]},
            {"shortlist": [[1, 1]]},
            {"full": [float("nan"), 0]},
            {"shortlist": [[-1, 0]]},
        ):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                verify({**row, **mutation})
