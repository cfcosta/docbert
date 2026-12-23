"""Run with the CPU PyTorch environment used by the model audit."""

import importlib.util
import io
import json
import struct
import tempfile
import unittest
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

        self.assertEqual(verify(row)["max_abs_cpu_cuda"], 0)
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
