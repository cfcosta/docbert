"""Run with python -m unittest discover -s scripts -p test_scifact.py."""

import math
import unittest

import torch
from scifact import metrics, replay_metrics, scores


class RetrievalTest(unittest.TestCase):
    def test_chunked_scoring_preserves_negative_maxima_and_ragged_lengths(self):
        # Include several unequal query and document batches. Padding on a
        # document would otherwise replace every negative match with zero.
        batches, outputs = [], {}
        queries, docs = [], []
        rng = torch.Generator().manual_seed(37)
        for name, lengths in [
            ("q0", [2, 5]),
            ("q1", [1]),
            ("d0", [3, 1]),
            ("d1", [2, 4, 7]),
        ]:
            query = name.startswith("q")
            vectors = torch.rand(len(lengths), max(lengths), 8, generator=rng)
            if not query:
                vectors.neg_()
            for row, length in zip(vectors, lengths, strict=True):
                row[length:].zero_()
                (queries if query else docs).append(row[:length])
            outputs[name] = vectors
            outputs[name + ".lengths"] = torch.tensor(lengths)
            batches.append({"name": name, "query": query})
        expected = torch.tensor(
            [
                [sum(max(float(q @ d) for d in doc) for q in question) for doc in docs]
                for question in queries
            ]
        )
        self.assertTrue((expected < 0).all())
        torch.testing.assert_close(scores(outputs, outputs, batches), expected)

    def test_rank_change_ties_and_multiple_judgments(self):
        docs = [str(i) for i in range(101)]
        workload = {"queries": ["q"], "documents": docs, "judgments": {"q": ["0", "1"]}}
        reference = -torch.arange(101, dtype=torch.float32).unsqueeze(0)
        reference[0, 1] = 0.0  # Corpus order breaks the tie.
        candidate = reference.clone()
        candidate[0, 0] = -101.0
        result = metrics(workload, reference, candidate)
        self.assertEqual(result["reference"]["ndcg10"], 1.0)
        self.assertAlmostEqual(
            result["candidate"]["ndcg10"], 1 / (1 + 1 / math.log2(3))
        )
        self.assertEqual(result["candidate"]["recall100"], 0.5)
        self.assertEqual(result["candidate"]["recall10"], 0.5)
        self.assertEqual(result["overlap10"], 0.9)
        self.assertEqual(result["changed"][0]["before"], "0")
        self.assertEqual(result["changed"][0]["after"], "1")
        candidate[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            metrics(workload, reference, candidate)

    def test_replay_checks_order_and_includes_missing_hits(self):
        workload = {
            "queries": ["a", "b"],
            "documents": [str(i) for i in range(100)],
            "judgments": {"a": ["1", "2"], "b": ["2"]},
        }
        rows = [[(i, 0) for i in range(100)] for _ in range(2)]
        top10 = [[(2, 0x3F800000)], []]
        report = replay_metrics(workload, rows, top10, rows)
        self.assertEqual(report["exhaustive"]["recall100"], 1.0)
        short = report["top10"]
        self.assertEqual(short["recall10"], 0.25)
        self.assertEqual(short["top1_changes"], 2)
        self.assertEqual(short["max_shared_score_delta"], 1.0)
        self.assertEqual(short["empty"], 1)
        for hits in [
            [(1, 0), (0, 0)],
            [(0, 0), (0, 0)],
            [(1, 0x7F800000)],
            [(1, 0), (2, 0x3F800000)],
        ]:
            with self.assertRaises(ValueError):
                replay_metrics(workload, rows, [hits, []], rows)
