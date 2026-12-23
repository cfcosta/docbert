"""Regression tests for pooled latency summaries."""

import math
import unittest

from latency import percentiles_ms


class Percentiles(unittest.TestCase):
    def test_nearest_rank_and_max_are_distinct_at_100_calls(self):
        self.assertEqual(
            percentiles_ms((n * 1_000_000 for n in range(100, 0, -1)), ns=True),
            {"samples": 100, "p50_ms": 50.5, "p99_ms": 99, "p100_ms": 100},
        )
        self.assertEqual(percentiles_ms(range(1, 102))["p99_ms"], 100)
        self.assertEqual(percentiles_ms(range(1, 201))["p99_ms"], 198)

    def test_small_samples_and_outliers(self):
        self.assertEqual(
            percentiles_ms([3.5]),
            {"samples": 1, "p50_ms": 3.5, "p99_ms": 3.5, "p100_ms": 3.5},
        )
        values = [3.5] * 199 + [100]
        self.assertEqual(percentiles_ms(values)["p99_ms"], 3.5)
        self.assertEqual(percentiles_ms(values)["p100_ms"], 100)

    def test_invalid_sample_cannot_hide_behind_a_valid_median(self):
        for values in [
            [],
            *([1, v, 2] for v in (True, -1, 0, math.nan, math.inf, "1")),
        ]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                percentiles_ms(values)
