"""Tests for answer-token slicing and repeated forwards."""

import unittest

from icl_depth_pruning.probe import score_layer_probe


class ProbeTests(unittest.TestCase):
    def test_only_answer_prediction_rows_are_scored(self):
        calls = []
        # Four input positions; gold answer occupies final two tokens.
        full = [[0.0, 0.0], [0.0, 0.0], [6.0, 0.0], [0.0, 6.0]]
        # Ablation differs only on prompt-only rows. Both rows predicting the
        # two answer tokens (positions 1 and 2) remain identical.
        ablated = [[8.0, 0.0], [0.0, 0.0], [6.0, 0.0], [0.0, 6.0]]
        def forward(tokens, layer):
            calls.append(layer)
            return full if layer is None else ablated
        score = score_layer_probe(forward, [[10, 11, 12, 13]], [2], 1)
        self.assertAlmostEqual(score, 0.0, places=14)
        self.assertEqual(calls, [None, 1])

    def test_answer_distribution_difference_is_measured(self):
        def forward(tokens, layer):
            if layer is None:
                return [[0, 0], [0, 0], [5, 0], [5, 0]]
            return [[0, 0], [0, 0], [0, 5], [0, 5]]
        score = score_layer_probe(forward, [[1, 2, 3, 4]], [2], 0)
        self.assertGreater(score, 0.1)


if __name__ == "__main__":
    unittest.main()
