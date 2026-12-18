"""Independent tests for the method's scoring and selection rules."""

import math
import unittest

from icl_depth_pruning.selection import (
    block_influence,
    jensen_shannon_logits,
    mean_probe_damage,
    select_layers,
    select_two_towers,
)


class SelectionTests(unittest.TestCase):
    def test_block_influence_matches_one_minus_cosine(self):
        self.assertAlmostEqual(block_influence([1, 0], [3, 4]), 0.4)

    def test_js_is_zero_for_identical_distributions_and_symmetric(self):
        a, b = [2.0, -1.0, 0.5], [-0.5, 1.5, 0.0]
        self.assertAlmostEqual(jensen_shannon_logits(a, a), 0.0, places=14)
        self.assertAlmostEqual(jensen_shannon_logits(a, b), jensen_shannon_logits(b, a), places=14)
        self.assertGreater(jensen_shannon_logits(a, b), 0)
        self.assertLessEqual(jensen_shannon_logits(a, b), math.log(2) + 1e-14)

    def test_mean_probe_averages_answer_token_divergences(self):
        rows_a = [[5, 0], [0, 5]]
        rows_b = [[0, 5], [5, 0]]
        self.assertAlmostEqual(mean_probe_damage(rows_a, rows_b), jensen_shannon_logits(rows_a[0], rows_b[0]))

    def test_two_stage_selection_uses_pool_then_probe_and_is_deterministic(self):
        present = {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4, 4: 0.5, 5: 0.6}
        probe = {0: 0.7, 1: 0.6, 2: 0.2, 3: 0.1, 4: 0.0, 5: 0.0}
        # T=2 gives the 4 smallest-present-damage candidates {0,1,2,3};
        # ICL damage then retains 2,3. Lower-probe layers outside the pool stay out.
        self.assertEqual(select_layers(present, probe, 2), [2, 3])

    def test_tower_selection_runs_independently_for_each_tower(self):
        scores = {
            "vision": ({0: 0.2, 1: 0.1}, {0: 0.1, 1: 0.3}),
            "language": ({0: 0.1, 1: 0.2}, {0: 0.4, 1: 0.1}),
        }
        self.assertEqual(select_two_towers(scores, 1), {"vision": [0], "language": [1]})

    def test_invalid_budget_rejected(self):
        with self.assertRaises(ValueError):
            select_layers({0: 1.0}, {0: 0.0}, 0)


if __name__ == "__main__":
    unittest.main()
