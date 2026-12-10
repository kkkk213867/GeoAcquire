"""Small deterministic checks for the actual fixed-sequence implementation."""

import unittest
import numpy as np
from experiments.betting_benchmark import betting_log_evalue, certify
from geoacquire.routing import bounded_losses, budget_threshold


class RiskTests(unittest.TestCase):
    def test_bounded_losses(self):
        loss = bounded_losses("regression", np.array([-10., 0., 10.]), np.zeros(3), 2.)
        np.testing.assert_array_equal(loss, [1., 0., 1.])

    def test_evidence_direction(self):
        self.assertGreater(betting_log_evalue(np.full(300, -.2), .05), np.log(20))
        self.assertLess(betting_log_evalue(np.full(300, .2), .05), np.log(20))

    def test_stops_at_first_failure(self):
        def candidate(name, budget, excess):
            return {"policy": name, "budget_target": budget, "cost": budget,
                    "loss": np.full(300, excess), "reference_loss": np.zeros(300)}
        candidates = [candidate("Always_SCAGE", 1., 0.), candidate("reject", .5, .5), candidate("later_pass", 0., -.5)]
        selected, detail = certify(candidates, .05, .05, "betting_fixed_sequence")
        self.assertEqual(selected, 0)
        self.assertEqual(detail.certified.tolist(), [True, False, False])

    def test_always_geometry_fallback(self):
        self.assertTrue(np.isposinf(budget_threshold(np.array([0., 1.]), 0.)))
        self.assertTrue(np.isneginf(budget_threshold(np.array([0., 1.]), 1.)))


if __name__ == "__main__":
    unittest.main()
