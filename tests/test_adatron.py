import unittest

from A2assignment.bonus_algorithms import train_adatron


class AdaTronTests(unittest.TestCase):
    def test_one_coordinate_update_matches_the_embedding_equations(self):
        run = train_adatron(
            [([1.0, 0.0], 1)],
            max_steps=1,
            check_interval=1,
        )

        self.assertEqual(run.embedding_strengths, [2.0])
        self.assertEqual(run.weights, [1.0, 0.0])
        self.assertEqual(run.steps, 1)
        self.assertFalse(run.converged)

    def test_detects_the_single_pattern_fixed_point(self):
        run = train_adatron(
            [([1.0, 0.0], 1)],
            max_steps=10,
            check_interval=1,
            tolerance=1e-12,
            patience=1,
        )

        self.assertTrue(run.converged)
        self.assertEqual(run.steps, 2)
        self.assertEqual(run.history[-1]["kkt_residual"], 0.0)

    def test_rejects_a_learning_rate_outside_the_coordinate_stability_bound(self):
        with self.assertRaises(ValueError):
            train_adatron(
                [([1.0, 0.0], 1)],
                max_steps=1,
                learning_rate=4.0,
            )

    def test_reports_budget_exhaustion_without_claiming_convergence(self):
        run = train_adatron(
            [([1.0, 0.0], 1)],
            max_steps=1,
            check_interval=1,
        )

        self.assertFalse(run.converged)
        self.assertEqual(run.steps, 1)
        self.assertEqual(len(run.history), 1)


if __name__ == "__main__":
    unittest.main()
