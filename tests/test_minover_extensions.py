import unittest

from A2assignment.perceptron_minover import (
    train_minover,
    train_minover_run,
    train_minover_with_stopping,
)


class MinoverStoppingTests(unittest.TestCase):
    def test_stops_after_the_margin_system_is_stable_for_the_patience_window(self):
        examples = [([1.0, 0.0], 1)]

        result = train_minover_with_stopping(
            examples,
            max_steps=20,
            check_interval=1,
            tolerance=1e-12,
            patience=2,
        )

        self.assertTrue(result.converged)
        self.assertEqual(result.steps, 3)
        self.assertEqual(result.embedding_strengths, [3])
        self.assertEqual(result.weights, [1.5, 0.0])
        self.assertEqual(len(result.history), 3)

    def test_requires_a_full_training_pass_between_checks(self):
        examples = [([1.0, 0.0], 1), ([0.0, 1.0], -1)]

        with self.assertRaisesRegex(ValueError, "at least the pattern count"):
            train_minover_with_stopping(examples, max_steps=10, check_interval=1)

    def test_reports_budget_exhaustion_without_claiming_convergence(self):
        examples = [([1.0, 0.0], 1)]

        result = train_minover_with_stopping(
            examples,
            max_steps=2,
            check_interval=1,
            tolerance=1e-12,
            patience=2,
        )

        self.assertFalse(result.converged)
        self.assertEqual(result.steps, 2)

    def test_records_the_plateau_without_ending_the_fixed_budget(self):
        examples = [([1.0, 0.0], 1)]

        result = train_minover_with_stopping(
            examples,
            max_steps=5,
            check_interval=1,
            tolerance=1e-12,
            patience=2,
            stop_when_stable=False,
        )

        self.assertTrue(result.converged)
        self.assertEqual(result.steps, 5)
        self.assertEqual(len(result.history), 5)

    def test_fixed_budget_run_exposes_embedding_strengths(self):
        run = train_minover_run([([1.0, 0.0], 1)], steps=3)

        self.assertEqual(run.weights, [1.5, 0.0])
        self.assertEqual(run.embedding_strengths, [3])
        self.assertEqual(run.steps, 3)
        self.assertFalse(run.converged)

    def test_existing_training_function_still_returns_weights(self):
        weights = train_minover([([1.0, 0.0], 1)], steps=3)

        self.assertEqual(weights, [1.5, 0.0])


if __name__ == "__main__":
    unittest.main()
