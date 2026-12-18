import unittest

from A2assignment.bonus_runs import rosenblatt_comparison


class RosenblattComparisonTests(unittest.TestCase):
    def test_comparison_uses_the_required_alpha_grid_and_common_budget(self):
        rows = rosenblatt_comparison(
            dimensions=4,
            datasets=10,
            nmax=2,
            seed=31,
        )

        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0]["target_alpha"], 0.25)
        self.assertEqual(rows[0]["P"], 1)
        self.assertEqual(rows[0]["steps"], 2)
        self.assertLessEqual(rows[0]["rosenblatt_mean_presentations"], 2)
        self.assertIn("minover_mean_generalization_error", rows[0])
        self.assertIn("rosenblatt_mean_generalization_error", rows[0])
        self.assertIn("paired_mean_error_difference", rows[0])

    def test_comparison_is_reproducible(self):
        first = rosenblatt_comparison(4, 10, 2, 31)
        second = rosenblatt_comparison(4, 10, 2, 31)

        self.assertEqual(first, second)

    def test_comparison_enforces_assignment_dataset_minimum(self):
        with self.assertRaises(ValueError):
            rosenblatt_comparison(4, 9, 2, 31)


if __name__ == "__main__":
    unittest.main()
