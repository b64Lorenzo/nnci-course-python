import unittest

from A2assignment.bonus_runs import collect_histogram_samples


class BonusHistogramTests(unittest.TestCase):
    def test_histograms_use_one_pattern_count_and_fixed_budget(self):
        samples = collect_histogram_samples(
            dimensions=4,
            alpha=0.5,
            datasets=5,
            nmax=3,
            seed=17,
        )

        self.assertEqual(samples["N"], 4)
        self.assertEqual(samples["P"], 2)
        self.assertEqual(samples["datasets"], 5)
        self.assertEqual(samples["steps_per_run"], 6)
        self.assertEqual(len(samples["minimum_stabilities"]), 5)
        self.assertEqual(len(samples["embedding_strengths"]), 10)
        self.assertEqual(sum(samples["embedding_strengths"]), 30)

    def test_histogram_samples_are_reproducible_for_a_fixed_seed(self):
        first = collect_histogram_samples(4, 0.5, 5, 3, 17)
        second = collect_histogram_samples(4, 0.5, 5, 3, 17)

        self.assertEqual(first, second)

    def test_histogram_parameters_must_be_positive(self):
        with self.assertRaises(ValueError):
            collect_histogram_samples(4, 0.5, 0, 3, 17)

        with self.assertRaises(ValueError):
            collect_histogram_samples(4, 0.5, 5, 0, 17)


if __name__ == "__main__":
    unittest.main()
