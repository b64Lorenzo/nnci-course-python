import unittest
from random import Random

from A2assignment.bonus_algorithms import train_adatron


class NoiseStudyTests(unittest.TestCase):
    def test_flip_mask_matches_independent_bernoulli_trials(self):
        from A2assignment.bonus_runs import flip_labels

        clean = [([float(i), 1.0], 1 if i % 2 else -1) for i in range(12)]
        rng = Random(31)
        flip = [rng.random() < 0.25 for _ in clean]
        expected = [(features, -label if change else label)
                    for (features, label), change in zip(clean, flip)]
        got, count = flip_labels(clean, 0.25, 31)
        self.assertEqual((got, count), (expected, sum(flip)))
        self.assertTrue(0 < count < len(clean))
        self.assertEqual(clean[0][1], -1)
        self.assertEqual(flip_labels(clean, 0.0, 31), (clean, 0))
        with self.assertRaises(ValueError):
            flip_labels(clean, 0.5, 31)

    def test_soft_adatron_saturates_opposite_labels_without_divergence(self):
        cap = 1e-8  # Smaller than the numerical KKT tolerance.
        examples = [([1.0], 1), ([1.0], -1)]
        run = train_adatron(examples, 20, strength_cap=cap, tolerance=1e-6, patience=2)
        self.assertEqual(run.embedding_strengths, [cap, cap])
        self.assertEqual(run.weights, [0.0])
        self.assertTrue(run.converged)
        self.assertEqual(run.history[-1]['kkt_residual'], 0.0)

    def test_noise_comparison_covers_all_alphas_and_records_the_clean_teacher_error(self):
        from A2assignment.bonus_runs import noisy_comparison

        rows = noisy_comparison(4, 10, 2, 55, noise_levels=(0.0, 0.25))
        self.assertEqual(len(rows), 8 * 2 * 2)
        self.assertEqual({row['alpha'] for row in rows}, {0.25, 0.5, 1, 1.5, 2, 3, 4, 5})
        self.assertEqual({row['method'] for row in rows}, {'minover', 'soft_adatron'})
        self.assertEqual(rows, noisy_comparison(4, 10, 2, 55, noise_levels=(0.0, 0.25)))
        for row in rows:
            self.assertEqual(row['steps'], 2 * row['P'])
            self.assertTrue(0.0 <= row['mean_clean_teacher_error'] <= 1.0)
            if row['noise'] == 0.0:
                self.assertEqual(row['observed_flip_rate'], 0.0)
        for rate in (0.0, 0.25):
            at_rate = [r for r in rows if r['noise'] == rate]
            for i in range(0, len(at_rate), 2):
                self.assertEqual(at_rate[i]['observed_flip_rate'], at_rate[i+1]['observed_flip_rate'])
