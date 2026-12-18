import unittest

from A2assignment.perceptron_minover import (
    make_teacher_data,
    train_minover_run,
    train_minover_with_stopping,
)


class BonusStudyTests(unittest.TestCase):
    def test_histogram_keeps_each_patterns_stability_at_the_fixed_budget(self):
        from random import Random
        from math import hypot

        from A2assignment.bonus_runs import collect_histogram_samples

        samples = collect_histogram_samples(4, 0.5, 3, 5, seed=10)
        rng = Random(10)
        expected = []
        for _ in range(3):
            _, examples = make_teacher_data(2, 4, rng.getrandbits(64))
            weights = train_minover_run(examples, 10).weights
            expected.extend(label * sum(w*x for w, x in zip(weights, features)) / hypot(*weights)
                            for features, label in examples)
        self.assertEqual(len(samples['stabilities']), 6)
        for actual, value in zip(samples['stabilities'], expected):
            self.assertAlmostEqual(actual, value)

    def test_convergence_uses_paired_data_and_retains_fixed_budget_reference(self):
        from A2assignment.bonus_runs import compare_convergence

        trace, final = compare_convergence(4, 0.25, 2, 10, seed=14)
        self.assertEqual(len(trace), 2 * 2 * 10)
        self.assertEqual(len(final), 2)
        for i, row in enumerate(final, 1):
            self.assertEqual(row['trial'], i)
            self.assertTrue(row['minover_plateau'])
            self.assertLess(row['minover_stop_steps'], row['fixed_steps'])
            self.assertAlmostEqual(row['minover_stop_stability'], row['minover_fixed_stability'])
            self.assertLessEqual(row['adatron_stop_steps'], row['fixed_steps'])
            self.assertAlmostEqual(row['common_stability_target'], 0.99 * row['minover_fixed_stability'])
            self.assertEqual(row['minover_steps_to_target'], 1)
            self.assertEqual(row['adatron_steps_to_target'], 1)
        for trial in (1, 2):
            for name in ('minover', 'adatron'):
                rows = [r for r in trace if r['trial'] == trial and r['method'] == name]
                self.assertEqual([r['steps'] for r in rows], list(range(1, 11)))
                self.assertGreater(rows[-1]['minimum_stability'], 0.0)

    def test_vectorized_minover_matches_the_list_implementation(self):
        _, gaussian = make_teacher_data(12, 4, seed=77)
        tied = [([2.0, 0.0], 1), ([-1.0, -2.0], -1), ([1.5, -1.0], 1)]
        for examples in (gaussian, tied):
            for steps in (1, 2, 3, 10, 87):
                with self.subTest(steps=steps, patterns=len(examples)):
                    run = train_minover_run(examples, steps, vectorized=True)
                    self.assertEqual(run, train_minover_run(examples, steps))

    def test_vectorized_minover_keeps_the_stopping_trace(self):
        examples = [([1.0, 0.0], 1)]
        options = dict(max_steps=20, check_interval=1, patience=3)
        run = train_minover_with_stopping(examples, vectorized=True, **options)
        self.assertEqual(run, train_minover_with_stopping(examples, **options))
        self.assertEqual(run.steps, 4)
