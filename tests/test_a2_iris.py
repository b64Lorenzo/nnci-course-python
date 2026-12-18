import csv
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import unittest


class IrisStudyTests(unittest.TestCase):
    def test_reads_both_course_subsets_in_the_documented_order(self):
        from A2assignment.iris import load_iris

        with TemporaryDirectory() as folder:
            self.write_iris_fixture(Path(folder))
            datasets = load_iris(folder)
        self.assertEqual(list(datasets), ['setosa_vs_versicolor', 'versicolor_vs_virginica'])
        for examples in datasets.values():
            self.assertEqual([label for _, label in examples], [-1] * 50 + [1] * 50)
            self.assertTrue(all(len(features) == 4 for features, _ in examples))

    def test_rejects_malformed_course_data(self):
        from A2assignment.iris import load_iris

        with TemporaryDirectory() as folder:
            d = Path(folder)
            self.write_iris_fixture(d)
            (d / 'class23centered.csv').write_text('0,1,2,NaN\n' * 100, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'class23centered.csv'):
                load_iris(d)

    def test_pocket_keeps_a_better_earlier_iterate(self):
        from A2assignment.bonus_algorithms import train_pocket

        # First visit is a positive, later visits include its contradictory twin.
        examples = [([1.0], 1), ([-1.0], -1), ([1.0], -1)]
        weights, steps = train_pocket(examples, max_steps=9, seed=1)
        self.assertEqual(steps, 9)
        self.assertEqual(weights, [1.0])

    def test_iris_experiment_reports_margin_bound_and_disjoint_holdout(self):
        from A2assignment.iris import iris_experiment, load_iris

        with TemporaryDirectory() as folder:
            self.write_iris_fixture(Path(folder))
            datasets = load_iris(folder)
        fits, observations = iris_experiment(datasets, 12, 21)
        self.assertEqual(len(fits), 8)
        self.assertEqual(len(observations), 800)
        grouped = {(r['subset'], r['scope'], r['method']): r for r in fits}
        atomic = 'setosa_vs_versicolor'
        for method in ('minover', 'adatron'):
            full = grouped[atomic, 'full', method]
            self.assertEqual(full['train_nonpositive_count'], 0)
            self.assertAlmostEqual(full['train_minimum_stability'], 2.0)
            self.assertAlmostEqual(full['maximum_stability_upper_bound'], 2.0)
        for fit in fits:
            if fit['scope'] != 'holdout':
                self.assertIsNone(fit['test_nonpositive_count'])
                continue
            related = [r for r in observations if (r['subset'], r['scope'], r['method']) ==
                       (fit['subset'], fit['scope'], fit['method'])]
            train = [r['sample'] for r in related if r['partition'] == 'train']
            test = [r['sample'] for r in related if r['partition'] == 'test']
            self.assertEqual((len(train), len(test)), (80, 20))
            self.assertFalse(set(train) & set(test))
            self.assertEqual(sum(idx <= 50 for idx in test), 10)
            center = mean(datasets[fit['subset']][i-1][0][0] for i in train)
            self.assertAlmostEqual(fit['center_1'], center)

    @staticmethod
    def write_iris_fixture(folder):
        first = [[-2.0, 0.0, 0.0, 0.0]] * 50 + [[2.0, 0.0, 0.0, 0.0]] * 50
        second = [[float(i % 5) - 2, 0.0, 0.0, 0.0] for i in range(100)]
        for name, rows in (('class12centered.csv', first), ('class23centered.csv', second)):
            with (folder / name).open('w', encoding='utf-8', newline='') as stream:
                csv.writer(stream).writerows(rows)
