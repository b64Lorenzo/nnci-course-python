import csv
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from A2assignment import perceptron_minover as minover
from A2assignment import runs


REPOSITORY = Path(__file__).resolve().parents[1]


class MinoverTests(unittest.TestCase):
    def test_selects_the_example_with_the_lowest_margin(self):
        examples = [([1.0, 0.0], 1), ([0.0, 1.0], -1)]

        weights = minover.train_minover(examples, steps=2)

        self.assertEqual(weights, [0.5, -0.5])

    def test_keeps_updating_after_all_examples_are_correct(self):
        examples = [([1.0, 0.0], 1), ([1.0, 1.0], 1)]

        after_one_step = minover.train_minover(examples, steps=1)
        after_two_steps = minover.train_minover(examples, steps=2)

        self.assertEqual(after_one_step, [0.5, 0.0])
        self.assertGreater(minover.minimum_stability(examples, after_one_step), 0.0)
        self.assertEqual(after_two_steps, [1.0, 0.0])

    def test_teacher_data_is_reproducible_and_labels_match_teacher(self):
        teacher, examples = minover.make_teacher_data(patterns=12, dimensions=4, seed=19)
        repeated_teacher, repeated_examples = minover.make_teacher_data(
            patterns=12, dimensions=4, seed=19
        )

        self.assertEqual((teacher, examples), (repeated_teacher, repeated_examples))
        self.assertAlmostEqual(sum(value * value for value in teacher), 4.0)
        for inputs, label in examples:
            potential = sum(weight * value for weight, value in zip(teacher, inputs))
            self.assertEqual(label, 1 if potential >= 0.0 else -1)

    def test_generalization_error_uses_teacher_student_angle(self):
        self.assertEqual(minover.generalization_error([1.0, 0.0], [1.0, 0.0]), 0.0)
        self.assertEqual(minover.generalization_error([1.0, 0.0], [-1.0, 0.0]), 1.0)
        self.assertAlmostEqual(minover.generalization_error([1.0, 0.0], [0.0, 1.0]), 0.5)

    def test_minimum_stability_is_normalized_by_weight_norm(self):
        examples = [([1.0, 0.0], 1), ([0.0, 1.0], -1)]

        stability = minover.minimum_stability(examples, [1.0, 2.0])

        self.assertAlmostEqual(stability, -2.0 / math.sqrt(5.0))

    def test_zero_step_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            minover.train_minover([([1.0], 1)], steps=0)


    def test_learning_curve_uses_required_alphas_and_fixed_step_budget(self):
        curve = getattr(runs, "learning_curve", None)
        self.assertTrue(callable(curve), "runs.learning_curve is missing")

        rows = curve(dimensions=4, datasets=10, nmax=1, seed=7)
        required_alphas = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]

        self.assertEqual([row["target_alpha"] for row in rows], required_alphas)
        self.assertEqual([row["P"] for row in rows], [1, 2, 4, 6, 8, 12, 16, 20])
        self.assertEqual([row["steps"] for row in rows], [row["nmax"] * row["P"] for row in rows])
        self.assertTrue(all(0.0 <= row["mean_generalization_error"] <= 1.0 for row in rows))
        self.assertEqual(rows, curve(dimensions=4, datasets=10, nmax=1, seed=7))

    def test_learning_curve_requires_assignment_minimum_of_ten_datasets(self):
        curve = getattr(runs, "learning_curve", None)
        self.assertTrue(callable(curve), "runs.learning_curve is missing")

        with self.assertRaisesRegex(ValueError, "at least 10"):
            curve(dimensions=4, datasets=9, nmax=1, seed=7)

    def test_cli_writes_all_learning_curve_rows_and_plot(self):
        with TemporaryDirectory(prefix="nnci-a2-") as temporary:
            output = Path(temporary) / "curve.csv"
            environment = {
                **os.environ,
                "MPLBACKEND": "Agg",
                "MPLCONFIGDIR": str(Path(temporary) / ".mplconfig"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(REPOSITORY),
            }
            result = subprocess.run(
                [sys.executable, "-m", "A2assignment.main", "--dimensions", "4",
                 "--datasets", "10", "--nmax", "1", "--seed", "19",
                 "--output", str(output)],
                cwd=Path(temporary),
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
            )

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with output.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 8)
            self.assertEqual(
                [int(row["steps"]) for row in rows],
                [int(row["nmax"]) * int(row["P"]) for row in rows],
            )
            self.assertTrue(output.with_suffix(".png").is_file())
            self.assertIn("|INFO|app|command started: assignment II", result.stderr)
            self.assertIn("|INFO|app|parameters: N=4, datasets=10, nmax=1, seed=19", result.stderr)
            self.assertIn("|INFO|app|command completed: assignment II", result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertIn("|INFO|app|Saved 8 alpha values (10 datasets each)", result.stderr)
            self.assertIn("|INFO|app|CSV output:", result.stderr)
            self.assertIn("curve.csv", result.stderr)
            self.assertIn("|INFO|app|Plot output:", result.stderr)
            self.assertIn("curve.png", result.stderr)

            log_files = list((Path(temporary) / "logs").glob("*/run.log"))
            self.assertEqual(len(log_files), 1)
            log_text = log_files[0].read_text(encoding="utf-8")
            self.assertIn("command started: assignment II", log_text)
            self.assertIn("Saved 8 alpha values (10 datasets each)", log_text)
            self.assertIn("CSV output:", log_text)
            self.assertIn("Plot output:", log_text)
            self.assertIn("command completed: assignment II", log_text)

    def test_cli_rejects_fewer_than_ten_datasets_before_writing(self):
        with TemporaryDirectory(prefix="nnci-a2-") as temporary:
            output = Path(temporary) / "curve.csv"
            result = subprocess.run(
                [sys.executable, "-m", "A2assignment.main", "--datasets", "9",
                 "--output", str(output)],
                cwd=REPOSITORY,
                env={**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
                timeout=30,
            )

            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("at least 10", result.stderr)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".png").exists())


    def test_cli_rejects_output_path_that_collides_with_plot(self):
        with TemporaryDirectory(prefix="nnci-a2-") as temporary:
            for filename in ("curve.png", "curve.PNG"):
                with self.subTest(filename=filename):
                    output = Path(temporary) / filename
                    result = subprocess.run(
                        [sys.executable, "-m", "A2assignment.main", "--dimensions", "4",
                         "--datasets", "10", "--nmax", "1", "--output", str(output)],
                        cwd=REPOSITORY,
                        env={
                            **os.environ,
                            "MPLBACKEND": "Agg",
                            "MPLCONFIGDIR": str(Path(temporary) / ".mplconfig"),
                            "PYTHONDONTWRITEBYTECODE": "1",
                        },
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )

                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn("must not use a .png extension", result.stderr)
                    self.assertFalse(output.exists())


    def test_cli_rejects_output_and_plot_hard_linked_to_same_file(self):
        with TemporaryDirectory(prefix="nnci-a2-") as temporary:
            output = Path(temporary) / "curve.csv"
            plot = output.with_suffix(".png")
            sentinel = b"preserve existing output"
            output.write_bytes(sentinel)
            try:
                os.link(output, plot)
            except (NotImplementedError, OSError) as error:
                self.skipTest(f"hard links are unavailable in this temporary directory: {error}")

            result = subprocess.run(
                [sys.executable, "-m", "A2assignment.main", "--dimensions", "4",
                 "--datasets", "10", "--nmax", "1", "--output", str(output)],
                cwd=REPOSITORY,
                env={
                    **os.environ,
                    "MPLBACKEND": "Agg",
                    "MPLCONFIGDIR": str(Path(temporary) / ".mplconfig"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                capture_output=True,
                text=True,
                timeout=30,
            )

            self.assertEqual(output.read_bytes(), sentinel)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("same file", result.stderr)
            self.assertTrue(output.samefile(plot))


if __name__ == "__main__":
    unittest.main()
