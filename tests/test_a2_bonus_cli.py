import csv
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

import test_a2_iris


REPO = Path(__file__).resolve().parents[1]
FIGURES = {
    'rosenblatt_comparison.png', 'convergence.png', 'histograms.png',
    'noise_learning.png', 'iris_holdout.png', 'iris_stability.png',
}


class BonusCommandTests(unittest.TestCase):
    def run_bonus(self, source, output):
        env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1',
               'PYTHONPATH': str(REPO)}
        return subprocess.run(
            [sys.executable, '-m', 'A2assignment.bonus', '--iris-dir', str(source),
             '--output-dir', str(output), '--dimensions', '4', '--datasets', '10',
             '--nmax', '3', '--convergence-nmax', '4', '--study-alpha', '0.5', '--histogram-datasets', '12',
             '--iris-nmax', '3', '--seed', '18'], cwd=source, env=env,
            capture_output=True, text=True, timeout=40,
        )

    def test_bonus_command_creates_the_study_tables_and_plots(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary)
            test_a2_iris.IrisStudyTests.write_iris_fixture(source)
            output = source / 'diagnostics'
            result = self.run_bonus(source, output)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout, '')
            logs = list(source.glob('logs/*/run.log'))
            self.assertEqual(len(logs), 1)
            log_line = logs[0].read_text(encoding='utf-8').strip()
            self.assertIn(log_line, result.stderr.splitlines())
            self.assertRegex(log_line, r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\|INFO\|bonus\|')
            self.assertIn('Saved A2 bonus tables and diagnostic figures in ', log_line)
            self.assertTrue(log_line.endswith(str(output).replace('\\', '\\\\')))
            expected_rows = {'rosenblatt_comparison.csv': 8, 'convergence.csv': 80,
                             'early_stopping.csv': 10, 'noise_learning.csv': 48,
                             'iris_models.csv': 8, 'iris_stabilities.csv': 800}
            self.assertEqual({p.name for p in output.iterdir()},
                             set(expected_rows) | FIGURES | {'histogram_samples.csv', 'run_provenance.json'})
            for name, count in expected_rows.items():
                self.assertEqual(len(self.rows(output/name)), count, name)
            hist = self.rows(output/'histogram_samples.csv')
            minover = [r for r in hist if r['method'] == 'minover']
            self.assertEqual(len(minover), 12 * 2)
            self.assertEqual(sum(int(r['embedding_strength']) for r in minover), 12 * 2 * 3)

            provenance = json.loads((output/'run_provenance.json').read_text(encoding='utf-8'))
            self.assertEqual(provenance['schema_version'], 2)
            implementation = provenance['implementation']
            revision = subprocess.run(
                ['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                check=True, capture_output=True, text=True,
            ).stdout.strip()
            status = subprocess.run(
                ['git', '-C', str(REPO), 'status', '--porcelain', '--untracked-files=all'],
                check=True, capture_output=True, text=True,
            ).stdout
            self.assertEqual(implementation['git_revision'], revision)
            self.assertEqual(implementation['working_tree_dirty'], bool(status.strip()))
            expected_sources = sorted(
                path.relative_to(REPO).as_posix()
                for package in ('A1assignment', 'A2assignment')
                for path in (REPO/package).rglob('*.py')
            ) + ['logger.py']
            source_records = implementation['source_files']
            self.assertEqual([item['path'] for item in source_records], expected_sources)
            for item in source_records:
                content = (REPO/item['path']).read_bytes()
                self.assertEqual(item['size_bytes'], len(content))
                self.assertEqual(item['sha256'], hashlib.sha256(content).hexdigest())
            self.assertEqual(provenance['command_argv'][0], provenance['software']['executable'])
            self.assertEqual(provenance['command_argv'][1:3], ['-m', 'A2assignment.bonus'])
            for option, expected in (
                ('--iris-dir', str(source)),
                ('--output-dir', str(output)),
                ('--dimensions', '4'),
                ('--datasets', '10'),
                ('--nmax', '3'),
                ('--seed', '18'),
            ):
                command = provenance['command_argv']
                self.assertEqual(command[command.index(option) + 1], expected)
            self.assertEqual(provenance['parameters']['seed'], 18)
            self.assertEqual(provenance['parameters']['histogram_datasets'], 12)
            self.assertEqual(provenance['software']['python'], sys.version.split()[0])
            self.assertEqual(provenance['software']['numpy'], version('numpy'))
            self.assertEqual(provenance['software']['matplotlib'], version('matplotlib'))
            inputs = {Path(item['path']).name: item for item in provenance['inputs']}
            self.assertEqual(set(inputs), {'class12centered.csv', 'class23centered.csv'})
            for name, item in inputs.items():
                content = (source/name).read_bytes()
                self.assertEqual(item['size_bytes'], len(content))
                self.assertEqual(item['sha256'], hashlib.sha256(content).hexdigest())

            for name in FIGURES:
                with Image.open(output/name) as image:
                    self.assertEqual(image.format, 'PNG')
                    self.assertGreater(image.width, 500)
                    image.verify()

    def test_keeps_existing_output_intact(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'diagnostics'
            output.mkdir()
            note = output / 'sentinel.txt'
            note.write_text('leave me alone', encoding='utf-8')
            result = self.run_bonus(root, output)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn('output directory already exists', result.stderr.lower())
            self.assertEqual(note.read_text(encoding='utf-8'), 'leave me alone')
            self.assertEqual(list(output.iterdir()), [note])

    def test_missing_iris_data_does_not_create_output(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'diagnostics'
            result = self.run_bonus(root, output)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn('class12centered.csv', result.stderr)
            self.assertFalse(output.exists())
            self.assertNotIn('Saved A2 bonus', result.stdout + result.stderr)

    def test_histogram_axes_use_probabilities_not_invisible_raw_counts(self):
        from A2assignment.bonus_plots import _histograms
        import matplotlib.pyplot as plt

        rows = [dict(method='minover', separated=True, stability=0.5,
                     embedding_strength=10, N=2, P=1, datasets=20)] * 20
        figure = _histograms(rows)
        try:
            self.assertLessEqual(figure.axes[0].get_ylim()[1], 1.1)
        finally:
            plt.close(figure)

    @staticmethod
    def rows(path):
        with path.open(newline='', encoding='utf-8') as stream:
            return list(csv.DictReader(stream))
