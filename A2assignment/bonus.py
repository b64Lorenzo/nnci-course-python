"""Run the optional Assignment II study diagnostics from the repository root."""

import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryDirectory

from A2assignment.bonus_runs import (
    collect_histogram_samples,
    compare_convergence,
    noisy_comparison,
    rosenblatt_comparison,
)
from A2assignment.iris import IRIS_SUBSETS, iris_experiment, load_iris
from A2assignment.main import positive_int
from logger import log


def positive_float(token):
    value = float(token)
    if not isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError('value must be positive and finite')
    return value


def _hash_file(path):
    digest = hashlib.sha256()
    size_bytes = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
            size_bytes += len(chunk)
    return {
        'path': str(path.resolve()),
        'sha256': digest.hexdigest(),
        'size_bytes': size_bytes,
    }


def _implementation_provenance():
    repository_root = Path(__file__).resolve().parents[1]
    source_paths = [
        path
        for package in ('A1assignment', 'A2assignment')
        for path in (repository_root / package).rglob('*.py')
    ]
    source_paths.append(repository_root / 'logger.py')
    source_paths.sort(key=lambda path: path.relative_to(repository_root).as_posix())

    source_files = []
    for path in source_paths:
        record = _hash_file(path)
        record['path'] = path.relative_to(repository_root).as_posix()
        source_files.append(record)

    try:
        revision = subprocess.run(
            ['git', '-C', str(repository_root), 'rev-parse', 'HEAD'],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ['git', '-C', str(repository_root), 'status', '--porcelain', '--untracked-files=all'],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        revision = None
        dirty = None
    else:
        dirty = bool(status.strip())

    return {
        'git_revision': revision,
        'working_tree_dirty': dirty,
        'source_files': source_files,
    }


def _run_provenance(args, argv=None):
    inputs = [
        _hash_file(args.iris_dir / filename)
        for filename, _, _, _ in IRIS_SUBSETS.values()
    ]
    parameters = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    if argv is not None:
        command_argv = [sys.executable, '-m', 'A2assignment.bonus', *argv]
    elif hasattr(sys, 'orig_argv') and sys.orig_argv:
        command_argv = [sys.executable, *sys.orig_argv[1:]]
    else:
        command_argv = [sys.executable, *sys.argv[1:]]
    return {
        'schema_version': 2,
        'command_argv': command_argv,
        'parameters': parameters,
        'inputs': inputs,
        'implementation': _implementation_provenance(),
        'software': {
            'python': sys.version.split()[0],
            'implementation': sys.implementation.name,
            'executable': sys.executable,
            'numpy': version('numpy'),
            'matplotlib': version('matplotlib'),
        },
    }


def _histogram_rows(samples):
    p = samples['P']
    common = {key: samples[key] for key in ('N', 'P', 'alpha', 'datasets', 'nmax', 'seed')}
    rows = []
    for i, (stability, count) in enumerate(zip(samples['stabilities'], samples['embedding_strengths'])):
        trial, offset = divmod(i, p)
        rows.append(dict(common, method='minover', trial=trial+1, pattern=offset+1,
                         separated=samples['minimum_stabilities'][trial] > 0.0,
                         stability=stability, embedding_strength=count))
    rows.extend(dict(common, method='rosenblatt', trial=trial, pattern=pattern,
                     separated=True, stability=stability, embedding_strength=count)
                for trial, pattern, stability, count in samples['rosenblatt_samples'])
    return rows


def _studies(args, iris):
    base = args.dimensions, args.datasets, args.nmax, args.seed
    fixed = args.dimensions, args.study_alpha
    trace, stopping = compare_convergence(*fixed, args.datasets, args.convergence_nmax, args.seed,
                                          tolerance=args.plateau_tol, patience=args.patience)
    histogram = collect_histogram_samples(*fixed, args.histogram_datasets, args.nmax, args.seed)
    models, margins = iris_experiment(iris, args.iris_nmax, args.seed, strength_cap=args.soft_cap)
    return {
        'rosenblatt_comparison': rosenblatt_comparison(*base),
        'convergence': trace,
        'early_stopping': stopping,
        'histogram_samples': _histogram_rows(histogram),
        'noise_learning': noisy_comparison(*base, strength_cap=args.soft_cap,
                                          noise_levels=args.noise_levels),
        'iris_models': models,
        'iris_stabilities': margins,
    }


def _write_artifacts(tables, directory, provenance):
    from A2assignment.bonus_plots import plot_studies

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.a2-bonus-', dir=directory.parent) as temporary:
        staging = Path(temporary)
        for name, rows in tables.items():
            with (staging / (name + '.csv')).open('x', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        plot_studies(tables, staging)
        with (staging / 'run_provenance.json').open('x', encoding='utf-8') as stream:
            json.dump(provenance, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write('\n')
        directory.mkdir()  # A previous run, even an empty directory, is never replaced.
        for artifact in sorted(staging.iterdir()):
            with artifact.open('rb') as source, (directory / artifact.name).open('xb') as target:
                copyfileobj(source, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iris-dir', type=Path, required=True,
                        help='course folder containing class12centered.csv and class23centered.csv')
    parser.add_argument('--output-dir', type=Path, default=Path('results/A2_bonus'),
                        help='new directory for CSVs and diagnostic figures')
    parser.add_argument('--dimensions', type=positive_int, default=20)
    parser.add_argument('--datasets', type=positive_int, default=10, help='datasets per alpha (at least 10)')
    parser.add_argument('--nmax', type=positive_int, default=100, help='synthetic budget per training pattern')
    parser.add_argument('--convergence-nmax', type=positive_int, default=600,
                        help='budget per training pattern for the matched convergence study')
    parser.add_argument('--study-alpha', type=positive_float, default=2.0, help='fixed alpha for convergence and histograms')
    parser.add_argument('--histogram-datasets', type=positive_int, default=50)
    parser.add_argument('--iris-nmax', type=positive_int, default=1000, help='Iris budget per training pattern')
    parser.add_argument('--noise-levels', nargs='+', type=float, default=(0.0, 0.10, 0.25))
    parser.add_argument('--soft-cap', type=positive_float, default=1.0, help='soft AdaTron embedding cap gamma')
    parser.add_argument('--plateau-tol', type=positive_float, default=1e-3)
    parser.add_argument('--patience', type=positive_int, default=3)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args(argv)
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error('Output directory already exists; choose a fresh --output-dir')
    if args.dimensions < 4 or args.datasets < 10:
        parser.error('Use at least four dimensions and ten datasets per alpha')
    if len(args.noise_levels) > 4 or len(set(args.noise_levels)) != len(args.noise_levels) or any(
            not 0 <= level < 0.5 for level in args.noise_levels):
        parser.error('Specify up to four distinct noise levels in [0, 0.5)')
    try:
        iris = load_iris(args.iris_dir)
        provenance = _run_provenance(args, argv)
        tables = _studies(args, iris)
        _write_artifacts(tables, args.output_dir, provenance)
        log('INFO', 'bonus', f'Saved A2 bonus tables and diagnostic figures in {args.output_dir}')
    except ImportError as error:
        parser.error(f'Matplotlib and NumPy are required for the bonus studies: {error}')
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
