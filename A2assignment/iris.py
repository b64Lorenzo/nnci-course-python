"""Experiments on the two centered subsets documented in Iris-description.pdf."""

import csv
from math import hypot, isfinite
from pathlib import Path
from random import Random
from statistics import mean

from A2assignment.bonus_algorithms import margin_upper_bound, train_adatron, train_pocket
from A2assignment.perceptron_minover import train_minover_run


IRIS_SUBSETS = {
    'setosa_vs_versicolor': ('class12centered.csv', 'setosa', 'versicolor', ('minover', 'adatron')),
    'versicolor_vs_virginica': ('class23centered.csv', 'versicolor', 'virginica', ('pocket', 'soft_adatron')),
}


def load_iris(folder):
    datasets = {}
    for subset, (name, _, _, _) in IRIS_SUBSETS.items():
        with (Path(folder) / name).open(encoding='utf-8-sig', newline='') as stream:
            try:
                rows = [[float(v) for v in row] for row in csv.reader(stream) if row]
            except ValueError as error:
                raise ValueError(f'{name} must contain only numeric features') from error
        if len(rows) != 100 or any(len(row) != 4 or not all(map(isfinite, row)) for row in rows):
            raise ValueError(f'{name} must contain 100 rows of four finite features')
        datasets[subset] = [(row, -1 if i < 50 else 1) for i, row in enumerate(rows)]
    return datasets


def _partitions(examples, seed):
    rng = Random(seed)
    all_rows = list(range(len(examples)))
    rng.shuffle(all_rows)
    test = set()
    for label in (-1, 1):
        species = [i for i in all_rows if examples[i][1] == label]
        test.update(rng.sample(species, 10))
    return (('full', all_rows, []),
            ('holdout', [i for i in all_rows if i not in test], sorted(test)))


def _fit(method, examples, budget, seed, cap):
    if method == 'pocket':
        weights, steps = train_pocket(examples, budget, seed)
        return weights, steps, None, None
    if method == 'minover':
        fit = train_minover_run(examples, budget, vectorized=True)
        return fit.weights, fit.steps, None, fit.embedding_strengths
    fit = train_adatron(examples, budget, strength_cap=cap if method == 'soft_adatron' else None)
    return fit.weights, fit.steps, fit.converged, fit.embedding_strengths


def iris_experiment(datasets, nmax, seed, *, strength_cap=1.0):
    """Fit the full subsets and evaluate a separate, fixed stratified 80/20 split."""
    if nmax < 1:
        raise ValueError('Iris passes must be positive')
    models, observations = [], []
    for subset, (_, negative, positive, methods) in IRIS_SUBSETS.items():
        examples = datasets[subset]
        for scope, train, test in _partitions(examples, seed):
            # Full fit follows the course-provided centering. Re-center a holdout
            # from train rows only: subtracting their mean cancels the shared shift.
            center = ([0.0]*4 if scope == 'full' else
                      [mean(examples[i][0][j] for i in train) for j in range(4)])
            transformed = [([x-c for x, c in zip(row, center)], label) for row, label in examples]
            training = [transformed[i] for i in train]
            for method in methods:
                meta = dict(subset=subset, scope=scope, method=method)
                budget = nmax * len(train)
                weights, steps, converged, strengths = _fit(method, training, budget, seed, strength_cap)
                norm = hypot(*weights)
                upper_bound = None
                if subset == 'setosa_vs_versicolor' and strengths is not None:
                    upper_bound = margin_upper_bound(weights, strengths)
                train_margins, errors = [], {}
                for partition, ids in (('train', train), ('test', test)):
                    errors[partition] = 0
                    for i in ids:
                        row, label = transformed[i]
                        score = sum(w*x for w, x in zip(weights, row))
                        margin = label * score / norm if norm else None
                        if partition == 'train' and margin is not None:
                            train_margins.append(margin)
                        nonpositive = int(label * score <= 0.0)
                        errors[partition] += nonpositive
                        observations.append(dict(
                            meta, partition=partition, sample=i+1,
                            species=positive if label == 1 else negative,
                            petal_length_centered=examples[i][0][2], petal_width_centered=examples[i][0][3],
                            signed_stability=margin, nonpositive=nonpositive,
                        ))
                models.append(dict(
                    meta, seed=seed, nmax=nmax, train_size=len(train), test_size=len(test),
                    steps=steps, budget=budget, adatron_kkt_met=converged,
                    strength_cap=strength_cap if method == 'soft_adatron' else None,
                    train_nonpositive_count=errors['train'],
                    test_nonpositive_count=errors['test'] if test else None,
                    train_minimum_stability=min(train_margins, default=None),
                    maximum_stability_upper_bound=upper_bound,
                    **{f'center_{i}': c for i, c in enumerate(center, 1)},
                    **{f'weight_{i}': w for i, w in enumerate(weights, 1)},
                ))
    return models, observations
