import csv
from math import sqrt
from pathlib import Path
from random import Random

from A2assignment.perceptron_minover import (
    generalization_error,
    make_teacher_data,
    minimum_stability,
    train_minover,
)


ALPHAS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)


def learning_curve(dimensions, datasets, nmax, seed):
    if dimensions < 4:
        raise ValueError("Dimensions must be at least 4 for the required alpha grid")
    if datasets < 10:
        raise ValueError("Use at least 10 datasets per alpha")
    if nmax < 1:
        raise ValueError("nmax must be positive")

    random = Random(seed)
    rows = []
    for target_alpha in ALPHAS:
        patterns = int(target_alpha * dimensions + 0.5)
        errors = []
        stabilities = []
        steps = nmax * patterns

        for _ in range(datasets):
            teacher, examples = make_teacher_data(
                patterns, dimensions, random.getrandbits(64)
            )
            weights = train_minover(examples, steps)
            errors.append(generalization_error(weights, teacher))
            stabilities.append(minimum_stability(examples, weights))

        mean_error = sum(errors) / datasets
        variance = sum((error - mean_error) ** 2 for error in errors) / (datasets - 1)
        rows.append({
            "N": dimensions,
            "P": patterns,
            "target_alpha": target_alpha,
            "alpha": patterns / dimensions,
            "nD": datasets,
            "nmax": nmax,
            "steps": steps,
            "mean_generalization_error": mean_error,
            "standard_error": sqrt(variance / datasets),
            "mean_minimum_stability": sum(stabilities) / datasets,
            "seed": seed,
        })
    return rows


def write_learning_curve(rows, path):
    fields = (
        "N", "P", "target_alpha", "alpha", "nD", "nmax", "steps",
        "mean_generalization_error", "standard_error", "mean_minimum_stability", "seed",
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
