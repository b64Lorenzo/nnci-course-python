from dataclasses import dataclass
from math import acos, isfinite, pi, sqrt
from random import Random


def make_teacher_data(patterns, dimensions, seed):
    if patterns < 1 or dimensions < 1:
        raise ValueError("Pattern count and dimensions must be positive")

    random = Random(seed)
    teacher = [random.gauss(0.0, 1.0) for _ in range(dimensions)]
    teacher_norm = sqrt(sum(value * value for value in teacher))
    scale = sqrt(dimensions) / teacher_norm
    teacher = [value * scale for value in teacher]

    examples = []
    for _ in range(patterns):
        inputs = [random.gauss(0.0, 1.0) for _ in range(dimensions)]
        potential = sum(weight * value for weight, value in zip(teacher, inputs))
        label = 1 if potential >= 0.0 else -1
        examples.append((inputs, label))
    return teacher, examples


def _validate_examples(examples):
    examples = list(examples)
    if not examples or not examples[0][0]:
        raise ValueError("Training data must not be empty")

    dimensions = len(examples[0][0])
    for inputs, label in examples:
        if len(inputs) != dimensions or label not in (-1, 1):
            raise ValueError("Inputs must have equal dimensions and labels must be -1 or +1")
        if any(not isfinite(value) for value in inputs):
            raise ValueError("Inputs must be finite")
    return examples, dimensions


def _validate_vector(vector, dimensions):
    if len(vector) != dimensions or any(not isfinite(value) for value in vector):
        raise ValueError("Weight and teacher vectors must be finite and have equal dimensions")


@dataclass
class MinoverRun:
    weights: list[float]
    embedding_strengths: list[int]
    steps: int
    converged: bool
    history: list[dict]


def train_minover(examples, steps):
    return train_minover_run(examples, steps).weights


def train_minover_run(examples, steps, *, vectorized=False):
    return _run_minover(examples, steps, vectorized=vectorized)


def train_minover_with_stopping(
    examples,
    max_steps,
    check_interval,
    tolerance=1e-4,
    patience=3,
    stop_when_stable=True,
    *,
    vectorized=False,
):
    return _run_minover(
        examples,
        max_steps,
        check_interval=check_interval,
        tolerance=tolerance,
        patience=patience,
        stop_when_stable=stop_when_stable,
        vectorized=vectorized,
    )


def _run_minover(
    examples,
    max_steps,
    check_interval=None,
    tolerance=1e-4,
    patience=3,
    stop_when_stable=True,
    vectorized=False,
):
    if max_steps < 1:
        raise ValueError("Training steps must be positive")

    examples, dimensions = _validate_examples(examples)
    pattern_count = len(examples)
    if check_interval is not None:
        if check_interval < pattern_count:
            raise ValueError("Check interval must be at least the pattern count")
        if tolerance <= 0.0 or not isfinite(tolerance):
            raise ValueError("Stopping tolerance must be positive and finite")
        if patience < 1:
            raise ValueError("Stopping patience must be positive")

    signed_inputs = [
        [label * value for value in inputs]
        for inputs, label in examples
    ]
    matrix = None
    if vectorized:
        import numpy as np

        matrix = np.asarray(signed_inputs, dtype=float)
    weights = [0.0] * dimensions
    strengths = [0] * pattern_count
    history = []
    previous_direction = None
    previous_stabilities = None
    stable_windows = 0

    # The norm is common to all examples, so signed dot products select the
    # same minimum as normalized stabilities. Ties choose the first example.
    for step in range(1, max_steps + 1):
        if matrix is None:
            selected = min(
                range(pattern_count),
                key=lambda index: sum(
                    weight * value for weight, value in zip(weights, signed_inputs[index])
                ),
            )
        else:
            selected = int((matrix @ weights).argmin())
        for feature in range(dimensions):
            weights[feature] += signed_inputs[selected][feature] / dimensions
        strengths[selected] += 1

        if check_interval is None or step % check_interval != 0:
            continue

        weight_norm = sqrt(sum(value * value for value in weights))
        if weight_norm == 0.0:
            direction = None
            stabilities = None
        else:
            direction = [value / weight_norm for value in weights]
            stabilities = [
                sum(weight * value for weight, value in zip(weights, inputs)) / weight_norm
                for inputs in signed_inputs
            ]

        direction_change = None
        stability_change = None
        if (
            direction is not None
            and stabilities is not None
            and previous_direction is not None
            and previous_stabilities is not None
        ):
            cosine = sum(a * b for a, b in zip(direction, previous_direction))
            cosine = max(-1.0, min(1.0, cosine))
            direction_change = 1.0 - cosine
            stability_change = sqrt(
                sum((current - previous) ** 2
                    for current, previous in zip(stabilities, previous_stabilities))
                / pattern_count
            )
            if direction_change <= tolerance and stability_change <= tolerance:
                stable_windows += 1
            else:
                stable_windows = 0
        else:
            stable_windows = 0

        history.append({
            "steps": step,
            "minimum_stability": min(stabilities) if stabilities is not None else None,
            "direction_change": direction_change,
            "stability_change": stability_change,
        })
        previous_direction = direction
        previous_stabilities = stabilities

        if stop_when_stable and stable_windows >= patience:
            return MinoverRun(weights, strengths, step, True, history)

    return MinoverRun(weights, strengths, max_steps, stable_windows >= patience, history)


def minimum_stability(examples, weights):
    return min(individual_stabilities(examples, weights))


def individual_stabilities(examples, weights):
    examples, dimensions = _validate_examples(examples)
    _validate_vector(weights, dimensions)
    weight_norm = sqrt(sum(value * value for value in weights))
    if weight_norm == 0.0:
        raise ValueError("Minimum stability is undefined for zero weights")

    return [
        label * sum(weight * value for weight, value in zip(weights, inputs)) / weight_norm
        for inputs, label in examples
    ]


def generalization_error(weights, teacher):
    if not teacher:
        raise ValueError("Teacher vector must not be empty")
    _validate_vector(weights, len(teacher))
    _validate_vector(teacher, len(weights))
    weight_norm = sqrt(sum(value * value for value in weights))
    teacher_norm = sqrt(sum(value * value for value in teacher))
    if weight_norm == 0.0 or teacher_norm == 0.0:
        raise ValueError("Generalization error is undefined for a zero vector")

    cosine = sum(weight * value for weight, value in zip(weights, teacher))
    cosine /= weight_norm * teacher_norm
    cosine = max(-1.0, min(1.0, cosine))
    return acos(cosine) / pi
