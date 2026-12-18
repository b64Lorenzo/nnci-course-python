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


def train_minover(examples, steps):
    if steps < 1:
        raise ValueError("Training steps must be positive")
    examples, dimensions = _validate_examples(examples)
    signed_inputs = [
        [label * value for value in inputs]
        for inputs, label in examples
    ]
    weights = [0.0] * dimensions

    # The norm is common to all examples for this w, so these signed
    # dot products have the same minimum as the normalized stabilities.
    # At w=0 they all tie; min() deliberately chooses the first example.
    for _ in range(steps):
        selected = min(
            range(len(examples)),
            key=lambda index: sum(
                weight * value for weight, value in zip(weights, signed_inputs[index])
            ),
        )
        for feature in range(dimensions):
            weights[feature] += signed_inputs[selected][feature] / dimensions

    return weights


def minimum_stability(examples, weights):
    examples, dimensions = _validate_examples(examples)
    _validate_vector(weights, dimensions)
    weight_norm = sqrt(sum(value * value for value in weights))
    if weight_norm == 0.0:
        raise ValueError("Minimum stability is undefined for zero weights")

    return min(
        label * sum(weight * value for weight, value in zip(weights, inputs)) / weight_norm
        for inputs, label in examples
    )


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
