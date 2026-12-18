from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from random import Random

from A2assignment.perceptron_minover import _validate_examples


@dataclass
class AdaTronRun:
    weights: list[float]
    embedding_strengths: list[float]
    steps: int
    converged: bool
    history: list[dict]


def train_adatron(
    examples,
    max_steps,
    learning_rate=None,
    strength_cap=None,
    check_interval=None,
    tolerance=1e-6,
    patience=3,
    stop_when_converged=True,
):
    if max_steps < 1:
        raise ValueError("Training steps must be positive")

    examples, dimensions = _validate_examples(examples)
    pattern_count = len(examples)
    if check_interval is None:
        check_interval = pattern_count
    if check_interval < pattern_count:
        raise ValueError("Check interval must be at least the pattern count")
    if tolerance <= 0.0 or not isfinite(tolerance):
        raise ValueError("Convergence tolerance must be positive and finite")
    if patience < 1:
        raise ValueError("Convergence patience must be positive")
    if strength_cap is not None and (
        strength_cap <= 0.0 or not isfinite(strength_cap)
    ):
        raise ValueError("Strength cap must be positive and finite")

    signed_inputs = [
        [label * value for value in inputs]
        for inputs, label in examples
    ]
    maximum_diagonal = max(
        sum(value * value for value in inputs) / dimensions
        for inputs in signed_inputs
    )
    if maximum_diagonal == 0.0:
        raise ValueError("AdaTron needs at least one nonzero input vector")

    if learning_rate is None:
        learning_rate = 1.0 / maximum_diagonal
    if (
        learning_rate <= 0.0
        or not isfinite(learning_rate)
        or learning_rate >= 2.0 / maximum_diagonal
    ):
        raise ValueError("Learning rate must be positive and below the stability bound")

    weights = [0.0] * dimensions
    strengths = [0.0] * pattern_count
    history = []
    max_change_in_window = 0.0
    stable_windows = 0

    for step in range(1, max_steps + 1):
        selected = (step - 1) % pattern_count
        margin = sum(
            weight * value for weight, value in zip(weights, signed_inputs[selected])
        )
        old_strength = strengths[selected]
        new_strength = max(
            0.0,
            old_strength + learning_rate * (1.0 - margin),
        )
        if strength_cap is not None:
            new_strength = min(strength_cap, new_strength)

        change = new_strength - old_strength
        strengths[selected] = new_strength
        max_change_in_window = max(max_change_in_window, abs(change))
        for feature in range(dimensions):
            weights[feature] += change * signed_inputs[selected][feature] / dimensions

        if step % check_interval != 0:
            continue

        margins = [
            sum(weight * value for weight, value in zip(weights, inputs))
            for inputs in signed_inputs
        ]
        weight_norm = sqrt(sum(value * value for value in weights))
        minimum_stability = (
            min(margins) / weight_norm if weight_norm > 0.0 else None
        )
        kkt_residual = _kkt_residual(strengths, margins, strength_cap)
        converged_window = (
            max_change_in_window <= tolerance and kkt_residual <= tolerance
        )
        stable_windows = stable_windows + 1 if converged_window else 0
        history.append({
            "steps": step,
            "minimum_stability": minimum_stability,
            "training_errors": sum(margin <= 0.0 for margin in margins),
            "max_embedding_change": max_change_in_window,
            "kkt_residual": kkt_residual,
        })
        max_change_in_window = 0.0

        if stop_when_converged and stable_windows >= patience:
            return AdaTronRun(weights, strengths, step, True, history)

    converged = max_steps % check_interval == 0 and stable_windows >= patience
    return AdaTronRun(weights, strengths, max_steps, converged, history)


def _kkt_residual(strengths, margins, strength_cap):
    residual = 0.0
    for strength, margin in zip(strengths, margins):
        if strength == 0.0:
            violation = max(0.0, 1.0 - margin)
        elif strength_cap is not None and strength == strength_cap:
            violation = max(0.0, margin - 1.0)
        else:
            violation = abs(1.0 - margin)
        residual = max(residual, violation)
    return residual


def margin_upper_bound(weights, strengths):
    """Use the convex combination of signed examples behind a fitted weight vector."""
    total = sum(strengths)
    return len(weights) * hypot(*weights) / total if total > 0 else None


def train_pocket(examples, max_steps, seed):
    """Keep the best strict separator candidate seen by stochastic Rosenblatt."""
    if max_steps < 1:
        raise ValueError("Training steps must be positive")
    examples, dimensions = _validate_examples(examples)
    signed = [[label*x for x in inputs] for inputs, label in examples]
    weights = [0.0] * dimensions
    best = weights.copy()
    fewest_errors = len(signed)
    rng = Random(seed)
    for step in range(1, max_steps + 1):
        row = signed[rng.randrange(len(signed))]
        if sum(w*x for w, x in zip(weights, row)) > 0.0:
            continue
        weights = [w + x/dimensions for w, x in zip(weights, row)]
        errors = sum(sum(w*x for w, x in zip(weights, z)) <= 0.0 for z in signed)
        if errors < fewest_errors:
            best, fewest_errors = weights.copy(), errors
            if errors == 0:
                return best, step
    return best, max_steps
