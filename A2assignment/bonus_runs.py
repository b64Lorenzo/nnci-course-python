from math import isfinite, sqrt
from random import Random

from A1assignment.perceptron_rosenblatt import train_rosenblatt
from A2assignment.bonus_algorithms import margin_upper_bound, train_adatron
from A2assignment.perceptron_minover import (
    generalization_error,
    individual_stabilities,
    make_teacher_data,
    minimum_stability,
    train_minover_run,
    train_minover_with_stopping,
)
from A2assignment.runs import ALPHAS


def _check_sweep(dimensions, datasets, nmax):
    if dimensions < 4:
        raise ValueError("Dimensions must be at least 4 for the required alpha grid")
    if datasets < 10:
        raise ValueError("Use at least 10 datasets per alpha")
    if nmax < 1:
        raise ValueError("nmax must be positive")


def rosenblatt_comparison(dimensions, datasets, nmax, seed):
    _check_sweep(dimensions, datasets, nmax)
    random = Random(seed)
    rows = []
    for target_alpha in ALPHAS:
        patterns = int(target_alpha * dimensions + 0.5)
        step_budget = nmax * patterns
        minover_errors = []
        rosenblatt_errors = []
        paired_differences = []
        minimum_stabilities = []
        rosenblatt_stabilities = []
        rosenblatt_presentations = []
        rosenblatt_updates = []
        converged_runs = 0

        for _ in range(datasets):
            teacher, examples = make_teacher_data(
                patterns, dimensions, random.getrandbits(64)
            )
            minover_run = train_minover_run(examples, step_budget, vectorized=True)
            minover_error = generalization_error(minover_run.weights, teacher)
            minimum_stabilities.append(
                minimum_stability(examples, minover_run.weights)
            )

            weights, epochs, updates, converged, _ = train_rosenblatt(
                examples, max_epochs=nmax
            )
            rosenblatt_error = generalization_error(weights, teacher)
            rosenblatt_stabilities.append(minimum_stability(examples, weights))
            minover_errors.append(minover_error)
            rosenblatt_errors.append(rosenblatt_error)
            paired_differences.append(minover_error - rosenblatt_error)
            rosenblatt_presentations.append(epochs * patterns)
            rosenblatt_updates.append(updates)
            converged_runs += int(converged)

        rows.append({
            "N": dimensions,
            "P": patterns,
            "target_alpha": target_alpha,
            "alpha": patterns / dimensions,
            "nD": datasets,
            "nmax": nmax,
            "steps": step_budget,
            "seed": seed,
            "minover_mean_generalization_error": _mean(minover_errors),
            "minover_standard_error": _standard_error(minover_errors),
            "rosenblatt_mean_generalization_error": _mean(rosenblatt_errors),
            "rosenblatt_standard_error": _standard_error(rosenblatt_errors),
            "paired_mean_error_difference": _mean(paired_differences),
            "paired_standard_error": _standard_error(paired_differences),
            "mean_minimum_stability": _mean(minimum_stabilities),
            "rosenblatt_mean_minimum_stability": _mean(rosenblatt_stabilities),
            "rosenblatt_mean_presentations": _mean(rosenblatt_presentations),
            "rosenblatt_mean_updates": _mean(rosenblatt_updates),
            "rosenblatt_converged_datasets": converged_runs,
        })
    return rows


def _mean(values):
    return sum(values) / len(values)


def _standard_error(values):
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return sqrt(variance / len(values))


def _fixed_patterns(dimensions, alpha, datasets, nmax):
    if dimensions < 1 or datasets < 1 or nmax < 1:
        raise ValueError("Dimensions, datasets, and nmax must be positive")
    if not isfinite(alpha) or alpha <= 0.0:
        raise ValueError("Alpha must be positive and finite")

    patterns = int(alpha * dimensions + 0.5)
    if patterns < 1:
        raise ValueError("Alpha and dimensions must produce at least one pattern")
    return patterns


def collect_histogram_samples(dimensions, alpha, datasets, nmax, seed):
    patterns = _fixed_patterns(dimensions, alpha, datasets, nmax)
    steps = nmax * patterns
    random = Random(seed)
    minimum_stabilities = []
    stabilities = []
    embedding_strengths = []
    rosenblatt_samples = []

    for trial in range(1, datasets + 1):
        _, examples = make_teacher_data(
            patterns, dimensions, random.getrandbits(64)
        )
        run = train_minover_run(examples, steps, vectorized=True)
        margins = individual_stabilities(examples, run.weights)
        stabilities.extend(margins)
        minimum_stabilities.append(min(margins))
        embedding_strengths.extend(run.embedding_strengths)
        weights, _, _, separated, counts = train_rosenblatt(examples, max_epochs=nmax)
        if separated:
            margins = individual_stabilities(examples, weights)
            rosenblatt_samples.extend((trial, i, margin, strength) for i, (margin, strength)
                                     in enumerate(zip(margins, counts), 1))

    return {
        "N": dimensions,
        "P": patterns,
        "target_alpha": alpha,
        "alpha": patterns / dimensions,
        "datasets": datasets,
        "nmax": nmax,
        "steps_per_run": steps,
        "seed": seed,
        "minimum_stabilities": minimum_stabilities,
        "stabilities": stabilities,
        "embedding_strengths": embedding_strengths,
        "rosenblatt_samples": rosenblatt_samples,
    }


def compare_convergence(dimensions, alpha, datasets, nmax, seed, *, tolerance=1e-3, patience=3):
    """Use the same data for fixed-budget traces and an actual early-stop check."""
    patterns = _fixed_patterns(dimensions, alpha, datasets, nmax)
    steps = nmax * patterns
    random = Random(seed)
    trace, final = [], []
    for trial in range(1, datasets + 1):
        trial_seed = random.getrandbits(64)
        teacher, examples = make_teacher_data(patterns, dimensions, trial_seed)
        options = dict(check_interval=patterns, tolerance=tolerance, patience=patience,
                       vectorized=True)
        minover = train_minover_with_stopping(examples, steps, stop_when_stable=False, **options)
        early = train_minover_with_stopping(examples, steps, **options)
        adatron = train_adatron(examples, steps, stop_when_converged=False)
        adatron_early = train_adatron(examples, steps)
        upper = min(margin_upper_bound(fit.weights, fit.embedding_strengths)
                    for fit in (minover, adatron))
        target = 0.99 * upper
        first_hit = {}
        meta = dict(N=dimensions, P=patterns, alpha=patterns/dimensions,
                    trial=trial, trial_seed=trial_seed, seed=seed)
        for method, result in (("minover", minover), ("adatron", adatron)):
            first_hit[method] = next((point["steps"] for point in result.history
                                      if point["minimum_stability"] is not None
                                      and point["minimum_stability"] >= target), None)
            for point in result.history:
                trace.append(dict(meta, method=method, steps=point["steps"],
                                  passes=point["steps"]/patterns,
                                  minimum_stability=point["minimum_stability"],
                                  direction_change=point.get("direction_change"),
                                  stability_change=point.get("stability_change"),
                                  kkt_residual=point.get("kkt_residual")))
        final.append(dict(
            meta, fixed_steps=steps, common_stability_target=target,
            minover_steps_to_target=first_hit["minover"], adatron_steps_to_target=first_hit["adatron"],
            minover_stop_steps=early.steps,
            minover_plateau=early.converged, minover_plateau_tol=tolerance, patience=patience,
            minover_stop_stability=minimum_stability(examples, early.weights),
            minover_fixed_stability=minimum_stability(examples, minover.weights),
            minover_stop_error=generalization_error(early.weights, teacher),
            minover_fixed_error=generalization_error(minover.weights, teacher),
            adatron_stop_steps=adatron_early.steps, adatron_converged=adatron_early.converged,
            adatron_stop_stability=minimum_stability(examples, adatron_early.weights),
            adatron_fixed_stability=minimum_stability(examples, adatron.weights),
            adatron_stop_error=generalization_error(adatron_early.weights, teacher),
            adatron_fixed_error=generalization_error(adatron.weights, teacher),
        ))
    return trace, final


def flip_labels(examples, probability, seed):
    """Flip each training label with probability lambda; do not modify the source."""
    if not 0.0 <= probability < 0.5:
        raise ValueError("Noise probability must lie in [0, 0.5)")
    rng = Random(seed)
    noisy = []
    flips = 0
    for features, label in examples:
        flip = rng.random() < probability
        noisy.append((features, -label if flip else label))
        flips += int(flip)
    return noisy, flips


def noisy_comparison(dimensions, datasets, nmax, seed, *, strength_cap=1.0,
                     noise_levels=(0.0, 0.1, 0.25)):
    """Compare equal budgets on paired noisy labels against the clean teacher."""
    _check_sweep(dimensions, datasets, nmax)
    rates = tuple(noise_levels)
    if not rates or len(set(rates)) != len(rates) or any(not 0 <= p < 0.5 for p in rates):
        raise ValueError("Noise probabilities must be distinct and in [0, 0.5)")
    if not isfinite(strength_cap) or strength_cap <= 0.0:
        raise ValueError("Strength cap must be positive and finite")

    clean_rng, noise_rng = Random(seed), Random(f"label-noise:{seed}")
    rows = []
    methods = ("minover", "soft_adatron")
    for target_alpha in ALPHAS:
        patterns = int(target_alpha * dimensions + 0.5)
        steps = nmax * patterns
        flip_counts = dict.fromkeys(rates, 0)
        scores = {(rate, method): [] for rate in rates for method in methods}
        for _ in range(datasets):
            teacher, clean = make_teacher_data(patterns, dimensions, clean_rng.getrandbits(64))
            trial_noise_seed = noise_rng.getrandbits(64)
            for rate in rates:
                noisy, flips = flip_labels(clean, rate, trial_noise_seed)
                flip_counts[rate] += flips
                fits = (train_minover_run(noisy, steps, vectorized=True),
                        train_adatron(noisy, steps, strength_cap=strength_cap,
                                      stop_when_converged=False))
                for method, fit in zip(methods, fits):
                    weights = fit.weights
                    epsilon = generalization_error(weights, teacher) if any(weights) else 0.5
                    violations = sum(label * sum(w*x for w, x in zip(weights, u)) <= 0
                                     for u, label in noisy)
                    scores[rate, method].append((epsilon, violations / patterns))

        for (rate, method), metrics in scores.items():
            errors, nonpositive = zip(*metrics)
            rows.append(dict(
                N=dimensions, P=patterns, target_alpha=target_alpha, alpha=patterns/dimensions,
                nD=datasets, nmax=nmax, steps=steps, seed=seed, noise=rate, method=method,
                strength_cap=strength_cap if method == "soft_adatron" else None,
                observed_flip_rate=flip_counts[rate]/(patterns*datasets),
                mean_clean_teacher_error=_mean(errors), standard_error=_standard_error(errors),
                mean_noisy_training_nonpositive_rate=_mean(nonpositive),
            ))
    return rows
