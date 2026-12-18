"""Matplotlib diagnostics built directly from the bonus CSV records."""

from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from A2assignment.iris import IRIS_SUBSETS


STYLE = {
    'minover': ('Minover', '#276e83'), 'rosenblatt': ('Rosenblatt', '#a44a27'),
    'adatron': ('AdaTron', '#805291'), 'soft_adatron': ('Soft AdaTron', '#805291'),
    'pocket': ('Pocket', '#54862d'),
}


def _save(figure, directory, name):
    figure.suptitle(figure.get_suptitle() + ' · A2 study diagnostic', fontsize=13)
    figure.savefig(directory / (name + '.png'), dpi=150)
    plt.close(figure)


def _learning(rows):
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    alphas = [row['alpha'] for row in rows]
    for method in ('minover', 'rosenblatt'):
        label, color = STYLE[method]
        left.errorbar(alphas, [r[method+'_mean_generalization_error'] for r in rows],
                      yerr=[r[method+'_standard_error'] for r in rows],
                      fmt='o-', color=color, capsize=3, label=label)
    right.axhline(0, color='0.5', lw=1)
    right.errorbar(alphas, [r['paired_mean_error_difference'] for r in rows],
                   yerr=[r['paired_standard_error'] for r in rows],
                   fmt='o-', color='#36466e', capsize=3)
    left.set_ylabel('Teacher disagreement')
    right.set_ylabel('Minover − Rosenblatt error')
    left.legend()
    for ax in (left, right):
        ax.set_xlabel(r'$\alpha=P/N$')
        ax.grid(alpha=0.25)
    figure.suptitle('Clean learning curves and paired differences (mean ± SE)')
    return figure


def _convergence(trace, stopping):
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(13.5, 4), layout='constrained')
    series = defaultdict(list)
    for r in trace:
        if r['minimum_stability'] is not None:
            series[r['method'], r['passes']].append(r['minimum_stability'])
    f = stopping[0]
    budget = f['fixed_steps']/f['P']
    trials = [r['trial'] for r in stopping]
    for method, stop_steps, passed in (('minover', 'minover_stop_steps', 'minover_plateau'),
                                       ('adatron', 'adatron_stop_steps', 'adatron_converged')):
        label, color = STYLE[method]
        points = sorted((p, mean(y)) for (m, p), y in series.items() if m == method)
        if points:
            left.plot(*zip(*points), color=color, label=label)
        middle.plot(trials, [r[stop_steps]/r['P'] for r in stopping], 'o-', color=color,
                    label=f'{label} ({sum(r[passed] for r in stopping)} met)')
        hit = [r[method+'_steps_to_target'] for r in stopping]
        right.plot(trials, [step/f['P'] if step is not None else np.nan for step in hit],
                   'o-', color=color, label=label)
        censored = [trial for trial, step in zip(trials, hit) if step is None]
        if censored:
            right.scatter(censored, [budget]*len(censored), marker='^', color=color, alpha=.7)
    left.set(xlabel='Steps per pattern (log scale)', xscale='log', ylabel='Mean minimum stability')
    middle.set(xlabel='Dataset trial', ylabel='Steps per pattern at stop or cap')
    right.set(xlabel='Dataset trial', ylabel='Steps per pattern to 99% bound', title='Triangle: not reached')
    for ax in (middle, right):
        ax.axhline(budget, color='0.5', ls='--', lw=1, label='Budget')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in (left, middle, right):
        ax.legend()
        ax.grid(alpha=0.25)
    figure.suptitle(f"Matched clean runs (N={f['N']}, P={f['P']}; Minover plateau vs AdaTron KKT check)")
    return figure


def _histograms(rows):
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    kept = {method: [r for r in rows if r['method'] == method and r['separated']]
            for method in ('minover', 'rosenblatt')}
    samples = [r['stability'] for values in kept.values() for r in values]
    if samples:
        bins = np.histogram_bin_edges(samples, bins=24)
        largest = max(r['embedding_strength'] for values in kept.values() for r in values)
        strength_bins = [0, 1, 2, 3]
        while strength_bins[-1] <= largest:
            strength_bins.append(2*strength_bins[-1] - 1)
        ticks = [str(a) if b == a+1 else f'{a}–{b-1}'
                 for a, b in zip(strength_bins, strength_bins[1:])]
        right.set_xticks(range(len(ticks)), ticks, rotation=35, ha='right')
        for k, (method, records) in enumerate(kept.items()):
            if not records:
                continue
            label, color = STYLE[method]
            n = len(records)
            dataset_count = n // records[0]['P']
            left.hist([r['stability'] for r in records], bins=bins, weights=[1/n]*n,
                      histtype='step', linewidth=2, color=color, label=f'{label} ({dataset_count} datasets)')
            counts, _ = np.histogram([r['embedding_strength'] for r in records], bins=strength_bins)
            right.bar([x + (k-.5)*.38 for x in range(len(counts))], counts/n,
                      width=.38, color=color, label=label)
        left.legend()
        right.legend()
    else:
        left.text(.5, .5, 'No strict separators at this budget', ha='center', transform=left.transAxes)
    row = rows[0]
    left.set(xlabel='Individual signed stability', ylabel='Fraction of patterns per bin')
    right.set(xlabel='Embedding strength bins (integer update counts)', ylabel='Fraction of patterns')
    for ax in (left, right):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.25)
    figure.suptitle(f"Final patterns from strict separators (N={row['N']}, P={row['P']}, {row['datasets']} datasets tried)")
    return figure


def _noise(rows):
    rates = sorted({r['noise'] for r in rows})
    figure, panels = plt.subplots(1, len(rates), sharey=True, squeeze=False,
                                 figsize=(3.9 * len(rates), 4.1), layout='constrained')
    for ax, rate in zip(panels[0], rates):
        for method in ('minover', 'soft_adatron'):
            label, color = STYLE[method]
            subset = [r for r in rows if r['noise'] == rate and r['method'] == method]
            ax.errorbar([r['alpha'] for r in subset], [r['mean_clean_teacher_error'] for r in subset],
                        yerr=[r['standard_error'] for r in subset], fmt='o-', capsize=3,
                        color=color, label=label)
        ax.set(xlabel=r'$\alpha=P/N$', title=rf'$\lambda={rate:g}$')
        ax.grid(alpha=.25)
    panels[0][0].set_ylabel('Disagreement with the clean teacher')
    panels[0][-1].legend()
    figure.suptitle('Training-label flips (mean clean-teacher error ± SE)')
    return figure


def _iris_holdout(rows):
    figure, panels = plt.subplots(1, 2, sharey=True, figsize=(9, 4), layout='constrained')
    max_rate = max(r[f'{side}_nonpositive_count']/r[f'{side}_size']
                   for r in rows if r['scope'] == 'holdout' for side in ('train', 'test'))
    panels[0].set_ylim(0, max(.10, 1.24*max_rate))
    for ax, subset in zip(panels, IRIS_SUBSETS):
        fits = [r for r in rows if r['scope'] == 'holdout' and r['subset'] == subset]
        for side, color in (('train', '#83aabd'), ('test', '#884b57')):
            rates = [r[f'{side}_nonpositive_count']/r[f'{side}_size'] for r in fits]
            bars = ax.bar([i + (-.18 if side == 'train' else .18) for i in range(len(fits))],
                          rates, width=.33, color=color, label=side)
            ax.bar_label(bars, labels=[f"{r[f'{side}_nonpositive_count']}/{r[f'{side}_size']}"
                                       for r in fits], padding=3)
        ax.set_xticks(range(len(fits)), [STYLE[r['method']][0] for r in fits])
        ax.set_title(subset.replace('_vs_', ' vs '))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.25)
    panels[0].set_ylabel('Nonpositive signed margins')
    panels[1].legend()
    figure.suptitle('Iris: one stratified holdout (40 train, 10 test per species)')
    return figure


def _iris_stability(rows):
    figure, panels = plt.subplots(1, 2, sharey=True, figsize=(10, 4), layout='constrained')
    for ax, (subset, (_, _, _, methods)) in zip(panels, IRIS_SUBSETS.items()):
        for method in methods:
            label, color = STYLE[method]
            margins = sorted(r['signed_stability'] for r in rows if r['scope'] == 'full'
                             and r['subset'] == subset and r['method'] == method
                             and r['signed_stability'] is not None)
            if margins:
                ax.plot(range(1, len(margins)+1), margins, label=label, color=color,
                        linestyle='--' if method == 'adatron' else '-')
        ax.axhline(0, color='0.55', linestyle='--', lw=1)
        ax.set(xlabel='Rank within fitted model', title=subset.replace('_vs_', ' vs '))
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        ax.grid(alpha=.25)
    panels[0].set_ylabel('Signed stability in centered feature space')
    figure.suptitle('Iris: signed stabilities on the full fitting subsets')
    return figure


def plot_studies(tables, directory):
    _save(_learning(tables['rosenblatt_comparison']), directory, 'rosenblatt_comparison')
    _save(_convergence(tables['convergence'], tables['early_stopping']), directory, 'convergence')
    _save(_histograms(tables['histogram_samples']), directory, 'histograms')
    _save(_noise(tables['noise_learning']), directory, 'noise_learning')
    _save(_iris_holdout(tables['iris_models']), directory, 'iris_holdout')
    _save(_iris_stability(tables['iris_stabilities']), directory, 'iris_stability')
