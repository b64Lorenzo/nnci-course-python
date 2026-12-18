# Assignment II — Minover

This folder implements the teacher-perceptron learning-curve assignment in a small, list-based style similar to Assignment I.

## Run from the repository root

```sh
python -m A2assignment.main --help
python -m A2assignment.main
python -m A2assignment.main --dimensions 20 --datasets 10 --nmax 100 --seed 2026
```

The default run uses `N=20`, at least 10 independent datasets for each required `alpha` value (`0.25, 0.5, 1, 1.5, 2, 3, 4, 5`), and a reproducible seed. With `N=20`, every requested `P = alpha * N` is an integer. For other dimensions, `P` is rounded to the nearest integer; the CSV records both the requested and actual `alpha=P/N`.

`nmax` is the number of Minover update steps per training pattern, so each run performs exactly `tmax = nmax * P` updates. Training starts from zero and does not stop when all patterns are classified correctly. The default `nmax=100` is a configurable practical budget, not a proof of convergence; a single exploratory `N=20, P=100` run showed nearly unchanged generalization error between `nmax=50` and `100`, while the minimum stability continued to increase slightly. The direct margin scan costs about `O(nmax * P^2 * N)` operations per dataset, so larger systems will take longer.

## Method

- Generate Gaussian input vectors and a Gaussian teacher, rescaled so `|w*|^2=N`; label each input by `sign(w* · xi)`. An exactly zero teacher potential is assigned label `+1`.
- At each step select the example with the smallest signed margin `S * (w · xi)`, then update `w += S * xi / N`. The omitted division by `|w|` does not affect which example is minimal for a fixed `w`; at the zero initial vector, all examples tie and the first is selected.
- Estimate the generalization error from the teacher/student angle: `epsilon_g = acos((w · w*) / (|w| |w*|)) / pi`.

The run writes `results/A2_learning_curve.csv` and a matching PNG plot. The CLI logs its start, parameters, result summary, output paths, and completion to stderr and `logs/<run-id>/run.log`, one event per line. The CSV includes mean generalization error, its standard error across datasets, mean final minimum stability, the step budget, and seed. Matplotlib is required for the plot (`python -m pip install matplotlib` if it is not already available).

The numerical tests are run from the repository root with:

```sh
python -m unittest discover -s tests -v
```

## Bonus study diagnostics

From the repository root, point the separate bonus command at the local course directory containing the two **original** files `class12centered.csv` and `class23centered.csv`. These files are not vendored, and the command does not download anything. The usual A2 command is unchanged.

```sh
python -m A2assignment.bonus --help
python -m A2assignment.bonus --iris-dir "path/to/course/hws"
```

Use the same Python environment as for the main assignment, with Matplotlib and NumPy installed. Results go to the ignored `results/A2_bonus/` directory. Each run also writes `run_provenance.json`: its exact command argument vector, resolved experiment parameters, Python/NumPy/Matplotlib versions, the Git revision and dirty/clean state, SHA-256 fingerprints and byte counts for the Python source files in `A1assignment` and `A2assignment` plus `logger.py`, and the absolute paths, byte counts, and SHA-256 hashes of both Iris CSV inputs. If Git metadata is unavailable, its revision/state fields are null; source fingerprints are still recorded. After writing the artifacts, the CLI logs their location to stderr and `logs/<run-id>/run.log`. The command refuses to overwrite a run; use `--output-dir results/A2_bonus_next` for another one.

| Study | Output |
| --- | --- |
| Clean learning curves on matched datasets over all eight values of α. Rosenblatt stops after a separating pass, subject to the same maximum presentation budget. | `rosenblatt_comparison.csv` and `.png` (individual curves and paired differences) |
| Full fixed-budget Minover and AdaTron traces, plus actual early-stopped runs on the same clean datasets. | `convergence.csv`, `early_stopping.csv`, `convergence.png` |
| Per-pattern signed stabilities and embedding strengths on 50 independent datasets at fixed α. The histograms use strict separators at the final budget only, not a claim of exact optimality. The embedding histogram groups integer update counts into wider bins in the tail. | `histogram_samples.csv`, `histograms.png` |
| Noisy Minover and soft-margin AdaTron at each α; score against the original teacher, not flipped labels. | `noise_learning.csv` and `.png` |
| Centered Iris: Minover and AdaTron on setosa vs versicolor; Pocket and soft AdaTron on versicolor vs virginica. Includes both the full fits and a separate, shared 80/20 split per subset. | `iris_models.csv`, `iris_stabilities.csv`, `iris_holdout.png`, `iris_stability.png` |
| Reproduction metadata for the run, including input and implementation source hashes, Git revision/dirty state, and software versions. | `run_provenance.json` |

### Choices to check in your own analysis

- **Budgets and stops.** The learning and histogram experiments default to 100 updates per pattern. The matched convergence study uses `--convergence-nmax 600` at `--study-alpha 2` by default, with a check every `P` steps. Minover stops only after three consecutive checks where both `1 − cos(w_now, w_previous)` and the RMS change of the individual normalized stabilities are at most `0.001` (`--patience` and `--plateau-tol`). The direction matters because the norm can keep growing. A plateau is a heuristic, not a certificate. AdaTron checks the maximum embedding change and its KKT stationarity residual against `1e-6` over three checks. A run that hits its cap without meeting the criterion is recorded separately. One Minover step scans all patterns; one AdaTron step visits a single pattern, so steps per pattern are not equal CPU time.
- **Shared speed target.** For signed patterns `z_i = S_i * xi_i`, the weights are `w = sum_i x_i*z_i/N` with nonnegative embedding strengths `x_i`. The norm of the convex combination `sum_i x_i*z_i/sum_i x_i` upper-bounds optimal normalized stability: for any unit direction, the smallest projection is no larger than this combination's projection. The comparison records the first checkpoint at 99% of the smaller upper bound from the two final fixed-budget fits on each dataset. If that bound is loose, 99% of it can exceed the true optimum. A blank hit therefore does not establish slow convergence. The same bound in the separable Iris case brackets the optimum together with the achieved minimum stability.
- **AdaTron and noise.** For the visited pattern, update `x_i ← max(0, x_i + eta*(1 - z_i·w))` and apply the matching change to `w`. The soft version clips `x_i` to `--soft-cap` (gamma, default `1.0`). The default flip probabilities are `0`, `0.10`, and `0.25`. Each pattern gets a seeded Bernoulli flip; for comparisons, methods share the exact noisy labels and rates reuse the same underlying draws. The CSV separates the observed flip rate and nonpositive noisy-training margins from generalization against the clean teacher. A zero-weight constant learner has error `0.5` for a balanced isotropic teacher.
- **Iris.** Use four features and the row order documented in the course's `Iris-description.pdf`; the first and second 50 rows have opposite labels. The full fit uses the supplied centered features. The held-out check takes 40 training and 10 test cases per species, subtracting only the training mean. A zero signed margin counts as nonpositive. Inspect margins, not only errors, and do not infer general superiority from one split. The Iris budget is `--iris-nmax 1000` steps per training pattern.

The bonus study vectorises the Minover margin scan without changing the update; the list-based path remains in the required exercise. Near ties can differ because of floating-point summation order. Compare budgets and seeds before interpreting differences. Sources: `a2_2025.pdf`, pp. 1–2; `Iris-description.pdf`, p. 1; Michael Biehl, [*The Shallow and the Deep*](https://pure.rug.nl/ws/portalfiles/portal/790707748/The_Shallow_and_the_Deep.pdf), §§3.6.2, 3.7.3, 4.1.1–4.1.2.

These are study diagnostics, not report figures. Write and verify your own analysis; follow the practicals' guidance on figures, workload, and [disclosure of AI assistance](https://www.rug.nl/about-ug/organization/quality-assurance/education/artificial-intelligence-ai/?lang=en) before using any material in an assessment.
