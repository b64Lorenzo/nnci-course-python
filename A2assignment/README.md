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
