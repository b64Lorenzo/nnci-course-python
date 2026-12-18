from pathlib import Path


def plot_learning_curve(rows, output_path):
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install plotting support with: python -m pip install matplotlib") from error

    if not rows:
        raise ValueError("No learning-curve results to plot")

    alpha = [row["alpha"] for row in rows]
    error = [row["mean_generalization_error"] for row in rows]
    standard_error = [row["standard_error"] for row in rows]

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.errorbar(alpha, error, yerr=standard_error, fmt="o-", capsize=3)
    axis.set_xlabel(r"$\alpha=P/N$")
    axis.set_ylabel(r"Generalization error $\epsilon_g$")
    axis.set_title(
        f"Minover learning curve (N={rows[0]['N']}, "
        f"nD={rows[0]['nD']}, nmax={rows[0]['nmax']})"
    )
    axis.set_ylim(0.0, 1.0)
    axis.set_xlim(left=0.0)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)
