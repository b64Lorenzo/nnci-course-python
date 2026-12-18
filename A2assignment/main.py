import argparse
from pathlib import Path

from A2assignment.plots import plot_learning_curve
from A2assignment.runs import learning_curve, write_learning_curve
from logger import log


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def make_parser():
    parser = argparse.ArgumentParser(
        description="Run Assignment II: learn a teacher perceptron with Minover."
    )
    parser.add_argument(
        "--dimensions",
        type=positive_int,
        default=20,
        help="feature count N (default: 20)",
    )
    parser.add_argument(
        "--datasets",
        type=positive_int,
        default=10,
        help="random datasets per alpha (minimum: 10)",
    )
    parser.add_argument(
        "--nmax",
        type=positive_int,
        default=100,
        help="Minover steps per training pattern (default: 100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="random seed (default: 2026)",
    )
    parser.add_argument(
        "--output",
        default="results/A2_learning_curve.csv",
        help="CSV output path; the plot uses the same name with .png",
    )
    return parser


def main(argv=None):
    parser = make_parser()
    arguments = parser.parse_args(argv)
    if arguments.dimensions < 4:
        parser.error("--dimensions must be at least 4 for the required alpha grid")

    if arguments.datasets < 10:
        parser.error("--datasets must be at least 10")

    output = Path(arguments.output)
    plot = output.with_suffix(".png")
    if output.suffix.casefold() == ".png":
        parser.error(
            "--output must not use a .png extension because it collides with the plot"
        )

    try:
        paths_are_same = output.resolve() == plot.resolve()
        if not paths_are_same:
            paths_are_same = output.samefile(plot)
    except FileNotFoundError:
        paths_are_same = False
    except (OSError, RuntimeError) as error:
        parser.error(f"Cannot validate output paths: {error}")
    if paths_are_same:
        parser.error("CSV output path and plot path refer to the same file")

    try:
        log("INFO", "app", "command started: assignment II")
        log(
            "INFO",
            "app",
            f"parameters: N={arguments.dimensions}, datasets={arguments.datasets}, "
            f"nmax={arguments.nmax}, seed={arguments.seed}",
        )
        rows = learning_curve(
            dimensions=arguments.dimensions,
            datasets=arguments.datasets,
            nmax=arguments.nmax,
            seed=arguments.seed,
        )
        write_learning_curve(rows, output)
        plot_learning_curve(rows, plot)

        log(
            "INFO",
            "app",
            f"Saved {len(rows)} alpha values "
            f"({arguments.datasets} datasets each)",
        )

        log("INFO", "app", f"CSV output: {output}")
        log("INFO", "app", f"Plot output: {plot}")

        log("INFO", "app", "command completed: assignment II")
    except (OSError, RuntimeError, ValueError) as error:
        try:
            log("ERROR", "app", f"command failed: {type(error).__name__}")
        except OSError:
            pass
        parser.error(str(error))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
