import argparse
from glma.experiments import run_experiments


def main():
    parser = argparse.ArgumentParser(description="GLM-Auxiliary experiments")
    parser.add_argument("--reps", type=int, default=200, help="Number of replications")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    parser.add_argument("--models", type=str, default="linear,probit,multinomial", help="Comma-separated models: linear, probit, multinomial")
    parser.add_argument("--exp", type=str, default="exp1", choices=["exp1", "exp2"], help="Which experiment to run")
    parser.add_argument("--no-plots", action="store_true", help="Skip plotting boxplots")
    parser.add_argument("--output", type=str, default="./outputs", help="Output directory for results and plots")
    parser.add_argument("--smoke", action="store_true", help="Run a quick smoke test (overrides reps to 3)")

    args = parser.parse_args()
    if args.smoke:
        args.reps = 3

    run_experiments(reps=args.reps, seed=args.seed, models=[m.strip() for m in args.models.split(",")], exp=args.exp, make_plots=not args.no_plots, output_dir=args.output)


if __name__ == "__main__":
    main()
