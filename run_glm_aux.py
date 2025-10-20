from __future__ import annotations
import argparse
import pandas as pd
from glm_aux.experiments import ExperimentConfig, run_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='linear', choices=['linear', 'probit', 'multinomial'])
    parser.add_argument('--repetitions', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    cfg = ExperimentConfig(model=args.model, repetitions=args.repetitions, seed=args.seed)
    df = run_experiment(cfg)
    print(df.describe(include='all'))
    out = f"results/summary_{args.model}.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == '__main__':
    main()
