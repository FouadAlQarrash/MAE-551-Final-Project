from __future__ import annotations

import argparse
import time

import torch

from src import data, plots, train, uncertainty, interpretability, ablation, config


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the full concrete-strength study.")
    ap.add_argument("--full", action="store_true",
                    help="use 10 folds for the (slower) ablation study")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads (0 = let torch decide)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    config.set_global_seed(config.SEED)

    t0 = time.time()
    print("=" * 70)
    print("STEP 1/6  Data loading + exploratory analysis")
    print("=" * 70)
    df = data.load_dataframe()
    data.save_eda_outputs(df)

    print("\n" + "=" * 70)
    print("STEP 2/6  Main 10-fold cross-validation comparison")
    print("=" * 70)
    train.run_cv(n_splits=config.N_SPLITS)

    print("\n" + "=" * 70)
    print("STEP 3/6  Headline figures")
    print("=" * 70)
    plots.make_all_plots()

    print("\n" + "=" * 70)
    print("STEP 4/6  Uncertainty quantification & calibration")
    print("=" * 70)
    uncertainty.run_uncertainty()

    print("\n" + "=" * 70)
    print("STEP 5/6  Interpretability (permutation importance + PDP)")
    print("=" * 70)
    interpretability.run_interpretability()

    print("\n" + "=" * 70)
    print("STEP 6/6  Ablation study")
    print("=" * 70)
    ablation.run_ablation(n_splits=10 if args.full else 5)

    print(f"\nAll done in {time.time()-t0:.1f}s. See results/tables and results/figures.")


if __name__ == "__main__":
    main()
