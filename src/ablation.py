from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

try:
    from . import config, data, evaluation
    from .dnn import DNNRegressor
except ImportError:
    import config, data, evaluation
    from dnn import DNNRegressor


def _eval_config(cfg: dict, splits, X, y) -> tuple[float, float, list]:
    rmses, r2s = [], []
    histories = []
    for k, (tr, te) in enumerate(splits):
        itr, iva = evaluation.get_inner_split(len(tr))
        m = DNNRegressor(seed=config.SEED + k, **cfg).fit(
            X[tr][itr], y[tr][itr], X[tr][iva], y[tr][iva])
        p = m.predict(X[te])
        rmses.append(evaluation.rmse(y[te], p))
        r2s.append(evaluation.r2(y[te], p))
        histories.append(m.history)
    return float(np.mean(rmses)), float(np.std(rmses)), histories


def run_ablation(n_splits: int = 5) -> dict:
    config.set_global_seed(config.SEED)
    df = data.load_dataframe()
    X, y = data.get_xy(df)
    splits = evaluation.get_outer_splits(len(X), n_splits)
    base = dict(config.DNN_CONFIG)

    grids = {
        "depth": [dict(hidden_dims=[64] * d) for d in (1, 2, 3, 4, 5)],
        "width": [dict(hidden_dims=[w, w, w]) for w in (16, 32, 64, 128, 256)],
        "dropout": [dict(dropout=d) for d in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)],
        "weight_decay": [dict(weight_decay=w) for w in (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)],
    }
    label_key = {"depth": "hidden_dims", "width": "hidden_dims",
                 "dropout": "dropout", "weight_decay": "weight_decay"}

    all_rows = []
    curves_default = None
    t0 = time.time()
    for axis, options in grids.items():
        rows = []
        for opt in options:
            cfg = {**base, **opt}
            rmse, std, hist = _eval_config(cfg, splits, X, y)
            value = opt[label_key[axis]]
            if axis in ("depth", "width"):
                value = len(value) if axis == "depth" else value[0]
            rows.append({"axis": axis, "value": value,
                         "RMSE_mean": rmse, "RMSE_std": std})
            all_rows.append(rows[-1])
            print(f"[ablation] {axis:12s} = {str(value):12s} "
                  f"RMSE {rmse:.3f} +/- {std:.3f}   ({time.time()-t0:.0f}s)", flush=True)
            if axis == "depth" and len(opt["hidden_dims"]) == 3:
                curves_default = hist
        pd.DataFrame(rows).to_csv(config.TABLE_DIR / f"ablation_{axis}.csv", index=False)

    abl = pd.DataFrame(all_rows)
    abl.to_csv(config.TABLE_DIR / "ablation_all.csv", index=False)

    _plot_ablation(abl)
    if curves_default is not None:
        _plot_curves(curves_default)
    print(f"[ablation] outputs written to {config.TABLE_DIR} and {config.FIG_DIR}")
    return {"table": abl, "curves": curves_default}


def _plot_ablation(abl: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    specs = [("depth", "Number of hidden layers", True),
             ("width", "Hidden width", True),
             ("dropout", "Dropout rate", False),
             ("weight_decay", "Weight decay", True)]
    for ax, (axis, xlabel, logx) in zip(axes, specs):
        g = abl[abl["axis"] == axis].sort_values("value")
        x = g["value"].to_numpy()
        if logx and axis == "weight_decay":
            xplot = np.where(x == 0, 1e-7, x)
            ax.set_xscale("log")
            ax.set_xlim(1e-7, 1)
        else:
            xplot = x
        ax.errorbar(xplot, g["RMSE_mean"], yerr=g["RMSE_std"], fmt="-o",
                    capsize=3, color="#4C72B0")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("CV RMSE (MPa)")
        ax.set_title(f"Effect of {axis.replace('_', ' ')}")
        ax.grid(alpha=0.3)
    fig.suptitle("DNN capacity / regularisation ablation (lower is better)", fontsize=14)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_ablation.png", dpi=200)
    plt.close(fig)


def _plot_curves(histories: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = histories[0]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(h.train_loss, label="training loss (MSE, standardised)")
    ax.plot(h.val_loss, label="validation loss")
    ax.axvline(h.best_epoch, color="k", ls="--", lw=1,
               label=f"early-stopping epoch ({h.best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss (standardised target)")
    ax.set_title("Representative DNN learning curves (fold 1)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_training_curves.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the DNN ablation study.")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    run_ablation(n_splits=args.folds)


if __name__ == "__main__":
    main()
