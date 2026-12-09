from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from . import config
except ImportError:
    import config

MODEL_COLORS = {
    "Ridge Regression": "#8172B3",
    "Random Forest": "#4C72B0",
    "DNN (single)": "#DD8452",
    "Deep Ensemble": "#55A868",
    "MC Dropout": "#C44E52",
}


def make_all_plots() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    oof = pd.read_csv(config.TABLE_DIR / "oof_predictions.csv")
    y = oof[config.TARGET].to_numpy()

    models = ["Ridge Regression", "Random Forest", "DNN (single)",
              "Deep Ensemble", "MC Dropout"]
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.3))
    lo, hi = y.min() - 3, y.max() + 3
    for ax, m in zip(axes, models):
        p = oof[m].to_numpy()
        rmse = np.sqrt(np.mean((y - p) ** 2))
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
        ax.scatter(y, p, s=7, alpha=0.45, color=MODEL_COLORS[m])
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{m}\nRMSE={rmse:.2f}, R$^2$={r2:.3f}", fontsize=10)
        ax.set_xlabel("Measured (MPa)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Predicted (MPa)")
    fig.suptitle("Out-of-fold predictions (10-fold cross-validation)", fontsize=14)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_parity_all.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for m in ["Random Forest", "Deep Ensemble"]:
        p = oof[m].to_numpy()
        axes[0].hist(y - p, bins=40, alpha=0.55, label=m, color=MODEL_COLORS[m])
        axes[1].scatter(p, y - p, s=7, alpha=0.4, label=m, color=MODEL_COLORS[m])
    axes[0].set_xlabel("Residual (measured - predicted, MPa)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Residual distribution")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("Predicted strength (MPa)")
    axes[1].set_ylabel("Residual (MPa)")
    axes[1].set_title("Residuals vs. prediction (heteroscedasticity check)")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_residuals.png", dpi=200)
    plt.close(fig)

    summary = pd.read_csv(config.TABLE_DIR / "cv_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    order = models
    s = summary.set_index("model").loc[order]
    x = np.arange(len(order))
    axes[0].bar(x, s["RMSE_mean"], yerr=s["RMSE_std"], capsize=3,
                color=[MODEL_COLORS[m] for m in order])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(order, rotation=20, ha="right")
    axes[0].set_ylabel("CV RMSE (MPa, lower is better)")
    axes[0].set_title("RMSE across the five models")
    axes[1].bar(x, s["R2_mean"], yerr=s["R2_std"], capsize=3,
                color=[MODEL_COLORS[m] for m in order])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, rotation=20, ha="right")
    axes[1].set_ylabel("CV R$^2$ (higher is better)")
    axes[1].set_title("R$^2$ across the five models")
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_model_comparison.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for m in ["Random Forest", "Deep Ensemble"]:
        p = oof[m].to_numpy()
        q = pd.qcut(y, 10, labels=False)
        abs_err = pd.Series(np.abs(y - p)).groupby(q).mean()
        centers = pd.Series(y).groupby(q).mean()
        ax.plot(centers.values, abs_err.values, "-o", label=m, color=MODEL_COLORS[m])
    ax.set_xlabel("Measured strength decile centre (MPa)")
    ax.set_ylabel("Mean absolute error (MPa)")
    ax.set_title("Error grows for very high- and very low-strength mixes")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_error_vs_strength.png", dpi=200)
    plt.close(fig)
    print(f"[plots] figures written to {config.FIG_DIR}")


def main() -> None:
    make_all_plots()


if __name__ == "__main__":
    main()
