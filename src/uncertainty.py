from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

try:
    from . import config, data, evaluation
    from .dnn import DeepEnsemble, MCDropoutModel
except ImportError:
    import config, data, evaluation
    from dnn import DeepEnsemble, MCDropoutModel

NOMINAL_LEVELS = np.array([0.50, 0.68, 0.80, 0.90, 0.95, 0.99])


def gaussian_nll(y_true, mu, sigma) -> float:
    sigma = np.maximum(sigma, 1e-6)
    return float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2)
                        + (y_true - mu) ** 2 / (2 * sigma ** 2)))


def coverage(y_true, mu, sigma, level: float) -> float:
    z = stats.norm.ppf(0.5 + level / 2.0)
    inside = np.abs(y_true - mu) <= z * sigma
    return float(np.mean(inside))


def coverage_table(y_true, mu, sigma, model_name: str) -> pd.DataFrame:
    rows = []
    for lvl in NOMINAL_LEVELS:
        z = stats.norm.ppf(0.5 + lvl / 2.0)
        rows.append({
            "model": model_name,
            "nominal": lvl,
            "empirical": coverage(y_true, mu, sigma, lvl),
            "mean_width": float(np.mean(2 * z * sigma)),
        })
    return pd.DataFrame(rows)


def calibration_error(y_true, mu, sigma) -> float:
    tbl = coverage_table(y_true, mu, sigma, "x")
    return float(np.mean(np.abs(tbl["empirical"] - tbl["nominal"])))


def run_uncertainty(n_splits: int = config.N_SPLITS) -> dict:
    config.set_global_seed(config.SEED)
    df = data.load_dataframe()
    X, y = data.get_xy(df)
    splits = evaluation.get_outer_splits(len(X), n_splits)

    oof_path = config.TABLE_DIR / "oof_predictions.csv"
    if oof_path.exists():
        oof = pd.read_csv(oof_path)
    else:
        raise FileNotFoundError("Run `python -m src.train` first to create oof_predictions.csv")

    results = {}
    for name in ("Deep Ensemble", "MC Dropout"):
        mu = oof[name].to_numpy()
        sigma = oof[f"{name}_std"].to_numpy()
        sigma = np.maximum(sigma, 1e-3)
        results[name] = dict(mu=mu, sigma=sigma)

    cov_tables = [coverage_table(y, r["mu"], r["sigma"], name)
                  for name, r in results.items()]
    cov_df = pd.concat(cov_tables, ignore_index=True)
    cov_df.to_csv(config.TABLE_DIR / "calibration.csv", index=False)

    rows = []
    for name, r in results.items():
        mu, sigma = r["mu"], r["sigma"]
        err = np.abs(y - mu)
        rho = stats.spearmanr(sigma, err).correlation
        z = stats.norm.ppf(0.975)
        pi95 = coverage(y, mu, sigma, 0.95)
        rows.append({
            "model": name,
            "gaussian_NLL": gaussian_nll(y, mu, sigma),
            "calibration_error": calibration_error(y, mu, sigma),
            "coverage_95": pi95,
            "mean_90_width": float(np.mean(2 * stats.norm.ppf(0.95) * sigma)),
            "spearman_sigma_vs_absErr": float(rho),
            "RMSE": evaluation.rmse(y, mu),
        })
    qual = pd.DataFrame(rows)
    qual.to_csv(config.TABLE_DIR / "uncertainty_quality.csv", index=False)
    print(qual.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    _plot_calibration(cov_df)
    _plot_uncertainty_vs_error(oof, y)
    _plot_interval_width(oof, y)
    print(f"[uncertainty] outputs written to {config.TABLE_DIR} and {config.FIG_DIR}")
    return {"coverage": cov_df, "quality": qual, "oof": oof}


def _plot_calibration(cov_df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", lw=1)
    colors = {"Deep Ensemble": "#4C72B0", "MC Dropout": "#DD8452"}
    for name, g in cov_df.groupby("model"):
        ax.plot(g["nominal"], g["empirical"], "o-", color=colors[name], label=name)
    ax.set_xlabel("Nominal coverage (target)")
    ax.set_ylabel("Empirical coverage (fraction of measured strengths inside PI)")
    ax.set_title("Calibration of 1D Gaussian prediction intervals")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_calibration.png", dpi=200)
    plt.close(fig)


def _plot_uncertainty_vs_error(oof: pd.DataFrame, y: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, name in zip(axes, ["Deep Ensemble", "MC Dropout"]):
        mu = oof[name].to_numpy()
        sigma = oof[f"{name}_std"].to_numpy()
        err = np.abs(y - mu)
        ax.scatter(sigma, err, s=8, alpha=0.45, color="#55A868")
        q = pd.qcut(sigma, 10, duplicates="drop")
        med = pd.Series(err).groupby(q, observed=True).median()
        centers = pd.Series(sigma).groupby(q, observed=True).median()
        ax.plot(centers.values, med.values, "k-o", lw=2, label="median |error| per decile")
        rho = stats.spearmanr(sigma, err).correlation
        ax.set_title(f"{name}  (Spearman rho = {rho:.2f})")
        ax.set_xlabel("Predictive std. deviation (MPa)")
        ax.legend()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Absolute error (MPa)")
    fig.suptitle("Does predicted uncertainty track prediction error?")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_uncertainty_vs_error.png", dpi=200)
    plt.close(fig)


def _plot_interval_width(oof: pd.DataFrame, y: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ens_mu = oof["Deep Ensemble"].to_numpy()
    ens_s = oof["Deep Ensemble"].to_numpy() * 0 + oof["Deep Ensemble_std"].to_numpy()
    order = np.argsort(ens_s)
    idx = order
    z = stats.norm.ppf(0.975)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(range(len(idx)), y[idx], "k.", ms=4, label="measured")
    ax.plot(range(len(idx)), ens_mu[idx], color="#4C72B0", lw=1, label="ensemble mean")
    ax.fill_between(range(len(idx)), ens_mu[idx] - z * ens_s[idx],
                    ens_mu[idx] + z * ens_s[idx], color="#4C72B0", alpha=0.25,
                    label="95% PI")
    ax.set_xlabel("Test points sorted by predicted uncertainty")
    ax.set_ylabel("Strength (MPa)")
    ax.set_title("95% prediction intervals widen where the model is less sure")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_interval_width.png", dpi=200)
    plt.close(fig)


def main() -> None:
    run_uncertainty()


if __name__ == "__main__":
    main()
