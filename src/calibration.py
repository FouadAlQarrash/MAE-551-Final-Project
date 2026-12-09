from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

try:
    from . import config, data, evaluation
    from .dnn import DeepEnsemble, MCDropoutModel
    from .uncertainty import coverage_table, calibration_error, gaussian_nll
except ImportError:
    import config, data, evaluation
    from dnn import DeepEnsemble, MCDropoutModel
    from uncertainty import coverage_table, calibration_error, gaussian_nll


def fit_variance_scale(y_true, mu, sigma) -> float:
    sigma = np.maximum(sigma, 1e-6)
    return float(np.sqrt(np.mean((y_true - mu) ** 2 / sigma ** 2)))


def run_calibration(n_splits: int = config.N_SPLITS) -> pd.DataFrame:
    config.set_global_seed(config.SEED)
    df = data.load_dataframe()
    X, y = data.get_xy(df)
    splits = evaluation.get_outer_splits(len(X), n_splits)

    raw = pd.read_csv(config.TABLE_DIR / "oof_predictions.csv")
    models = {"Deep Ensemble": DeepEnsemble, "MC Dropout": MCDropoutModel}

    scaled_mu = {m: np.zeros(len(y)) for m in models}
    scaled_sigma = {m: np.zeros(len(y)) for m in models}
    scales = {m: [] for m in models}

    for k, (tr, te) in enumerate(splits):
        X_tr, y_tr = X[tr], y[tr]
        itr, iva = evaluation.get_inner_split(len(tr))
        X_fit, y_fit = X_tr[itr], y_tr[itr]
        X_cal, y_cal = X_tr[iva], y_tr[iva]
        for name, cls in models.items():
            model = cls(seed=config.SEED + 13 * k).fit(X_fit, y_fit, X_cal, y_cal)
            mu_c, s_c = model.predict_distribution(X_cal)
            s = fit_variance_scale(y_cal, mu_c, s_c)
            mu_t, s_t = model.predict_distribution(X[te])
            scaled_mu[name][te] = mu_t
            scaled_sigma[name][te] = s_t * s
            scales[name].append(s)
        print(f"[calibration] fold {k+1}/{n_splits} done", flush=True)

    rows = []
    cov_frames = []
    for name in models:
        mu_raw = raw[name].to_numpy()
        sig_raw = np.maximum(raw[f"{name}_std"].to_numpy(), 1e-3)
        for variant, mu, sig in [("raw", mu_raw, sig_raw),
                                 ("scaled", scaled_mu[name], scaled_sigma[name])]:
            rows.append({
                "model": name,
                "variant": variant,
                "gaussian_NLL": gaussian_nll(y, mu, sig),
                "calibration_error": calibration_error(y, mu, sig),
                "coverage_95": float(np.mean(np.abs(y - mu) <= 1.959964 * sig)),
                "mean_90_width": float(np.mean(2 * 1.644854 * sig)),
                "spearman_sigma_vs_absErr": float(
                    stats.spearmanr(sig, np.abs(y - mu)).correlation),
            })
            ct = coverage_table(y, mu, sig, name)
            ct["variant"] = variant
            cov_frames.append(ct)

    table = pd.DataFrame(rows)
    table["mean_temperature"] = table["model"].map(
        {m: float(np.mean(scales[m])) for m in models})
    table.to_csv(config.TABLE_DIR / "calibration_raw_vs_scaled.csv", index=False)
    cov_df = pd.concat(cov_frames, ignore_index=True)
    cov_df.to_csv(config.TABLE_DIR / "calibration_curves.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    _plot(cov_df)
    print(f"[calibration] outputs written to {config.TABLE_DIR} and {config.FIG_DIR}")
    return table


def _plot(cov_df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    base_color = {"Deep Ensemble": "#4C72B0", "MC Dropout": "#DD8452"}
    for ax, name in zip(axes, ["Deep Ensemble", "MC Dropout"]):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        for variant, ls in [("raw", ":"), ("scaled", "-")]:
            g = cov_df[(cov_df["model"] == name) & (cov_df["variant"] == variant)]
            ax.plot(g["nominal"], g["empirical"], marker="o", ls=ls,
                    color=base_color[name],
                    label=f"{variant} intervals")
        ax.set_title(name)
        ax.set_xlabel("Nominal coverage")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Empirical coverage")
    fig.suptitle("Reliability diagrams before and after variance calibration", fontsize=13)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_calibration_raw_vs_scaled.png", dpi=200)
    plt.close(fig)


def main() -> None:
    run_calibration()


if __name__ == "__main__":
    main()
