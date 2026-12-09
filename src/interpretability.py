from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from . import config, data, evaluation
    from .baselines import RandomForest, RidgeRegression
    from .dnn import DNNRegressor, DeepEnsemble
except ImportError:
    import config, data, evaluation
    from baselines import RandomForest, RidgeRegression
    from dnn import DNNRegressor, DeepEnsemble


def _fit_test_split(n_splits=config.N_SPLITS, seed=config.SEED):
    df = data.load_dataframe()
    X, y = data.get_xy(df)
    splits = evaluation.get_outer_splits(len(X), n_splits)
    tr, te = splits[0]
    inner_tr, inner_va = evaluation.get_inner_split(len(tr))
    return (X[tr], y[tr], X[te], y[te],
            X[tr][inner_tr], y[tr][inner_tr], X[tr][inner_va], y[tr][inner_va])


class _PIResult:
    def __init__(self, importances_mean, importances_std):
        self.importances_mean = importances_mean
        self.importances_std = importances_std


def _permutation_importance(model, X_te=None, y_te=None, n_repeats: int = 20,
                            seed: int = config.SEED) -> _PIResult:
    if X_te is None or y_te is None:
        *_, X_te, y_te, _, _, _, _ = _fit_test_split()
    rng = np.random.default_rng(seed)
    base = evaluation.rmse(y_te, model.predict(X_te))
    n_features = X_te.shape[1]
    means = np.zeros(n_features)
    stds = np.zeros(n_features)
    for j in range(n_features):
        degradations = []
        for _ in range(n_repeats):
            X_perm = X_te.copy()
            rng.shuffle(X_perm[:, j])
            degradations.append(evaluation.rmse(y_te, model.predict(X_perm)) - base)
        means[j] = np.mean(degradations)
        stds[j] = np.std(degradations)
    return _PIResult(means, stds)


def run_interpretability() -> dict:
    config.set_global_seed(config.SEED)
    X_tr, y_tr, X_te, y_te, X_fit, y_fit, X_val, y_val = _fit_test_split()
    rows = []

    rf = RandomForest().fit(X_tr, y_tr)
    pi_rf = _permutation_importance(rf)
    mdi_rf = rf.feature_importances_

    dnn = DNNRegressor(seed=config.SEED).fit(X_fit, y_fit, X_val, y_val)
    pi_dnn = _permutation_importance(dnn)

    ens = DeepEnsemble(seed=config.SEED).fit(X_fit, y_fit, X_val, y_val)
    pi_ens = _permutation_importance(ens)

    ridge = RidgeRegression().fit(X_tr, y_tr)
    ridge_coef = ridge.coef

    for i, f in enumerate(config.FEATURES):
        rows.append({
            "feature": f,
            "label": config.FEATURE_LABELS[i],
            "perm_RF": pi_rf.importances_mean[i],
            "perm_DNN": pi_dnn.importances_mean[i],
            "perm_Ensemble": pi_ens.importances_mean[i],
            "perm_RF_std": pi_rf.importances_std[i],
            "perm_DNN_std": pi_dnn.importances_std[i],
            "perm_Ensemble_std": pi_ens.importances_std[i],
            "MDI_RF": mdi_rf[i],
            "ridge_coef": ridge_coef[i],
        })
    imp = pd.DataFrame(rows)
    imp.to_csv(config.TABLE_DIR / "permutation_importance.csv", index=False)

    comp = imp[["label", "perm_RF", "perm_DNN", "perm_Ensemble", "MDI_RF"]].copy()
    comp["ridge_abs"] = np.abs(imp["ridge_coef"])
    for c in ["perm_RF", "perm_DNN", "perm_Ensemble", "MDI_RF", "ridge_abs"]:
        comp[c] = comp[c] / comp[c].sum()
    comp = comp.sort_values("perm_Ensemble", ascending=False)
    comp.to_csv(config.TABLE_DIR / "importance_comparison.csv", index=False)
    print(comp.round(3).to_string(index=False))

    pd_grid = _partial_dependence(ens, X_tr)

    _plot_importance(imp)
    _plot_pdp(pd_grid)
    print(f"[interpretability] outputs written to {config.TABLE_DIR} and {config.FIG_DIR}")
    return {"importance": imp, "comparison": comp, "pdp": pd_grid}


def _partial_dependence(model, X_ref: np.ndarray, n_grid: int = 25) -> dict:
    grid = {}
    for j, f in enumerate(config.FEATURES):
        qs = np.linspace(0.02, 0.98, n_grid)
        values = np.quantile(X_ref[:, j], qs)
        preds = []
        for v in values:
            X_tmp = X_ref.copy()
            X_tmp[:, j] = v
            preds.append(model.predict(X_tmp).mean())
        grid[f] = {"values": values, "pdp": np.array(preds)}
    frames = []
    for f, d in grid.items():
        frames.append(pd.DataFrame({f"value": d["values"], "pdp": d["pdp"], "feature": f}))
    pd.concat(frames).to_csv(config.TABLE_DIR / "partial_dependence.csv", index=False)
    return grid


def _plot_importance(imp: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = imp.sort_values("perm_Ensemble", ascending=True)
    ypos = np.arange(len(imp))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    h = 0.26
    ax.barh(ypos + h, imp["perm_RF"], height=h, label="Random Forest", color="#4C72B0")
    ax.barh(ypos, imp["perm_DNN"], height=h, label="DNN (single)", color="#DD8452")
    ax.barh(ypos - h, imp["perm_Ensemble"], height=h, label="Deep Ensemble", color="#55A868")
    ax.set_yticks(ypos)
    ax.set_yticklabels(imp["label"])
    ax.set_xlabel("Permutation importance (increase in RMSE when shuffled, MPa)")
    ax.set_title("Model-agnostic permutation feature importance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_feature_importance.png", dpi=200)
    plt.close(fig)


def _plot_pdp(grid: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, (f, d) in zip(axes.ravel(), grid.items()):
        ax.plot(d["values"], d["pdp"], "-o", ms=3, color="#4C72B0")
        idx = config.FEATURES.index(f)
        ax.set_title(config.FEATURE_LABELS[idx])
        ax.set_xlabel(config.FEATURE_LABELS[idx])
        ax.set_ylabel("predicted strength (MPa)")
        ax.grid(alpha=0.3)
    fig.suptitle("Partial dependence of deep-ensemble strength predictions", fontsize=14)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_partial_dependence.png", dpi=200)
    plt.close(fig)


def main() -> None:
    run_interpretability()


if __name__ == "__main__":
    main()
