from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

try:
    from . import config, data, evaluation
    from .baselines import make_baselines
    from .dnn import DNNRegressor, DeepEnsemble, MCDropoutModel
except ImportError:
    import config, data, evaluation
    from baselines import make_baselines
    from dnn import DNNRegressor, DeepEnsemble, MCDropoutModel


MODEL_ORDER = ["Ridge Regression", "Random Forest", "DNN (single)",
               "Deep Ensemble", "MC Dropout"]


def run_cv(n_splits: int = config.N_SPLITS, verbose: bool = True) -> dict:
    config.set_global_seed(config.SEED)
    df = data.load_dataframe()
    X, y = data.get_xy(df)
    splits = evaluation.get_outer_splits(len(X), n_splits)

    per_fold: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    oof: dict[str, np.ndarray] = {m: np.zeros(len(y)) for m in MODEL_ORDER}
    std_oof: dict[str, np.ndarray] = {m: np.zeros(len(y)) for m in MODEL_ORDER}
    curves: list = []
    ridge_coefs = []

    t0 = time.time()
    for fold, (tr_idx, te_idx) in enumerate(splits):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        inner_tr, inner_va = evaluation.get_inner_split(len(tr_idx))
        X_fit, y_fit = X_tr[inner_tr], y_tr[inner_tr]
        X_val, y_val = X_tr[inner_va], y_tr[inner_va]

        for name, model in make_baselines().items():
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            per_fold[name].append(evaluation.all_metrics(y_te, pred))
            oof[name][te_idx] = pred
            if name == "Ridge Regression":
                ridge_coefs.append(model.coef)
            if name == "Random Forest":
                rf_importances = model.feature_importances_

        dnn = DNNRegressor(seed=config.SEED + fold).fit(X_fit, y_fit, X_val, y_val)
        pred = dnn.predict(X_te)
        per_fold["DNN (single)"].append(evaluation.all_metrics(y_te, pred))
        oof["DNN (single)"][te_idx] = pred
        if fold == 0:
            curves.append(dnn.history)

        ens = DeepEnsemble(seed=config.SEED + 100 * fold).fit(X_fit, y_fit, X_val, y_val)
        mean, std = ens.predict_distribution(X_te)
        per_fold["Deep Ensemble"].append(evaluation.all_metrics(y_te, mean))
        oof["Deep Ensemble"][te_idx] = mean
        std_oof["Deep Ensemble"][te_idx] = std

        mc = MCDropoutModel(seed=config.SEED + 7 * fold).fit(X_fit, y_fit, X_val, y_val)
        mean, std = mc.predict_distribution(X_te)
        per_fold["MC Dropout"].append(evaluation.all_metrics(y_te, mean))
        oof["MC Dropout"][te_idx] = mean
        std_oof["MC Dropout"][te_idx] = std

        if verbose:
            msg = f"fold {fold+1}/{n_splits} done  ({time.time()-t0:.1f}s)"
            msg += "  RMSE: " + ", ".join(
                f"{m}={per_fold[m][-1]['RMSE']:.2f}" for m in MODEL_ORDER)
            print(msg)

    summary_rows = [evaluation.summarize(m, per_fold[m]) for m in MODEL_ORDER]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(config.TABLE_DIR / "cv_results.csv", index=False)

    fold_rows = []
    for m in MODEL_ORDER:
        for f, met in enumerate(per_fold[m]):
            fold_rows.append({"model": m, "fold": f + 1, **met})
    pd.DataFrame(fold_rows).to_csv(config.TABLE_DIR / "cv_fold_results.csv", index=False)

    oof_df = pd.DataFrame({m: oof[m] for m in MODEL_ORDER})
    oof_df[config.TARGET] = y
    for m in ("Deep Ensemble", "MC Dropout"):
        oof_df[f"{m}_std"] = std_oof[m]
    oof_df.to_csv(config.TABLE_DIR / "oof_predictions.csv", index=False)

    np.save(config.TABLE_DIR / "rf_feature_importances.npy", rf_importances)
    np.save(config.TABLE_DIR / "ridge_coefs.npy", np.vstack(ridge_coefs))

    print("\n=== Cross-validation summary (mean +/- std over folds) ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nTotal time: {time.time()-t0:.1f}s")
    return {"summary": summary, "oof": oof_df, "per_fold": per_fold, "curves": curves}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run shared CV for all models.")
    ap.add_argument("--folds", type=int, default=config.N_SPLITS)
    args = ap.parse_args()
    run_cv(n_splits=args.folds)


if __name__ == "__main__":
    main()
