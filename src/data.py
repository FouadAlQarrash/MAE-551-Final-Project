from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import config
except ImportError:
    import config


def _read_raw(path: Path) -> pd.DataFrame:
    engines = ["calamine", "xlrd", None]
    last_err: Exception | None = None
    for eng in engines:
        try:
            if eng is None:
                return pd.read_excel(path)
            return pd.read_excel(path, engine=eng)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not read {path}: {last_err}")


def load_dataframe(path: Path | None = None, use_cache: bool = True) -> pd.DataFrame:
    path = Path(path) if path is not None else config.RAW_XLS
    if use_cache and config.CLEAN_CSV.exists():
        return pd.read_csv(config.CLEAN_CSV)

    df = _read_raw(path)
    df = df.rename(columns=lambda c: c if isinstance(c, str) else str(c))
    mapping = {}
    for raw_col, short in config.RAW_COLUMN_MAP.items():
        for rc in df.columns:
            if isinstance(rc, str) and rc.strip() == raw_col.strip():
                mapping[rc] = short
                break
    df = df.rename(columns=mapping)
    df = df[config.FEATURES + [config.TARGET]].copy()
    df = df.astype(float)
    if len(df) != 1030:
        print(f"[data] WARNING: expected 1030 rows, found {len(df)}")
    df.to_csv(config.CLEAN_CSV, index=False)
    return df


def get_xy(df: pd.DataFrame | None = None):
    if df is None:
        df = load_dataframe()
    X = df[config.FEATURES].to_numpy(dtype=np.float64)
    y = df[config.TARGET].to_numpy(dtype=np.float64)
    return X, y


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.describe().T
    stats["skew"] = df.skew()
    stats["median"] = df.median()
    return stats


def save_eda_outputs(df: pd.DataFrame | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if df is None:
        df = load_dataframe()

    stats = descriptive_stats(df)
    stats.to_csv(config.TABLE_DIR / "dataset_statistics.csv")
    print(stats.round(3).to_string())

    corr = df.corr()
    corr.to_csv(config.TABLE_DIR / "correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = config.FEATURE_LABELS + ["Strength"]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black")
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Correlation matrix of concrete mix variables and strength")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_correlation_heatmap.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    cols = config.FEATURES + [config.TARGET]
    labs = config.FEATURE_LABELS + ["Strength (MPa)"]
    for ax, col, lab in zip(axes.ravel(), cols, labs):
        ax.hist(df[col], bins=30, color="#4C72B0", edgecolor="white", alpha=0.9)
        ax.set_title(lab)
        ax.set_xlabel(lab)
        ax.set_ylabel("count")
    fig.suptitle("Distributions of the eight input variables and the target", fontsize=14)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_feature_distributions.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df["age"], df[config.TARGET], s=10, alpha=0.5, color="#DD8452")
    ax.set_xscale("log")
    ax.set_xlabel("Curing age (days, log scale)")
    ax.set_ylabel("Compressive strength (MPa)")
    ax.set_title("Strength grows approximately logarithmically with age")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_strength_vs_age.png", dpi=200)
    plt.close(fig)
    print(f"[data] EDA outputs written to {config.FIG_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Load concrete data and write EDA outputs.")
    ap.add_argument("--no-cache", action="store_true", help="re-read the raw .xls")
    args = ap.parse_args()
    df = load_dataframe(use_cache=not args.no_cache)
    print(f"[data] loaded {df.shape[0]} rows x {df.shape[1]} columns")
    save_eda_outputs(df)


if __name__ == "__main__":
    main()
