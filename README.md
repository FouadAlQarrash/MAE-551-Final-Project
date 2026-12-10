# Predicting Concrete Compressive Strength with Deep Neural Networks

**Comparison with Classical Regression and Uncertainty Estimation**

Ali Aledidi and Fouad Alqarrash
School for Engineering of Matter, Transport and Energy, Arizona State University
MAE 551/451 — Applied Machine Learning for Mechanical and Aerospace Engineers — Dr. Houlong Zhuang

---

## Overview

Compressive strength is the most important property in concrete design, yet it can only be
measured with a destructive laboratory test after 28 days of curing — slow and expensive.
This repository asks a practical engineering question:

> *Can a deep neural network predict 28-day-class compressive strength from mix composition
> and curing age accurately — and, just as importantly, can it tell us when it is uncertain?*

We use the public **UCI Concrete Compressive Strength** dataset (Yeh, 1998; 1,030 mixes,
8 inputs, 1 target) and compare five approaches:

| Model | Family | Uncertainty |
|---|---|---|
| Ridge Regression | classical linear | — |
| Random Forest | classical ensemble | — |
| DNN (single) | deep learning | — |
| Deep Ensemble (N = 5) | deep learning | ensemble variance |
| MC Dropout (T = 100) | deep learning | stochastic-forward variance |

Beyond accuracy (RMSE, MAE, R², MAPE) we evaluate **calibration** — whether the model's
prediction intervals contain the true strength as often as they claim — and **feature
importance** (permutation importance + partial dependence).

## Repository layout

```
PROJECT WORKSPACE/
├── run_all.py             # one-command reproduction of every experiment
├── requirements.txt
├── data/
│   ├── Concrete_Data.xls  # raw UCI data
│   ├── Concrete_Readme.txt
│   └── concrete_clean.csv # tidy cache created automatically
├── src/
│   ├── config.py          # paths, feature names, seeds, hyper-parameters
│   ├── data.py            # loading, cleaning, EDA figures
│   ├── evaluation.py      # metrics + shared CV protocol
│   ├── baselines.py       # Ridge, Random Forest
│   ├── dnn.py             # MLP, deep ensemble, MC dropout
│   ├── train.py           # 10-fold CV of all five models
│   ├── plots.py           # parity / residual / comparison figures
│   ├── uncertainty.py     # calibration & uncertainty quality
│   ├── interpretability.py# permutation importance + PDP
│   └── ablation.py        # depth / width / dropout / weight-decay study
├── results/
│   ├── figures/           # all report figures (PNG, 200 dpi)
│   └── tables/            # all report tables (CSV)
└── models/                # reserved for saved checkpoints
```

## Quick start

```bash
# 1. create an environment (Python >= 3.10)
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

# 2. install dependencies (CPU-only PyTorch is fine)
pip install -r requirements.txt

# 3. reproduce everything (quick mode ~10-15 min on CPU)
python run_all.py

# full mode (10-fold ablation, takes longer)
python run_all.py --full
```

Individual stages can be run separately:

```bash
python -m src.data              # EDA tables + figures
python -m src.train             # main CV comparison  (~8 min)
python -m src.plots             # parity / residual figures
python -m src.uncertainty       # calibration analysis
python -m src.interpretability  # feature importance + PDP (~2 min)
python -m src.ablation          # ablation study      (~8 min)
```

## Dataset

The original UCI Concrete Compressive Strength dataset is included in `data/Concrete_Data.xls`. For users wishing to reproduce the results independently, the dataset is also publicly available at [the UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).

| Variable | Unit | Range |
|---|---|---|
| Cement | kg/m³ | 102 – 540 |
| Blast-furnace slag | kg/m³ | 0 – 359 |
| Fly ash | kg/m³ | 0 – 200 |
| Water | kg/m³ | 122 – 247 |
| Superplasticizer | kg/m³ | 0 – 32 |
| Coarse aggregate | kg/m³ | 801 – 1145 |
| Fine aggregate | kg/m³ | 594 – 993 |
| Age | days | 1 – 365 |
| **Compressive strength** (target) | MPa | 2.3 – 82.6 |

Data is not scaled in the raw file; all preprocessing happens inside the cross-validation
loop so no information leaks from test folds.

## Method notes

* **Shared protocol.** Every model is scored on the *same* `KFold(10, shuffle, seed 42)`
  splits (`evaluation.get_outer_splits`), so the comparison table is fair.
* **No leakage.** Standardisation statistics are computed on the training fold only.
* **DNN.** 3 hidden layers (128-64-32), GELU, dropout 0.1, AdamW (weight decay 1e-4),
  batch 32, early stopping on a 20 % inner validation split. A `log(1+age)` transform is
  applied because strength grows roughly logarithmically with curing age.
* **Deep ensemble.** 5 independently seeded networks, each trained with a fixed 200-epoch
  budget (no early stopping) to preserve member diversity.
* **MC dropout.** The trained network is kept in `train()` mode and sampled 100 times.
* **Calibration.** A Gaussian predictive distribution `N(μ, σ²)` gives (1−α) intervals
  `μ ± z_{1−α/2} σ`; we compare empirical coverage to the nominal level.

## Reproducibility

All random seeds (Python, NumPy, PyTorch) are fixed in `config.SEED = 42`; DataLoader
shuffling uses a seeded generator. Results should be bit-reproducible for the sklearn
models and reproducible to within floating-point noise for PyTorch on CPU.

## Results

See `results/tables/cv_results.csv` for the headline comparison and `REPORT/` for the full
write-up (figures are referenced from `results/figures/`).

## References

1. I-C. Yeh, *Modeling of strength of high-performance concrete using artificial neural
   networks*, Cement and Concrete Research 28(12):1797–1808, 1998.
2. C. Bishop and H. Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024.
3. B. Lakshminarayanan, A. Pritzel, C. Blundell, *Simple and Scalable Predictive Uncertainty
   Estimation using Deep Ensembles*, NeurIPS 2017.
4. Y. Gal and Z. Ghahramani, *Dropout as a Bayesian Approximation*, ICML 2016.
5. A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 (report format template).
