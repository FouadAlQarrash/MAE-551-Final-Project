from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from . import config
except ImportError:
    import config


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int], dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0


class DNNRegressor:
    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        dropout: float | None = None,
        weight_decay: float | None = None,
        lr: float | None = None,
        batch_size: int | None = None,
        max_epochs: int | None = None,
        patience: int | None = None,
        log_age: bool | None = None,
        seed: int = config.SEED,
    ):
        cfg = config.DNN_CONFIG
        self.hidden_dims = hidden_dims or cfg["hidden_dims"]
        self.dropout = cfg["dropout"] if dropout is None else dropout
        self.weight_decay = cfg["weight_decay"] if weight_decay is None else weight_decay
        self.lr = cfg["lr"] if lr is None else lr
        self.batch_size = cfg["batch_size"] if batch_size is None else batch_size
        self.max_epochs = cfg["max_epochs"] if max_epochs is None else max_epochs
        self.patience = cfg["patience"] if patience is None else patience
        self.log_age = cfg.get("log_age", False) if log_age is None else log_age
        self.seed = seed

        self.model: MLP | None = None
        self.x_mean = self.x_std = None
        self.y_mean = self.y_std = None
        self.history = TrainHistory()

    def _transform_x(self, X):
        X = np.asarray(X, dtype=np.float32).copy()
        if self.log_age:
            X[:, 7] = np.log1p(X[:, 7])
        return X

    def _standardise_x(self, X):
        return (self._transform_x(X) - self.x_mean) / self.x_std

    def _standardise_y(self, y):
        return (y - self.y_mean) / self.y_std

    def fit(self, X, y, X_val=None, y_val=None, verbose: bool = False):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        Xt = self._transform_x(X)
        self.x_mean = Xt.mean(axis=0)
        self.x_std = Xt.std(axis=0) + 1e-8
        self.y_mean = float(y.mean())
        self.y_std = float(y.std() + 1e-8)

        Xs = torch.tensor(self._standardise_x(X), dtype=torch.float32)
        ys = torch.tensor(self._standardise_y(y), dtype=torch.float32)

        if X_val is not None:
            Xv = torch.tensor(self._standardise_x(np.asarray(X_val, np.float32)),
                              dtype=torch.float32)
            yv = torch.tensor(self._standardise_y(np.asarray(y_val, np.float32)),
                              dtype=torch.float32)
        else:
            Xv = yv = None

        ds = TensorDataset(Xs, ys)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(self.seed))

        self.model = MLP(Xs.shape[1], self.hidden_dims, self.dropout)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        wait = 0
        self.history = TrainHistory()

        for epoch in range(self.max_epochs):
            self.model.train()
            epoch_loss = 0.0
            for xb, yb in dl:
                opt.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * len(xb)
            epoch_loss /= len(ds)
            self.history.train_loss.append(epoch_loss)

            if Xv is not None:
                self.model.eval()
                with torch.no_grad():
                    val_loss = loss_fn(self.model(Xv), yv).item()
                self.history.val_loss.append(val_loss)
                if val_loss < best_val - 1e-6:
                    best_val = val_loss
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                    self.history.best_epoch = epoch
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        if verbose:
                            print(f"  early stop at epoch {epoch}, best {self.history.best_epoch}")
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict(self, X) -> np.ndarray:
        self.model.eval()
        Xs = torch.tensor(self._standardise_x(np.asarray(X, np.float32)),
                          dtype=torch.float32)
        with torch.no_grad():
            out = self.model(Xs).cpu().numpy()
        return out * self.y_std + self.y_mean

    def predict_stochastic(self, X, n_samples: int = config.MC_DROPOUT_SAMPLES,
                           seed: int | None = None) -> np.ndarray:
        if seed is not None:
            torch.manual_seed(seed)
        self.model.train()
        Xs = torch.tensor(self._standardise_x(np.asarray(X, np.float32)),
                          dtype=torch.float32)
        preds = []
        with torch.no_grad():
            for _ in range(n_samples):
                out = self.model(Xs).cpu().numpy()
                preds.append(out * self.y_std + self.y_mean)
        self.model.eval()
        return np.vstack(preds)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


class DeepEnsemble:
    name = "Deep Ensemble"

    def __init__(self, n_models: int = config.ENSEMBLE_SIZE, seed: int = config.SEED,
                 **dnn_kwargs):
        self.n_models = n_models
        self.seed = seed
        defaults = dict(max_epochs=config.ENSEMBLE_EPOCHS, patience=config.ENSEMBLE_EPOCHS)
        defaults.update(dnn_kwargs)
        self.dnn_kwargs = defaults
        self.members: list[DNNRegressor] = []

    def fit(self, X, y, X_val=None, y_val=None):
        self.members = []
        for i in range(self.n_models):
            m = DNNRegressor(seed=self.seed + i, **self.dnn_kwargs)
            m.fit(X, y, X_val, y_val)
            self.members.append(m)
        return self

    def predict_distribution(self, X) -> tuple[np.ndarray, np.ndarray]:
        preds = np.vstack([m.predict(X) for m in self.members])
        return preds.mean(axis=0), preds.std(axis=0)

    def predict(self, X) -> np.ndarray:
        return self.predict_distribution(X)[0]


class MCDropoutModel:
    name = "MC Dropout"

    def __init__(self, n_samples: int = config.MC_DROPOUT_SAMPLES,
                 seed: int = config.SEED, **dnn_kwargs):
        self.n_samples = n_samples
        self.seed = seed
        self.dnn_kwargs = dnn_kwargs
        self.model: DNNRegressor | None = None

    def fit(self, X, y, X_val=None, y_val=None):
        self.model = DNNRegressor(seed=self.seed, **self.dnn_kwargs)
        self.model.fit(X, y, X_val, y_val)
        return self

    def predict_distribution(self, X) -> tuple[np.ndarray, np.ndarray]:
        preds = self.model.predict_stochastic(X, self.n_samples, seed=self.seed)
        return preds.mean(axis=0), preds.std(axis=0)

    def predict(self, X) -> np.ndarray:
        return self.predict_distribution(X)[0]
