"""GRU sequence classifier for multi-horizon OOM warning.

Consumes the dataset's raw window tensors (sequences.npz, rows aligned with
tabular.csv). One network predicts all horizons; the BCE loss is masked for
censored labels and positive-weighted per horizon. Normalization statistics
come from the training split only; early stopping on validation loss with
best-weights restore; isotonic calibration on validation, per horizon.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from torch import nn

from psi_memory.dataset.signals import feature_set_signals


class GRUClassifier(nn.Module):
    def __init__(self, n_signals: int, n_outputs: int, hidden: int = 48):
        super().__init__()
        self.gru = nn.GRU(n_signals, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                  nn.Linear(hidden // 2, n_outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return self.head(h[-1])


class FittedGRU:
    def __init__(self, model, mean, std, indices, calibrators, horizons):
        self.model, self.mean, self.std = model, mean, std
        self.indices, self.calibrators, self.horizons = indices, calibrators, horizons
        self.name = "gru"

    def raw(self, X: np.ndarray) -> np.ndarray:
        x = (X[:, :, self.indices] - self.mean) / self.std
        x = np.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
        self.model.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(x), 4096):
                out.append(torch.sigmoid(self.model(torch.from_numpy(x[start:start + 4096]))).numpy())
        return np.concatenate(out) if out else np.empty((0, len(self.horizons)))

    def predict(self, X: np.ndarray, horizon_index: int) -> np.ndarray:
        raw = self.raw(X)[:, horizon_index]
        calibrator = self.calibrators[horizon_index]
        return calibrator.predict(raw) if calibrator is not None else raw


def fit_gru_oof(X: np.ndarray, y: np.ndarray, trainval, all_signals: list[str],
                feature_set: str, normalized: bool, seed: int, horizons: list[float],
                n_folds: int = 5, epochs: int = 12) -> tuple["FittedGRU", np.ndarray]:
    """Nested validation for the GRU (D38): fixed-epoch training (no early
    stopping, so OOF scores are not tuned on themselves), OOF raw scores over
    train+val for thresholds and calibration, final refit on train+val."""
    from psi_memory.models.classifiers import oof_folds

    index = trainval.index.to_numpy()
    oof = np.zeros((len(index), y.shape[1]))
    for fit_idx, pred_idx in oof_folds(trainval, n_folds, seed):
        fold = fit_gru(X, y, index[fit_idx], None, all_signals, feature_set, normalized,
                       seed, horizons, epochs=epochs, patience=epochs)
        oof[pred_idx] = fold.raw(X[index[pred_idx]])
    final = fit_gru(X, y, index, None, all_signals, feature_set, normalized, seed,
                    horizons, epochs=epochs, patience=epochs)
    for j in range(len(horizons)):
        yj = y[index, j]
        keep = yj >= 0
        if keep.any() and 0 < yj[keep].sum() < keep.sum():
            calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            calibrator.fit(oof[keep, j], yj[keep])
            final.calibrators[j] = calibrator
    return final, oof


def fit_gru(X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray | None,
            all_signals: list[str], feature_set: str, normalized: bool, seed: int,
            horizons: list[float], epochs: int = 25, patience: int = 4,
            batch_size: int = 256, lr: float = 2e-3) -> FittedGRU:
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    torch.set_num_threads(int(os.environ.get("PSI_N_JOBS", "8")))
    indices = [all_signals.index(s) for s in feature_set_signals(feature_set, normalized)]
    Xtr = X[train_idx][:, :, indices]
    mean = np.nanmean(Xtr.reshape(-1, len(indices)), axis=0)
    std = np.nanstd(Xtr.reshape(-1, len(indices)), axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    def tensors(idx):
        x = (X[idx][:, :, indices] - mean) / std
        x = np.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y[idx].astype(np.float32))

    xtr, ytr = tensors(train_idx)
    xva, yva = tensors(val_idx) if val_idx is not None else (None, None)
    mask_tr = ytr >= 0
    pos = (ytr.clamp(min=0) * mask_tr).sum(0)
    neg = ((1 - ytr.clamp(min=0)) * mask_tr).sum(0)
    pos_weight = (neg / pos.clamp(min=1)).clamp(max=200.0)
    model = GRUClassifier(len(indices), y.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    def masked_loss(logits, target):
        mask = (target >= 0).float()
        return (loss_fn(logits, target.clamp(min=0)) * mask).sum() / mask.sum().clamp(min=1)

    generator = torch.Generator().manual_seed(seed)
    best_state, best_val, stale = None, float("inf"), 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(xtr), generator=generator)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = masked_loss(model(xtr[batch]), ytr[batch])
            loss.backward()
            optimizer.step()
        if xva is None:
            continue  # fixed-epoch training (nested validation, D38)
        model.eval()
        with torch.no_grad():
            val_loss = float(masked_loss(model(xva), yva))
        if val_loss < best_val - 1e-5:
            best_val, stale = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    fitted = FittedGRU(model, mean, std, indices, [None] * len(horizons), horizons)
    if val_idx is None:
        return fitted
    raw_val = fitted.raw(X[val_idx])
    for j in range(len(horizons)):
        yv = y[val_idx, j]
        keep = yv >= 0
        if keep.any() and 0 < yv[keep].sum() < keep.sum():
            calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            calibrator.fit(raw_val[keep, j], yv[keep])
            fitted.calibrators[j] = calibrator
    return fitted
