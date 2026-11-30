"""PyTorch causal LSTM regressor with engine-disjoint internal early stopping."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from turboguard.data.splits import assert_engine_disjoint
from turboguard.features.sequences import FoldSequencePreprocessor


def set_torch_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_inner_train_es_units(
    unit_ids: np.ndarray,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition training-fold engines into disjoint fit and early-stopping engine IDs."""
    unique_units = np.sort(np.unique(unit_ids))
    if len(unique_units) < 2:
        raise ValueError("Need at least 2 training engines to hold out an internal early-stopping engine.")
    n_es = max(1, int(round(len(unique_units) * val_fraction)))
    n_es = min(n_es, len(unique_units) - 1)
    perm = np.random.default_rng(seed).permutation(unique_units)
    es_units = np.sort(perm[:n_es])
    fit_units = np.sort(perm[n_es:])
    assert_engine_disjoint(fit_units, es_units)
    return fit_units, es_units


class CausalLSTMNet(nn.Module):
    """Multi-layer causal LSTM with packed variable-length sequence encoding."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        head_hidden = max(16, hidden_size // 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        return self.head(h_n[-1]).squeeze(-1)


@dataclass
class LSTMSequenceRegressor:
    """Leakage-free sequence regressor fitting scaling & early stopping within train partition only."""

    sequence_mode: str = "seq_raw"
    seq_len: int = 30
    init_baseline_cycles: int = 10
    include_cycle: bool = True
    std_threshold: float = 1.0e-4
    use_regime_normalization: bool = False
    n_regimes: int = 6
    scale_features: bool = True

    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    batch_size: int = 256
    max_epochs: int = 60
    patience: int = 10
    early_stop_val_fraction: float = 0.15
    grad_clip_norm: float = 1.0
    seed: int = 42

    seq_prep_: FoldSequencePreprocessor | None = field(default=None, init=False)
    model_: CausalLSTMNet | None = field(default=None, init=False)
    y_shift_: float = field(default=0.0, init=False)
    y_scale_: float = field(default=1.0, init=False)
    inner_fit_units_: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64), init=False)
    inner_es_units_: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64), init=False)
    diagnostics_: dict[str, Any] = field(default_factory=dict, init=False)

    def _predict_tensors(
        self,
        model: CausalLSTMNet,
        x_seq: np.ndarray,
        lengths: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        model.eval()
        preds: list[np.ndarray] = []
        n_rows = len(x_seq)
        with torch.no_grad():
            for start in range(0, n_rows, batch_size):
                end = min(start + batch_size, n_rows)
                xb = torch.from_numpy(x_seq[start:end])
                lb = torch.from_numpy(lengths[start:end])
                out = model(xb, lb).cpu().numpy()
                preds.append(out * self.y_scale_ + self.y_shift_)
        return np.concatenate(preds, axis=0).astype(np.float64, copy=False)

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "LSTMSequenceRegressor":
        """Fit sequence preprocessor and LSTM strictly within `train_df`."""
        if len(train_df) != len(y_train):
            raise ValueError("`train_df` and `y_train` must have identical length.")

        set_torch_seed(self.seed)
        fit_units, es_units = split_inner_train_es_units(
            train_df["unit_id"].to_numpy(),
            val_fraction=self.early_stop_val_fraction,
            seed=self.seed,
        )
        self.inner_fit_units_ = fit_units
        self.inner_es_units_ = es_units

        fit_mask = train_df["unit_id"].isin(fit_units).to_numpy()
        es_mask = train_df["unit_id"].isin(es_units).to_numpy()
        fit_df = train_df.loc[fit_mask].copy()
        es_df = train_df.loc[es_mask].copy()
        y_fit = np.asarray(y_train, dtype=np.float64)[fit_mask]
        y_es = np.asarray(y_train, dtype=np.float64)[es_mask]

        self.seq_prep_ = FoldSequencePreprocessor(
            sequence_mode=self.sequence_mode,
            seq_len=self.seq_len,
            init_baseline_cycles=self.init_baseline_cycles,
            include_cycle=self.include_cycle,
            std_threshold=self.std_threshold,
            use_regime_normalization=self.use_regime_normalization,
            n_regimes=self.n_regimes,
            scale_features=self.scale_features,
            seed=self.seed,
        )
        x_fit, l_fit = self.seq_prep_.fit_transform(fit_df)
        x_es, l_es = self.seq_prep_.transform(es_df)

        # Standardize regression targets on inner-fit units only so MSE gradient magnitudes stay invariant across cap_125/uncapped.
        self.y_shift_ = float(np.mean(y_fit))
        self.y_scale_ = max(float(np.std(y_fit)), 1.0)
        y_fit_z = ((y_fit - self.y_shift_) / self.y_scale_).astype(np.float32)

        model = CausalLSTMNet(
            input_size=x_fit.shape[2],
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4
        )
        criterion = nn.MSELoss()

        loader_gen = torch.Generator().manual_seed(self.seed)
        train_ds = TensorDataset(
            torch.from_numpy(x_fit),
            torch.from_numpy(l_fit),
            torch.from_numpy(y_fit_z),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            generator=loader_gen,
        )

        best_es_rmse = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 0
        no_improve = 0
        epochs_run = 0

        for epoch in range(1, self.max_epochs + 1):
            model.train()
            for xb, lb, yb in train_loader:
                optimizer.zero_grad(set_to_none=True)
                pred_z = model(xb, lb)
                loss = criterion(pred_z, yb)
                loss.backward()
                if self.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip_norm)
                optimizer.step()

            es_pred = np.clip(
                self._predict_tensors(model, x_es, l_es, batch_size=max(self.batch_size, 512)),
                a_min=0.0,
                a_max=None,
            )
            es_rmse = float(np.sqrt(np.mean((es_pred - y_es) ** 2)))
            scheduler.step(es_rmse)
            epochs_run = epoch

            if es_rmse < best_es_rmse - 1e-4:
                best_es_rmse = es_rmse
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        model.load_state_dict(best_state)
        self.model_ = model
        self.diagnostics_ = {
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "inner_es_rmse": best_es_rmse,
            "n_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "inner_fit_n_engines": int(len(fit_units)),
            "inner_es_n_engines": int(len(es_units)),
        }
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict RUL for every row of `df` using frozen scaler and trained LSTM weights."""
        if self.model_ is None or self.seq_prep_ is None:
            raise RuntimeError("LSTMSequenceRegressor must be fitted before predict().")
        x_seq, lengths = self.seq_prep_.transform(df)
        return self._predict_tensors(self.model_, x_seq, lengths, batch_size=max(self.batch_size, 512))
