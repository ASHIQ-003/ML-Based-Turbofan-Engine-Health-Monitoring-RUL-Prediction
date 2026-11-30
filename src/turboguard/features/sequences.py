"""Causal sliding-window sequence construction and leakage-safe fold preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from turboguard.features.preprocessing import FoldPreprocessor


SEQUENCE_MODE_TO_TABULAR = {
    "seq_raw": "snapshot",
    "seq_baselined": "causal_baselined",
}


def build_causal_sequences(
    df: pd.DataFrame,
    feature_df: pd.DataFrame,
    seq_len: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal per-engine sliding sequences aligned row-for-row with `df`.

    For engine `unit_id` at local time index `i`, only rows `max(0, i - seq_len + 1) .. i`
    from that same engine are copied into `X_seq[row_pos, :k, :]` with valid length `k`.
    Zero future observations and zero cross-engine histories ever enter any sequence.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if len(df) != len(feature_df) or not df.index.equals(feature_df.index):
        raise ValueError("`df` and `feature_df` must share identical length and index.")

    n_rows = len(df)
    n_features = feature_df.shape[1]
    X_seq = np.zeros((n_rows, seq_len, n_features), dtype=np.float32)
    lengths = np.empty(n_rows, dtype=np.int64)

    if n_rows == 0:
        return X_seq, lengths

    work = pd.DataFrame(
        {
            "unit_id": df["unit_id"].to_numpy(),
            "cycle": df["cycle"].to_numpy(),
            "_pos": np.arange(n_rows, dtype=np.int64),
        }
    ).sort_values(["unit_id", "cycle"], kind="mergesort")

    feat_values = feature_df.to_numpy(dtype=np.float32, copy=False)
    for _, grp in work.groupby("unit_id", sort=False):
        pos = grp["_pos"].to_numpy()
        unit_feats = feat_values[pos]
        unit_len = len(pos)
        for i in range(unit_len):
            start = max(0, i - seq_len + 1)
            seg = unit_feats[start : i + 1]
            k = len(seg)
            X_seq[pos[i], :k, :] = seg
            lengths[pos[i]] = k

    return X_seq, lengths


@dataclass
class FoldSequencePreprocessor:
    """Train-only preprocessor emitting causal sequence tensors `(X_seq, lengths)`."""

    sequence_mode: str = "seq_raw"
    seq_len: int = 30
    init_baseline_cycles: int = 10
    include_cycle: bool = True
    std_threshold: float = 1e-4
    use_regime_normalization: bool = False
    n_regimes: int = 6
    scale_features: bool = True
    seed: int = 42

    tabular_prep_: FoldPreprocessor | None = field(default=None, init=False)

    def _tabular_mode(self) -> str:
        if self.sequence_mode not in SEQUENCE_MODE_TO_TABULAR:
            raise ValueError(
                f"Unsupported sequence_mode '{self.sequence_mode}'. "
                f"Expected one of {sorted(SEQUENCE_MODE_TO_TABULAR)}."
            )
        return SEQUENCE_MODE_TO_TABULAR[self.sequence_mode]

    @property
    def active_sensors_(self) -> list[str]:
        if self.tabular_prep_ is None:
            raise RuntimeError("FoldSequencePreprocessor is not fitted.")
        return self.tabular_prep_.active_sensors_

    @property
    def dropped_sensors_(self) -> list[str]:
        if self.tabular_prep_ is None:
            raise RuntimeError("FoldSequencePreprocessor is not fitted.")
        return self.tabular_prep_.dropped_sensors_

    @property
    def feature_names_(self) -> list[str]:
        if self.tabular_prep_ is None:
            raise RuntimeError("FoldSequencePreprocessor is not fitted.")
        return self.tabular_prep_.feature_names_

    def fit(self, train_df: pd.DataFrame) -> "FoldSequencePreprocessor":
        """Fit variance filter, optional regime normalization, and scaler on `train_df` only.

        For multi-regime subsets (FD002/FD004), pass use_regime_normalization=True so that
        the KMeans regime assignment and per-regime sensor standardisation are fitted exclusively
        on train_df and applied frozen at transform time — no future-data leakage.
        """
        self.tabular_prep_ = FoldPreprocessor(
            feature_mode=self._tabular_mode(),
            rolling_windows=(),
            init_baseline_cycles=self.init_baseline_cycles,
            include_cycle=self.include_cycle,
            std_threshold=self.std_threshold,
            use_regime_normalization=self.use_regime_normalization,
            n_regimes=self.n_regimes,
            scale_features=self.scale_features,
            seed=self.seed,
        )
        self.tabular_prep_.fit(train_df)
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Transform `df` using frozen train stats and build causal sliding sequences."""
        if self.tabular_prep_ is None:
            raise RuntimeError("FoldSequencePreprocessor must be fitted before transform().")
        feat_df = self.tabular_prep_.transform(df)
        return build_causal_sequences(df, feat_df, seq_len=self.seq_len)

    def fit_transform(self, train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Fit on `train_df` and return causal training sequences `(X_seq, lengths)`."""
        return self.fit(train_df).transform(train_df)
