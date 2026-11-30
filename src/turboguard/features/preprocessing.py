"""Train-only preprocessing pipeline with optional operating-regime normalization."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from turboguard.config import SENSOR_COLS, SETTING_COLS
from turboguard.features.causal import build_feature_matrix


@dataclass
class FoldPreprocessor:
    """Leakage-safe preprocessor fitted strictly on a single training partition.

    Supports both single-regime subsets (FD001: use_regime_normalization=False)
    and multi-regime subsets (FD002/FD004: use_regime_normalization=True).
    """

    feature_mode: str = "causal_temporal"
    rolling_windows: tuple[int, ...] = (5, 15, 30)
    init_baseline_cycles: int = 10
    include_cycle: bool = True
    std_threshold: float = 1e-4
    use_regime_normalization: bool = False
    n_regimes: int = 6
    scale_features: bool = True
    seed: int = 42

    active_sensors_: list[str] = field(default_factory=list, init=False)
    dropped_sensors_: list[str] = field(default_factory=list, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)
    setting_scaler_: StandardScaler | None = field(default=None, init=False)
    regime_kmeans_: KMeans | None = field(default=None, init=False)
    regime_stats_: dict[int, tuple[pd.Series, pd.Series]] = field(default_factory=dict, init=False)
    feature_scaler_: StandardScaler | None = field(default=None, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def _fit_regime_stats(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit regime centroids and per-regime sensor mean/std on train_df only."""
        self.setting_scaler_ = StandardScaler()
        x_set = self.setting_scaler_.fit_transform(train_df[SETTING_COLS].to_numpy(dtype=np.float64))
        self.regime_kmeans_ = KMeans(n_clusters=self.n_regimes, n_init=10, random_state=self.seed)
        regimes = self.regime_kmeans_.fit_predict(x_set)

        work = train_df.copy()
        work["_regime"] = regimes
        self.regime_stats_ = {}
        for reg_id, grp in work.groupby("_regime"):
            mean_s = grp[SENSOR_COLS].mean()
            std_s = grp[SENSOR_COLS].std().fillna(0.0)
            self.regime_stats_[int(reg_id)] = (mean_s, std_s)
        return self._apply_regime_normalization(train_df, regimes)

    def _apply_regime_normalization(self, df: pd.DataFrame, regimes: np.ndarray | None = None) -> pd.DataFrame:
        """Normalize sensor columns per operating regime using frozen train stats."""
        if regimes is None:
            if self.setting_scaler_ is None or self.regime_kmeans_ is None:
                raise RuntimeError("Regime normalizer is not fitted.")
            x_set = self.setting_scaler_.transform(df[SETTING_COLS].to_numpy(dtype=np.float64))
            regimes = self.regime_kmeans_.predict(x_set)

        out = df.copy()
        sensor_block = out[SENSOR_COLS].to_numpy(dtype=np.float64).copy()
        for reg_id, (mean_s, std_s) in self.regime_stats_.items():
            mask = regimes == reg_id
            if not np.any(mask):
                continue
            safe_std = std_s.where(std_s > 1e-8, 1.0).to_numpy(dtype=np.float64)
            sensor_block[mask] = (sensor_block[mask] - mean_s.to_numpy(dtype=np.float64)) / safe_std
        out[SENSOR_COLS] = sensor_block
        return out

    def fit(self, train_df: pd.DataFrame) -> "FoldPreprocessor":
        """Fit variance filter, optional regime normalizer, and feature scaler on train_df."""
        if self.use_regime_normalization:
            working_df = self._fit_regime_stats(train_df)
            # Check within-regime std so regime-only sensors (e.g. s1, s5, s18, s19) are dropped.
            regimes = self.regime_kmeans_.predict(  # type: ignore[union-attr]
                self.setting_scaler_.transform(train_df[SETTING_COLS].to_numpy(dtype=np.float64))  # type: ignore[union-attr]
            )
            tmp = train_df[SENSOR_COLS].copy()
            tmp["_regime"] = regimes
            sensor_stds = tmp.groupby("_regime")[SENSOR_COLS].std().mean(axis=0)
        else:
            working_df = train_df
            sensor_stds = train_df[SENSOR_COLS].std()

        self.active_sensors_ = [c for c in SENSOR_COLS if float(sensor_stds[c]) >= self.std_threshold]
        self.dropped_sensors_ = [c for c in SENSOR_COLS if c not in self.active_sensors_]

        feat_df = build_feature_matrix(
            working_df,
            sensor_cols=self.active_sensors_,
            feature_mode=self.feature_mode,
            rolling_windows=self.rolling_windows,
            init_baseline_cycles=self.init_baseline_cycles,
            include_cycle=self.include_cycle,
        )
        self.feature_names_ = list(feat_df.columns)

        if self.scale_features:
            self.feature_scaler_ = StandardScaler()
            self.feature_scaler_.fit(feat_df.to_numpy(dtype=np.float64))
        else:
            self.feature_scaler_ = None

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any partition using strictly frozen training statistics."""
        if not self.is_fitted_:
            raise RuntimeError("FoldPreprocessor must be fitted before calling transform().")

        working_df = self._apply_regime_normalization(df) if self.use_regime_normalization else df
        feat_df = build_feature_matrix(
            working_df,
            sensor_cols=self.active_sensors_,
            feature_mode=self.feature_mode,
            rolling_windows=self.rolling_windows,
            init_baseline_cycles=self.init_baseline_cycles,
            include_cycle=self.include_cycle,
        )
        feat_df = feat_df[self.feature_names_]
        if self.feature_scaler_ is not None:
            scaled = self.feature_scaler_.transform(feat_df.to_numpy(dtype=np.float64))
            return pd.DataFrame(scaled, columns=self.feature_names_, index=feat_df.index)
        return feat_df

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on train_df and return transformed training features."""
        return self.fit(train_df).transform(train_df)
