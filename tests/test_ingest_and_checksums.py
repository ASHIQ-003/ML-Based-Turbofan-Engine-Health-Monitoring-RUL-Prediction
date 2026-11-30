"""Tests for raw C-MAPSS manifest checksums and schema integrity."""

from __future__ import annotations

from pathlib import Path

from turboguard.config import ALL_COLS, SUBSET_SPECS
from turboguard.data.ingest import load_subset, verify_raw_manifest


def test_raw_manifest_exists_and_verifies() -> None:
    manifest_path = Path("data/manifests/raw_checksums.json")
    assert manifest_path.is_file(), "Run scripts/verify_data.py to generate raw manifest."
    verified = verify_raw_manifest("data/raw", manifest_path)
    assert "CMAPSSData.zip" in verified
    for subset in SUBSET_SPECS:
        assert f"train_{subset}.txt" in verified
        assert f"test_{subset}.txt" in verified
        assert f"RUL_{subset}.txt" in verified


def test_all_subsets_load_cleanly() -> None:
    for subset, spec in SUBSET_SPECS.items():
        tr_df, te_df, rul = load_subset(subset, raw_dir="data/raw")
        assert list(tr_df.columns) == ALL_COLS
        assert list(te_df.columns) == ALL_COLS
        assert tr_df["unit_id"].nunique() == spec.train_engines
        assert te_df["unit_id"].nunique() == spec.test_engines
        assert len(rul) == spec.test_engines
        assert (rul >= 0).all()
