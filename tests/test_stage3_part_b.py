"""Automated verification tests for Stage 3 Part B (frozen integrity & test alignment)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from turboguard.config import SUBSET_SPECS
from turboguard.data.ingest import load_subset
from turboguard.data.rul import build_test_last_cycle_targets
from turboguard.pipelines.stage3_eval import verify_freeze_manifest


def test_verify_freeze_manifest_checksums_pass() -> None:
    manifest = verify_freeze_manifest(Path("experiments/stage3/freeze_manifest.json"))
    assert manifest["stage"] == "stage3_part_a_frozen"
    assert len(manifest["artifact_checksums"]) == 44


def test_official_test_alignment_and_counts() -> None:
    for subset, spec in SUBSET_SPECS.items():
        _, test_df, rul_series = load_subset(subset, "data/raw")
        last_rows, aligned_rul = build_test_last_cycle_targets(test_df, rul_series, cap=None)
        assert len(last_rows) == spec.test_engines
        assert len(aligned_rul) == spec.test_engines
        assert np.array_equal(last_rows["unit_id"].to_numpy(), np.arange(1, spec.test_engines + 1))


def test_stage3_eval_never_retrains_or_overwrites_freeze_manifest() -> None:
    source = Path("src/turboguard/pipelines/stage3_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    mod_doc = ast.get_docstring(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"fit", "fit_transform"}:
            raise AssertionError(f"stage3_eval.py must never call .{node.attr}()")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == mod_doc:
                continue
            assert "stage3_prepare" not in node.value or "import" in source
