"""Raw C-MAPSS dataset checksum verification and validated table loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from turboguard.config import ALL_COLS, SUBSET_SPECS


def compute_file_hashes(filepath: Path) -> dict[str, Any]:
    """Compute file size, MD5, and SHA-256 digests without loading entire file twice."""
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with filepath.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return {
        "size_bytes": filepath.stat().st_size,
        "md5": md5.hexdigest(),
        "sha256": sha256.hexdigest(),
    }


def build_raw_manifest(raw_dir: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    """Scan immutable raw directory and write SHA-256/MD5 manifest JSON."""
    raw_root = Path(raw_dir)
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_root}")

    files_record: dict[str, Any] = {}
    for entry in sorted(raw_root.iterdir()):
        if entry.is_file():
            files_record[entry.name] = compute_file_hashes(entry)

    manifest = {
        "dataset": "NASA C-MAPSS (Zenodo 15346912)",
        "raw_dir": str(raw_root.as_posix()),
        "files": files_record,
    }
    out_path = Path(manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_raw_manifest(raw_dir: str | Path, manifest_path: str | Path) -> list[str]:
    """Verify every file in the manifest exists and matches size & SHA-256."""
    raw_root = Path(raw_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    verified_files: list[str] = []

    for filename, expected in manifest["files"].items():
        target = raw_root / filename
        if not target.is_file():
            raise FileNotFoundError(f"Missing raw file required by manifest: {target}")
        actual = compute_file_hashes(target)
        if actual["sha256"] != expected["sha256"] or actual["size_bytes"] != expected["size_bytes"]:
            raise ValueError(
                f"Checksum or size mismatch for {filename}: "
                f"expected sha256={expected['sha256']}, got {actual['sha256']}"
            )
        verified_files.append(filename)
    return verified_files


def _validate_trajectory_table(df: pd.DataFrame, source_name: str) -> None:
    """Enforce C-MAPSS schema invariants: non-null, unique monotonic cycles."""
    if df.shape[1] != len(ALL_COLS):
        raise ValueError(f"{source_name}: expected {len(ALL_COLS)} columns, found {df.shape[1]}")
    if df.isna().any().any():
        raise ValueError(f"{source_name}: unexpected missing/NaN values detected")
    if not np.isfinite(df.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{source_name}: non-finite values detected")
    if df.duplicated(subset=["unit_id", "cycle"]).any():
        raise ValueError(f"{source_name}: duplicate (unit_id, cycle) rows detected")

    # Verify each engine trajectory starts at cycle 1 and increments consecutively by 1.
    grouped = df.groupby("unit_id", sort=False)["cycle"]
    for unit_id, cycles in grouped:
        arr = cycles.to_numpy()
        expected = np.arange(1, len(arr) + 1, dtype=arr.dtype)
        if not np.array_equal(arr, expected):
            raise ValueError(
                f"{source_name}: unit_id={unit_id} has non-consecutive or out-of-order cycles"
            )


def load_cmapss_table(filepath: str | Path) -> pd.DataFrame:
    """Load and validate a single C-MAPSS train or test text file."""
    path = Path(filepath)
    df = pd.read_csv(path, sep=r"\s+", header=None, names=ALL_COLS)
    df["unit_id"] = df["unit_id"].astype(np.int64)
    df["cycle"] = df["cycle"].astype(np.int64)
    _validate_trajectory_table(df, path.name)
    return df


def load_subset(
    subset: str,
    raw_dir: str | Path = "data/raw",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load and validate train, test, and true terminal RUL series for FD001-FD004."""
    if subset not in SUBSET_SPECS:
        raise ValueError(f"Unsupported subset '{subset}'. Expected one of {list(SUBSET_SPECS)}")
    spec = SUBSET_SPECS[subset]
    root = Path(raw_dir)

    train_df = load_cmapss_table(root / f"train_{subset}.txt")
    test_df = load_cmapss_table(root / f"test_{subset}.txt")
    rul_values = pd.read_csv(root / f"RUL_{subset}.txt", sep=r"\s+", header=None).iloc[:, 0]
    rul_values = rul_values.astype(np.int64)
    rul_values.index = pd.Index(sorted(test_df["unit_id"].unique()), name="unit_id")
    rul_values.name = "rul"

    n_train = train_df["unit_id"].nunique()
    n_test = test_df["unit_id"].nunique()
    if n_train != spec.train_engines:
        raise ValueError(f"{subset}: expected {spec.train_engines} train engines, found {n_train}")
    if n_test != spec.test_engines or len(rul_values) != spec.test_engines:
        raise ValueError(
            f"{subset}: expected {spec.test_engines} test engines and RUL labels, "
            f"found {n_test} / {len(rul_values)}"
        )
    return train_df, test_df, rul_values
