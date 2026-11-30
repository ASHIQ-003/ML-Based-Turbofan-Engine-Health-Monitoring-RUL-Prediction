"""CLI entry point to verify raw dataset checksums, schema, and deterministic splits."""

from __future__ import annotations

from pathlib import Path

from turboguard.config import load_config
from turboguard.data.ingest import build_raw_manifest, load_subset, verify_raw_manifest
from turboguard.data.splits import generate_split_manifests


def main() -> None:
    cfg = load_config("configs/base.yaml")
    raw_dir = cfg["data"]["raw_dir"]
    manifest_path = Path(cfg["data"]["manifest_path"])

    if not manifest_path.exists():
        build_raw_manifest(raw_dir, manifest_path)
        print(f"Created raw checksum manifest: {manifest_path}")

    verified = verify_raw_manifest(raw_dir, manifest_path)
    print(f"Verified {len(verified)} raw files against {manifest_path}")

    for subset in cfg["data"]["subsets"]:
        tr_df, te_df, te_rul = load_subset(subset, raw_dir=raw_dir)
        print(
            f"  {subset}: train={tr_df.shape} ({tr_df['unit_id'].nunique()} engines), "
            f"test={te_df.shape} ({te_df['unit_id'].nunique()} engines), "
            f"RUL labels={len(te_rul)}"
        )

    split_cfg = cfg["splitting"]
    manifests = generate_split_manifests(
        raw_dir=raw_dir,
        out_dir=Path(cfg["data"]["processed_dir"]) / "splits",
        subsets=tuple(cfg["data"]["subsets"]),
        val_fraction=float(split_cfg["val_fraction"]),
        n_folds=int(split_cfg["n_cv_folds"]),
        seed=int(split_cfg["seed"]),
    )
    print(f"Generated deterministic engine-disjoint split manifests for {list(manifests)}")


if __name__ == "__main__":
    main()
