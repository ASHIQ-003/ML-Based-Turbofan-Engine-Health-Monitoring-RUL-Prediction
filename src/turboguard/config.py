"""Schema definitions, physical sensor metadata, and configuration utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

INDEX_COLS: list[str] = ["unit_id", "cycle"]
SETTING_COLS: list[str] = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS: list[str] = [f"s{i}" for i in range(1, 22)]
ALL_COLS: list[str] = INDEX_COLS + SETTING_COLS + SENSOR_COLS


@dataclass(frozen=True)
class SubsetSpec:
    """Expected structural specification for a NASA C-MAPSS subset."""

    name: str
    train_engines: int
    test_engines: int
    operating_conditions: int
    fault_modes: tuple[str, ...]


SUBSET_SPECS: dict[str, SubsetSpec] = {
    "FD001": SubsetSpec("FD001", 100, 100, 1, ("HPC",)),
    "FD002": SubsetSpec("FD002", 260, 259, 6, ("HPC",)),
    "FD003": SubsetSpec("FD003", 100, 100, 1, ("HPC", "Fan")),
    "FD004": SubsetSpec("FD004", 249, 248, 6, ("HPC", "Fan")),
}


@dataclass(frozen=True)
class SensorInfo:
    """Physical sensor metadata from Saxena et al. (2008), Table 2."""

    column: str
    symbol: str
    description: str
    unit: str


SENSOR_METADATA: dict[str, SensorInfo] = {
    "s1": SensorInfo("s1", "T2", "Total temperature at fan inlet", "degR"),
    "s2": SensorInfo("s2", "T24", "Total temperature at LPC outlet", "degR"),
    "s3": SensorInfo("s3", "T30", "Total temperature at HPC outlet", "degR"),
    "s4": SensorInfo("s4", "T50", "Total temperature at LPT outlet", "degR"),
    "s5": SensorInfo("s5", "P2", "Pressure at fan inlet", "psia"),
    "s6": SensorInfo("s6", "P15", "Total pressure in bypass-duct", "psia"),
    "s7": SensorInfo("s7", "P30", "Total pressure at HPC outlet", "psia"),
    "s8": SensorInfo("s8", "Nf", "Physical fan speed", "rpm"),
    "s9": SensorInfo("s9", "Nc", "Physical core speed", "rpm"),
    "s10": SensorInfo("s10", "epr", "Engine pressure ratio (P50/P2)", "--"),
    "s11": SensorInfo("s11", "Ps30", "Static pressure at HPC outlet", "psia"),
    "s12": SensorInfo("s12", "phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    "s13": SensorInfo("s13", "NRf", "Corrected fan speed", "rpm"),
    "s14": SensorInfo("s14", "NRc", "Corrected core speed", "rpm"),
    "s15": SensorInfo("s15", "BPR", "Bypass Ratio", "--"),
    "s16": SensorInfo("s16", "farB", "Burner fuel-air ratio", "--"),
    "s17": SensorInfo("s17", "htBleed", "Bleed Enthalpy", "--"),
    "s18": SensorInfo("s18", "Nf_dmd", "Demanded fan speed", "rpm"),
    "s19": SensorInfo("s19", "PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    "s20": SensorInfo("s20", "W31", "HPT coolant bleed", "lbm/s"),
    "s21": SensorInfo("s21", "W32", "LPT coolant bleed", "lbm/s"),
}


def load_config(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Load YAML experiment configuration from disk."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
