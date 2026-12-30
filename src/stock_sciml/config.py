"""Configuration loader for swappable culinary stock and industrial autoclave presets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


@dataclass(frozen=True)
class ThermodynamicsConfig:
    p_atm_kpa: float
    default_gauge_pressure_kpa: float
    ramp_up_min: float
    natural_release_min: float
    quick_release_min: float


@dataclass(frozen=True)
class KineticsConfig:
    ea1_collagen_kj_mol: float
    k1_ref_120c_per_min: float
    ea2_scission_kj_mol: float
    k2_ref_120c_per_min: float
    ea_off_kj_mol: float
    k_off_bone_120c_per_min: float
    k_off_veg_120c_per_min: float
    ph_ref: float
    ph_hydrolysis_beta: float
    ph_mineral_beta: float
    salt_ionic_alpha: float


@dataclass(frozen=True)
class TransportConfig:
    domain_cm: float
    d_bath_cm2_min: float
    d_meat_cm2_min: float
    d_trabecular_cm2_min: float
    d_cortical_cm2_min: float
    d_veg_cm2_min: float
    porosity_opening_eta: float
    robin_mass_transfer_cm_min: float


@dataclass(frozen=True)
class CompositionConfig:
    col_meat_g_cm3: float
    col_trabecular_g_cm3: float
    col_cortical_g_cm3: float
    col_veg_g_cm3: float
    bio_ea1_sigma_kj_mol: float
    bio_diff_log_sigma: float


@dataclass(frozen=True)
class QualityThresholdsConfig:
    gel_liquid_max_g_l: float
    gel_soft_set_g_l: float
    gel_solid_puck_g_l: float
    off_flavor_warning: float
    off_flavor_metallic_cliff: float


@dataclass(frozen=True)
class StockPreset:
    name: str
    display_name: str
    domain_type: str
    description: str
    thermodynamics: ThermodynamicsConfig
    kinetics: KineticsConfig
    transport: TransportConfig
    composition: CompositionConfig
    quality_thresholds: QualityThresholdsConfig


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    return cls(**data)


def load_preset(name_or_path: str | Path) -> StockPreset:
    """Load a YAML preset by name (e.g. 'beef_pressure_stock') or explicit file path."""
    path = Path(name_or_path)
    if not path.exists():
        candidate = CONFIGS_DIR / f"{name_or_path}.yaml"
        if candidate.exists():
            path = candidate
        else:
            raise FileNotFoundError(
                f"Preset '{name_or_path}' not found at {path} or {candidate}."
            )

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return StockPreset(
        name=raw["name"],
        display_name=raw["display_name"],
        domain_type=raw["domain_type"],
        description=raw.get("description", ""),
        thermodynamics=_from_dict(ThermodynamicsConfig, raw["thermodynamics"]),
        kinetics=_from_dict(KineticsConfig, raw["kinetics"]),
        transport=_from_dict(TransportConfig, raw["transport"]),
        composition=_from_dict(CompositionConfig, raw["composition"]),
        quality_thresholds=_from_dict(QualityThresholdsConfig, raw["quality_thresholds"]),
    )

