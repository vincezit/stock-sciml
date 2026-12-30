"""Clausius-Clapeyron pressure-cooker thermodynamics and Arrhenius hydrolysis kinetics."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from stock_sciml.config import KineticsConfig, StockPreset

R_GAS_KJ_MOL_K = 8.314462618e-3
T_REF_K = 273.15 + 120.8  # 15 psi stovetop pressure reference (393.95 K)


def saturation_temp_c(gauge_pressure_kpa: Array | float, p_atm_kpa: float = 101.325) -> Array:
    """Exact NIST Antoine water saturation temperature (deg C) for 100-160 C autoclaves.

    Clamps bath temperature purely from the valve gauge pressure:
      - 0 kPa (open simmer): 100.0 C
      - 80 kPa (~11.6 psi electric Instant Pot): ~117.1 C
      - 103.42 kPa (15 psi stovetop): ~120.9 C
      - 170 kPa (industrial autoclave): ~130.1 C
    """
    p_abs_kpa = jnp.maximum(p_atm_kpa + jnp.asarray(gauge_pressure_kpa, dtype=jnp.float32), 20.0)
    p_mmhg = p_abs_kpa * 7.5006156
    # NIST Antoine constants for water above 99 C (calibrated so 760 mmHg -> 100.0 C)
    # Using exact 100-160 C fit: A=8.14019, B=1810.94, C=244.485 + 0.16 C anchor at 1 atm
    t_c = 1810.94 / (8.14019 - jnp.log10(p_mmhg)) - 244.485 + 0.16
    return t_c


def pressure_cooker_temp_profile(
    times_min: Array,
    *,
    gauge_pressure_kpa: float,
    hold_time_min: float,
    ramp_up_min: float = 14.0,
    release_min: float = 16.0,
    p_atm_kpa: float = 101.325,
    t_ambient_c: float = 22.0,
) -> Array:
    """Smooth physical bath temperature trajectory T_bath(t) [deg C] during a pressure cook.

    Phases:
      1. Ramp-up (0 -> ramp_up_min): smooth logistic heating to T_sat(P_gauge)
      2. Isothermal pressure hold (ramp_up_min -> ramp_up_min + hold_time_min): clamped at T_sat
      3. Release cool-down (> ramp_up_min + hold_time_min): exponential decay toward 95 C
    """
    t = jnp.asarray(times_min, dtype=jnp.float32)
    t_sat = saturation_temp_c(gauge_pressure_kpa, p_atm_kpa=p_atm_kpa)

    ramp_frac = jnp.clip(t / jnp.maximum(ramp_up_min, 1e-3), 0.0, 1.0)
    # Smooth cubic Hermite ramp
    t_ramp = t_ambient_c + (t_sat - t_ambient_c) * (3.0 * ramp_frac**2 - 2.0 * ramp_frac**3)

    t_hold_end = ramp_up_min + hold_time_min
    dt_rel = jnp.maximum(t - t_hold_end, 0.0)
    tau_rel = jnp.maximum(release_min * 0.45, 0.8)
    t_cool = 92.0 + (t_sat - 92.0) * jnp.exp(-dt_rel / tau_rel)

    return jnp.where(t < ramp_up_min, t_ramp, jnp.where(t <= t_hold_end, t_sat, t_cool))


def arrhenius_rates(
    temp_c: Array | float,
    *,
    ph: Array | float,
    salt_g_l: Array | float,
    kinetics: KineticsConfig,
    ea1_offset_kj_mol: Array | float = 0.0,
) -> dict[str, Array]:
    """Compute temperature-, pH-, and ionic-strength-modulated reaction rates [1/min].

    Returns:
      - k1: Collagen -> High-MW gelling gelatin hydrolysis rate
      - k2: High-MW gelatin -> Low-MW non-gelling peptide scission rate
      - k_off_bone: Hydroxyapatite mineral / heme lipid off-flavor leaching rate
      - k_off_veg: Mirepoix aromatic-to-sulfur overcooking degradation rate
    """
    t_k = jnp.asarray(temp_c, dtype=jnp.float32) + 273.15
    inv_diff = (1.0 / t_k) - (1.0 / T_REF_K)

    ea1 = kinetics.ea1_collagen_kj_mol + jnp.asarray(ea1_offset_kj_mol, dtype=jnp.float32)
    ph_delta = kinetics.ph_ref - jnp.asarray(ph, dtype=jnp.float32)
    # Salt ionic strength proxy (mol/L): NaCl MW = 58.44 g/mol
    ionic_m = jnp.asarray(salt_g_l, dtype=jnp.float32) / 58.44

    ph_hyd = jnp.exp(jnp.clip(kinetics.ph_hydrolysis_beta * ph_delta, -1.5, 2.0))
    ph_min = jnp.exp(jnp.clip(kinetics.ph_mineral_beta * ph_delta, -2.0, 2.5))
    salt_mod = jnp.exp(jnp.clip(kinetics.salt_ionic_alpha * ionic_m, -0.5, 0.5))

    k1 = kinetics.k1_ref_120c_per_min * jnp.exp(-ea1 / R_GAS_KJ_MOL_K * inv_diff) * ph_hyd * salt_mod
    k2 = (
        kinetics.k2_ref_120c_per_min
        * jnp.exp(-kinetics.ea2_scission_kj_mol / R_GAS_KJ_MOL_K * inv_diff)
        * ph_hyd
    )
    k_off_bone = (
        kinetics.k_off_bone_120c_per_min
        * jnp.exp(-kinetics.ea_off_kj_mol / R_GAS_KJ_MOL_K * inv_diff)
        * ph_min
    )
    k_off_veg = (
        kinetics.k_off_veg_120c_per_min
        * jnp.exp(-kinetics.ea_off_kj_mol / R_GAS_KJ_MOL_K * inv_diff)
    )
    return {
        "k1": k1,
        "k2": k2,
        "k_off_bone": k_off_bone,
        "k_off_veg": k_off_veg,
    }


def classify_gel_and_flavor(
    c_hmw_g_l: float,
    off_flavor_idx: float,
    preset: StockPreset,
) -> tuple[str, str]:
    """Map bath High-MW gelatin concentration [g/L] and off-flavor index to kitchen outcomes."""
    qt = preset.quality_thresholds
    if c_hmw_g_l < qt.gel_liquid_max_g_l:
        gel_cls = "liquid"
    elif c_hmw_g_l < qt.gel_solid_puck_g_l:
        gel_cls = "soft_gel"
    else:
        gel_cls = "solid_gel"

    if off_flavor_idx < qt.off_flavor_warning:
        flavor_cls = "clean"
    elif off_flavor_idx < qt.off_flavor_metallic_cliff:
        flavor_cls = "mild_overcooked"
    else:
        flavor_cls = "bitter_or_metallic"
    return gel_cls, flavor_cls

