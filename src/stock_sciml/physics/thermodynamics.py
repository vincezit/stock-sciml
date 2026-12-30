"""Clausius-Clapeyron pressure-cooker thermodynamics and Arrhenius hydrolysis kinetics."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from stock_sciml.config import KineticsConfig, StockPreset

R_GAS_KJ_MOL_K = 8.314462618e-3
T_REF_K = 273.15 + 120.8  # 15 psi stovetop pressure reference (393.95 K)


def saturation_temp_c(
    gauge_pressure_kpa: Array | float,
    p_atm_kpa: float = 101.325,
    salt_g_l: Array | float = 0.0,
) -> Array:
    """Exact NIST Antoine water saturation temperature (deg C) + NaCl boiling-point elevation.

    Clamps bath temperature purely from the valve gauge pressure (+ minor colligative salt shift):
      - 0 kPa (open simmer): 100.0 C
      - 80 kPa (~11.6 psi electric Instant Pot): ~117.1 C
      - 103.42 kPa (15 psi stovetop): ~120.9 C
      - 170 kPa (industrial autoclave): ~130.1 C
    """
    p_abs_kpa = jnp.maximum(p_atm_kpa + jnp.asarray(gauge_pressure_kpa, dtype=jnp.float32), 20.0)
    p_mmhg = p_abs_kpa * 7.5006156
    t_c = 1810.94 / (8.14019 - jnp.log10(p_mmhg)) - 244.485 + 0.16
    # Colligative boiling-point elevation: i * K_b * m = 2 * 0.512 * (salt_g_l / 58.44)
    delta_tb = 0.01752 * jnp.maximum(jnp.asarray(salt_g_l, dtype=jnp.float32), 0.0)
    return t_c + delta_tb


def compute_buffered_ph(
    meat_bone_g: float,
    veg_g: float,
    *,
    tomato_paste_g: float = 0.0,
    vinegar_ml: float = 0.0,
    base_ph: float = 6.3,
) -> float:
    """Compute realistic protein-buffered starting broth pH from weighed ingredients.

    Meat/bone proteins buffer near pH 6.3; mirepoix (onion/carrot/celery) sits near pH 5.6;
    tomato paste (~4.3) and vinegar (~2.5) shift pH downward in proportion to buffer capacity.
    """
    m_meat = max(float(meat_bone_g), 1.0)
    m_veg = max(float(veg_g), 0.0)
    m_tom = max(float(tomato_paste_g), 0.0)
    v_vin = max(float(vinegar_ml), 0.0)

    # Effective buffer weights (protein has ~2.5x buffer capacity of veg; vinegar is strong acid)
    w_meat = 2.5 * m_meat
    w_veg = 1.0 * m_veg
    w_tom = 3.5 * m_tom
    w_vin = 18.0 * v_vin
    ph = (w_meat * base_ph + w_veg * 5.6 + w_tom * 4.3 + w_vin * 2.6) / (
        w_meat + w_veg + w_tom + w_vin
    )
    return float(max(3.8, min(7.0, ph)))


def effective_bloom_gel_g_l(c_hmw_g_l: Array | float, salt_g_l: Array | float) -> Array:
    """Effective chilled (4 C) gel-forming strength accounting for Cl- triple-helix depression.

    High upfront NaCl (>15 g/L) shields electrostatic bonds during gelatin renaturation on
    cooling, depressing Bloom gel strength by ~10-20% relative to unsalted stock.
    """
    salt = jnp.maximum(jnp.asarray(salt_g_l, dtype=jnp.float32), 0.0)
    bloom_factor = 1.0 / (1.0 + 0.0085 * jnp.maximum(salt - 5.0, 0.0))
    return jnp.asarray(c_hmw_g_l, dtype=jnp.float32) * bloom_factor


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
    # Moderate salt (5-15 g/L) mildly enhances myofibrillar salting-in; high salt (>20 g/L)
    # causes osmotic pore contraction and reduces extraction rate
    salting_in = 1.0 + 0.08 * jnp.exp(-((ionic_m - 0.18) / 0.14) ** 2)
    salt_mod = salting_in * jnp.exp(jnp.clip(kinetics.salt_ionic_alpha * jnp.maximum(ionic_m - 0.15, 0.0), -0.4, 0.2))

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
    k_arom_veg = 0.055 * jnp.exp(-95.0 / R_GAS_KJ_MOL_K * inv_diff)
    k_off_veg = (
        kinetics.k_off_veg_120c_per_min
        * jnp.exp(-kinetics.ea_off_kj_mol / R_GAS_KJ_MOL_K * inv_diff)
    )
    return {
        "k1": k1,
        "k2": k2,
        "k_off_bone": k_off_bone,
        "k_arom_veg": k_arom_veg,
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

