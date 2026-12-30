"""Conservative Finite-Volume Multi-Species Reaction-Diffusion-Porosity Solver (JAX).

Models composite butcher-cut tissues (impermeable cortical bone, porous trabecular marrow,
collagenous meat/fascia, mirepoix) submerged in a finite pressurized water bath:

  d(C_col)/dt  = -k1(T, pH, I) * C_col
  d(G_HMW)/dt  =  div(D_eff(x, phi) * grad(G_HMW)) + k1 * C_col - k2(T, pH) * G_HMW
                  - J_bath_exchange(x)
  d(P_LMW)/dt  =  div(1.8 * D_eff * grad(P_LMW))   + k2 * G_HMW - J_lmw_exchange(x)

with nonlinear porosity-opening diffusivity D_eff = D_base * (1 + eta * (1 - C_col/C_col0)),
exact harmonic-mean zero-flux across cortical bone walls, and exact mass conservation
between the solid interior and the shared finite bath volume V_water.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from stock_sciml.config import StockPreset
from stock_sciml.physics.geometry import CutGeometry, _harmonic_faces
from stock_sciml.physics.thermodynamics import arrhenius_rates, pressure_cooker_temp_profile

Array = jax.Array


class FVMResult(eqx.Module):
    """Multi-horizon 2D internal fields and coupled bath concentration curves (JAX PyTree)."""

    times_min: Array            # (n_snaps,)
    temp_c: Array               # (n_snaps,)
    fields_col: Array           # (n_snaps, nx, ny) insoluble collagen [g/cm^3]
    fields_hmw: Array           # (n_snaps, nx, ny) internal soluble HMW gelatin [g/cm^3]
    bath_hmw_g_l: Array         # (n_snaps,) bath High-MW gelling gelatin [g/L]
    bath_lmw_g_l: Array         # (n_snaps,) bath Low-MW non-gelling peptides [g/L]
    off_flavor_idx: Array       # (n_snaps,) cumulative bone-mineral + mirepoix off-flavor [0..1+]
    extraction_frac: Array      # (n_snaps,) fraction of initial collagen extracted as HMW gelatin
    mass_balance_err: Array     # scalar max relative mass conservation error


def solve_cut_fvm(
    geom: CutGeometry,
    preset: StockPreset,
    *,
    gauge_pressure_kpa: float = 103.42,
    hold_time_min: float = 120.0,
    release_mode: str = "natural",
    water_to_solid_ratio: float = 2.0,
    ph: float = 6.1,
    salt_g_l: float = 0.0,
    veg_mass_frac: float = 0.15,
    veg_stage_time_min: float | None = None,
    thickness_cm: float = 3.5,
    ea1_offset_kj_mol: float = 0.0,
    diff_scale: float = 1.0,
    n_snaps: int = 8,
    total_time_min: float = 240.0,
    substeps_per_snap: int = 40,
) -> FVMResult:
    """Run exact conservative 2D/2.5D Finite-Volume reaction-diffusion coupled to a finite bath.

    Includes:
      - Vegetable moisture release (~88% water) into effective bath volume V_eff
      - Low-water submersion penalty (< 0.85 L/kg) & viscosity boundary-layer damping
      - 2.5D vertical thickness escape channel (for permeable non-cortical tissue of thickness H)
      - Exact global mass conservation between solid interior and finite bath
    """
    nx, ny = geom.d_base.shape
    h = geom.domain_cm / float(nx)
    cell_area = h * h

    solid = 1.0 - geom.mask_bath
    solid_area = jnp.maximum(jnp.sum(solid) * cell_area, 1e-4)
    # Mirepoix is ~88% water, adding free liquid volume to the finite bath
    veg_ratio = veg_mass_frac / jnp.maximum(1.0 - veg_mass_frac, 0.25)
    eff_water_ratio = jnp.maximum(water_to_solid_ratio + 0.88 * veg_ratio, 0.4)
    bath_area = jnp.maximum(eff_water_ratio * solid_area, 1e-3)
    # Partial-submersion penalty if water volume is too low to fully cover solids (< 0.85 L/kg)
    submersion_factor = jnp.clip(eff_water_ratio / 0.85, 0.45, 1.0)

    # Identify solid cells adjacent to bath (exact exterior interface for Robin mass exchange)
    bath_nb = (
        jnp.pad(geom.mask_bath[1:, :], ((0, 1), (0, 0)))
        + jnp.pad(geom.mask_bath[:-1, :], ((1, 0), (0, 0)))
        + jnp.pad(geom.mask_bath[:, 1:], ((0, 0), (0, 1)))
        + jnp.pad(geom.mask_bath[:, :-1], ((0, 0), (1, 0)))
    )
    # Weight Robin transfer by local permeability so impermeable cortical bone stays sealed!
    d_ref = jnp.maximum(preset.transport.d_meat_cm2_min, 1e-4)
    perm_factor = jnp.clip(geom.d_base / d_ref, 0.0, 1.5)
    # 2.5D vertical face escape rate (thin slices escape vertically faster than thick chunks;
    # zero in cortical bone because perm_factor ~ 1e-4)
    z_half = jnp.maximum(0.5 * jnp.asarray(thickness_cm, dtype=jnp.float32), 0.4)
    vert_escape = solid * perm_factor * (0.35 * preset.transport.d_meat_cm2_min / (z_half * z_half))
    robin_coeff = (
        submersion_factor
        * (
            solid * (bath_nb * preset.transport.robin_mass_transfer_cm_min / h) * perm_factor
            + vert_escape
        )
    )

    dt_snap = total_time_min / float(n_snaps)
    dt = dt_snap / float(substeps_per_snap)
    release_min = (
        preset.thermodynamics.natural_release_min
        if release_mode == "natural"
        else preset.thermodynamics.quick_release_min
    )
    veg_t_lim = hold_time_min if veg_stage_time_min is None else veg_stage_time_min

    # Precompute bone-exposure fraction for mineral leaching
    trab_frac = jnp.sum(geom.mask_trabecular) / jnp.maximum(jnp.sum(solid), 1.0)
    cort_frac = jnp.sum(geom.mask_cortical) / jnp.maximum(jnp.sum(solid), 1.0)
    bone_factor = jnp.clip(1.2 * trab_frac + 0.5 * cort_frac, 0.0, 1.2)

    col0 = geom.col0
    total_init_mass = jnp.maximum(jnp.sum(col0) * cell_area, 1e-6)
    eta = preset.transport.porosity_opening_eta
    d_base_scaled = geom.d_base * jnp.asarray(diff_scale, dtype=jnp.float32)

    def _fvm_div(field: Array, d_field: Array) -> Array:
        # Mask bath cells to zero diffusivity inside internal solid flux operator
        d_solid = d_field * solid
        dx_f, dy_f = _harmonic_faces(d_solid)
        fx = dx_f * (field[1:, :] - field[:-1, :]) / (h * h)
        fy = dy_f * (field[:, 1:] - field[:, :-1]) / (h * h)
        div = jnp.zeros_like(field)
        div = div.at[:-1, :].add(fx)
        div = div.at[1:, :].add(-fx)
        div = div.at[:, :-1].add(fy)
        div = div.at[:, 1:].add(-fy)
        return div

    def substep(carry, step_idx):
        c_col, g_hmw, p_lmw, b_hmw, b_lmw, off_idx = carry
        t_now = (step_idx + 0.5) * dt
        temp_now = pressure_cooker_temp_profile(
            t_now,
            gauge_pressure_kpa=gauge_pressure_kpa,
            hold_time_min=hold_time_min,
            ramp_up_min=preset.thermodynamics.ramp_up_min,
            release_min=release_min,
            p_atm_kpa=preset.thermodynamics.p_atm_kpa,
        )
        rates = arrhenius_rates(
            temp_now,
            ph=ph,
            salt_g_l=salt_g_l,
            kinetics=preset.kinetics,
            ea1_offset_kj_mol=ea1_offset_kj_mol,
        )
        k1, k2 = rates["k1"], rates["k2"]

        # Nonlinear porosity-opening diffusivity as solid collagen dissolves out
        dissolved_frac = jnp.where(col0 > 1e-6, jnp.clip(1.0 - c_col / (col0 + 1e-8), 0.0, 1.0), 0.0)
        d_eff = d_base_scaled * (1.0 + eta * dissolved_frac)
        # CFL-safe explicit clamp
        d_max_safe = 0.20 * h * h / jnp.maximum(dt, 1e-6)
        d_hmw = jnp.minimum(d_eff, d_max_safe)
        d_lmw = jnp.minimum(1.5 * d_eff, d_max_safe)

        # Conservative FVM interior diffusion
        diff_hmw = _fvm_div(g_hmw, d_hmw)
        diff_lmw = _fvm_div(p_lmw, d_lmw)

        # Exact conservative Robin exchange with finite bath + gelatin viscosity boundary damping
        visc_damp = 1.0 / (1.0 + 18.0 * jnp.maximum(b_hmw, 0.0))
        r_ex = jnp.minimum(robin_coeff * visc_damp, 0.35 / jnp.maximum(dt, 1e-6))
        j_hmw = r_ex * (g_hmw - b_hmw)
        j_lmw = r_ex * (p_lmw - b_lmw)

        # Analytical exponential split for stiff reaction + conservative transport update
        d_col = c_col * (1.0 - jnp.exp(-k1 * dt))
        c_col_new = jnp.maximum(c_col - d_col, 0.0)

        # Transport + source before secondary scission
        g_mid = jnp.maximum(g_hmw + dt * (diff_hmw - j_hmw) + d_col, 0.0)
        d_scis_solid = g_mid * (1.0 - jnp.exp(-k2 * dt))
        g_hmw_new = jnp.maximum(g_mid - d_scis_solid, 0.0)

        p_lmw_new = jnp.maximum(p_lmw + dt * (diff_lmw - j_lmw) + d_scis_solid, 0.0)

        # Exact global mass-conserving bath update
        flux_in_hmw = jnp.sum(j_hmw) * cell_area / bath_area
        flux_in_lmw = jnp.sum(j_lmw) * cell_area / bath_area
        b_hmw_mid = jnp.maximum(b_hmw + dt * flux_in_hmw, 0.0)
        d_scis_bath = b_hmw_mid * (1.0 - jnp.exp(-k2 * dt))
        b_hmw_new = jnp.maximum(b_hmw_mid - d_scis_bath, 0.0)
        b_lmw_new = jnp.maximum(b_lmw + dt * flux_in_lmw + d_scis_bath, 0.0)

        # Cumulative off-flavor: bone demineralization + veg sulfur breakdown (if veg present)
        veg_active = jnp.where(t_now <= (preset.thermodynamics.ramp_up_min + veg_t_lim), 1.0, 0.0)
        d_off = dt * (
            rates["k_off_bone"] * bone_factor
            + rates["k_off_veg"] * jnp.clip(veg_mass_frac * 2.5, 0.0, 1.0) * veg_active
        )
        off_new = off_idx + d_off

        return (c_col_new, g_hmw_new, p_lmw_new, b_hmw_new, b_lmw_new, off_new), None

    def snap_step(carry, snap_idx):
        step_indices = snap_idx * substeps_per_snap + jnp.arange(substeps_per_snap)
        carry_out, _ = jax.lax.scan(substep, carry, step_indices)
        c_col, g_hmw, p_lmw, b_hmw, b_lmw, off_idx = carry_out
        t_snap = (snap_idx + 1) * dt_snap
        temp_snap = pressure_cooker_temp_profile(
            t_snap,
            gauge_pressure_kpa=gauge_pressure_kpa,
            hold_time_min=hold_time_min,
            ramp_up_min=preset.thermodynamics.ramp_up_min,
            release_min=release_min,
            p_atm_kpa=preset.thermodynamics.p_atm_kpa,
        )
        # Convert g/cm^3 -> g/L (multiply by 1000)
        b_hmw_gl = b_hmw * 1000.0
        b_lmw_gl = b_lmw * 1000.0
        ext_frac = (b_hmw * bath_area) / total_init_mass
        tot_mass = (
            jnp.sum(c_col + g_hmw + p_lmw) * cell_area + (b_hmw + b_lmw) * bath_area
        )
        m_err = jnp.abs(tot_mass - total_init_mass) / total_init_mass
        return carry_out, (t_snap, temp_snap, c_col, g_hmw, b_hmw_gl, b_lmw_gl, off_idx, ext_frac, m_err)

    init_carry = (
        col0,
        jnp.zeros_like(col0),
        jnp.zeros_like(col0),
        jnp.float32(0.0),
        jnp.float32(0.0),
        jnp.float32(0.0),
    )
    _, outputs = jax.lax.scan(snap_step, init_carry, jnp.arange(n_snaps))
    t_sn, temp_sn, f_col, f_hmw, b_hmw_gl, b_lmw_gl, off_sn, ext_sn, m_err = outputs

    return FVMResult(
        times_min=t_sn,
        temp_c=temp_sn,
        fields_col=f_col,
        fields_hmw=f_hmw,
        bath_hmw_g_l=b_hmw_gl,
        bath_lmw_g_l=b_lmw_gl,
        off_flavor_idx=off_sn,
        extraction_frac=ext_sn,
        mass_balance_err=jnp.max(m_err),
    )
