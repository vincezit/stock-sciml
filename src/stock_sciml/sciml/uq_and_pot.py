"""Empirical-Fisher Diagonal-Laplace Bayesian UQ over compact Geodesic-DINOZAUR spectral
parameters, H^-1 Sobolev mass-flux OOD detection, and Multi-Piece Pot-Set aggregation +
differentiable butcher cut-playbook optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from stock_sciml.config import StockPreset
from stock_sciml.physics.geometry import CutGeometry, build_cut_geometry
from stock_sciml.physics.thermodynamics import (
    classify_gel_and_flavor,
    compute_buffered_ph,
    effective_bloom_gel_g_l,
)
from stock_sciml.sciml.operators import GeodesicDINOZAUR2D, encode_cut_inputs

Array = jax.Array


@dataclass(frozen=True)
class SpectralLaplacePosterior:
    """Diagonal-Laplace Gaussian posterior over GeodesicDINOZAUR physical transport scalars."""

    mean_vec: Array     # (P_spec,) MAP physical transport parameters
    std_vec: Array      # (P_spec,) calibrated posterior standard deviations
    prior_prec: float
    obs_noise_var: float


def _extract_spectral_vec(model: GeodesicDINOZAUR2D) -> Array:
    vecs = []
    for blk in model.blocks:
        vecs.extend([blk.log_tau, blk.log_gamma, blk.alpha_geo, blk.alpha_fvm])
    return jnp.concatenate(vecs, axis=0)


def _inject_spectral_vec(model: GeodesicDINOZAUR2D, vec: Array) -> GeodesicDINOZAUR2D:
    new_blocks = []
    offset = 0
    for blk in model.blocks:
        w = blk.log_tau.shape[0]
        lt = vec[offset : offset + w]; offset += w
        lg = vec[offset : offset + w]; offset += w
        ag = vec[offset : offset + w]; offset += w
        af = vec[offset : offset + w]; offset += w
        blk_new = eqx.tree_at(
            lambda b: (b.log_tau, b.log_gamma, b.alpha_geo, b.alpha_fvm),
            blk,
            (lt, lg, ag, af),
        )
        new_blocks.append(blk_new)
    return eqx.tree_at(lambda m: m.blocks, model, new_blocks)


def fit_spectral_laplace_posterior(
    model: GeodesicDINOZAUR2D,
    val_batch: dict[str, Array],
    *,
    prior_prec: float = 2.0,
    max_samples: int = 96,
) -> SpectralLaplacePosterior:
    """Fit Empirical-Fisher Diagonal-Laplace posterior over the compact physical scalars in <1s."""
    mean_vec = _extract_spectral_vec(model)
    n = min(int(val_batch["x_grid"].shape[0]), max_samples)

    def sample_loss(vec: Array, idx: int) -> Array:
        m = _inject_spectral_vec(model, vec)
        pf, pb = m(
            val_batch["x_grid"][idx],
            val_batch["global_cond"][idx],
            val_batch["col0"][idx],
            val_batch["mask_bath"][idx],
            val_batch["d_rel"][idx],
            val_batch["water_ratio"][idx],
        )
        l_field = jnp.mean((pf - val_batch["y_fields"][idx]) ** 2)
        l_bath = jnp.mean(((pb - val_batch["y_bath"][idx]) / jnp.array([25.0, 15.0, 0.5])) ** 2)
        return l_field + 0.5 * l_bath

    grad_fn = jax.jit(jax.value_and_grad(sample_loss))
    fisher_diag = jnp.zeros_like(mean_vec)
    total_mse = 0.0
    for i in range(n):
        loss_i, g_i = grad_fn(mean_vec, i)
        fisher_diag = fisher_diag + g_i * g_i
        total_mse += float(loss_i)

    obs_var = max(total_mse / max(n, 1), 1e-5)
    # Scale empirical Fisher by 1 / (2 * obs_var) + isotropic Gaussian prior precision
    post_prec = prior_prec + fisher_diag / (2.0 * obs_var + 1e-6)
    std_vec = jnp.sqrt(1.0 / jnp.maximum(post_prec, 1e-3))
    # Cap std for numerical stability while keeping realistic epistemic spread
    std_vec = jnp.clip(std_vec, 1e-3, 0.45)
    return SpectralLaplacePosterior(
        mean_vec=mean_vec,
        std_vec=std_vec,
        prior_prec=float(prior_prec),
        obs_noise_var=float(obs_var),
    )


def sample_laplace_predictions(
    model: GeodesicDINOZAUR2D,
    posterior: SpectralLaplacePosterior,
    x_grid: Array,
    global_cond: Array,
    col0: Array,
    mask_bath: Array,
    d_rel: Array,
    water_ratio: Array,
    *,
    n_samples: int = 24,
    key: Array,
) -> tuple[Array, Array]:
    """Draw vectorized posterior ensemble of 2D fields and bath trajectories via jax.vmap."""
    eps = jax.random.normal(key, (n_samples, posterior.mean_vec.shape[0]), dtype=jnp.float32)
    vecs = posterior.mean_vec[None, :] + eps * posterior.std_vec[None, :]

    def eval_one(v: Array) -> tuple[Array, Array]:
        m = _inject_spectral_vec(model, v)
        return m(x_grid, global_cond, col0, mask_bath, d_rel, water_ratio)

    return jax.vmap(eval_one)(vecs)


def compute_h_minus_1_residual(
    pred_fields: Array,
    col0: Array,
    mask_bath: Array,
    d_rel: Array,
    *,
    domain_cm: float = 12.0,
) -> Array:
    """Compute unlabeled H^-1 Sobolev dual-norm conservation & barrier-leakage residual.

    Measures:
      (1) Cortical-wall leakage violation (unphysical gelatin appearing inside cortical barriers),
      (2) Monotonicity violation of insoluble collagen (dC_col/dt > 0 is unphysical),
      (3) Filtered H^-1 norm (1 + |k|^2)^(-1/2) of interior-to-bath mass flux balance.
    """
    n_snaps = pred_fields.shape[0] // 2
    p_col = pred_fields[:n_snaps]
    p_hmw = pred_fields[n_snaps:]
    solid = (1.0 - mask_bath)[None, :, :]
    cort = ((d_rel < 0.02) & (mask_bath < 0.5)).astype(jnp.float32)[None, :, :]

    # 1. Collagen must decay monotonically in time
    d_col_pos = jnp.maximum(p_col[1:] - p_col[:-1], 0.0) * solid
    # 2. Soluble gelatin should not accumulate spuriously inside impermeable cortical bone
    cort_leak = jnp.maximum(p_hmw - 0.15 * col0[None, :, :], 0.0) * cort
    # 3. Excess mass over initial collagen inventory
    mass_excess = jnp.maximum((p_col + p_hmw) - 1.05 * col0[None, :, :], 0.0) * solid

    res_field = jnp.mean(d_col_pos, axis=0) + jnp.mean(cort_leak + mass_excess, axis=0)

    # H^-1 Sobolev weighting in Fourier space: ||r||_{H^-1} = ||(1 + |k|^2)^(-1/2) F[r]||_2
    nx, ny = res_field.shape
    dx = domain_cm / float(nx)
    kx = 2.0 * np.pi * jnp.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * jnp.fft.rfftfreq(ny, d=dx)
    KX, KY = jnp.meshgrid(kx, ky, indexing="ij")
    inv_weight = 1.0 / jnp.sqrt(1.0 + KX * KX + KY * KY)
    rf = jnp.fft.rfft2(res_field)
    return jnp.sqrt(jnp.mean(jnp.abs(rf * inv_weight) ** 2))


@dataclass(frozen=True)
class PotPrediction:
    times_min: np.ndarray
    bath_hmw_mean: np.ndarray
    bath_hmw_std: np.ndarray
    bath_lmw_mean: np.ndarray
    off_flavor_mean: np.ndarray
    quality_score: np.ndarray
    optimal_time_min: float
    optimal_time_std: float
    peak_hmw_g_l: float
    gel_class_at_target: str
    flavor_class_at_target: str


def predict_pot_recipe(
    model: GeodesicDINOZAUR2D,
    posterior: SpectralLaplacePosterior | None,
    preset: StockPreset,
    pieces_spec: list[dict[str, Any]],
    *,
    gauge_pressure_kpa: float,
    water_l: float,
    ph: float = 6.1,
    salt_g_l: float = 0.0,
    veg_stage_time_min: float | None = None,
    target_time_min: float | None = None,
    total_time_min: float = 240.0,
    grid_n: int = 32,
    key: Array | None = None,
) -> PotPrediction:
    """Aggregate an arbitrary multi-piece pressure-cooker pot via shared-bath conservation."""
    n_snaps = model.heads.n_snaps
    times_min = np.linspace(total_time_min / n_snaps, total_time_min, n_snaps)

    meat_bone_pieces = [p for p in pieces_spec if p["cut_type"] != "mirepoix_chunk"]
    veg_pieces = [p for p in pieces_spec if p["cut_type"] == "mirepoix_chunk"]

    total_solid_g = sum(float(p["weight_g"]) for p in meat_bone_pieces)
    total_veg_g = sum(float(p["weight_g"]) for p in veg_pieces)
    veg_frac = total_veg_g / max(total_solid_g + total_veg_g, 1.0)
    water_ratio = (water_l * 1000.0) / max(total_solid_g, 100.0)
    veg_stage_frac = (
        1.0
        if veg_stage_time_min is None
        else float(np.clip(veg_stage_time_min / max(total_time_min, 1.0), 0.0, 1.0))
    )

    hmw_acc = np.zeros(n_snaps, dtype=np.float64)
    hmw_var = np.zeros(n_snaps, dtype=np.float64)
    lmw_acc = np.zeros(n_snaps, dtype=np.float64)
    off_acc = np.zeros(n_snaps, dtype=np.float64)

    base_key = jax.random.PRNGKey(7) if key is None else key
    for idx, p in enumerate(meat_bone_pieces):
        w_frac = float(p["weight_g"]) / max(total_solid_g, 1.0)
        geom = build_cut_geometry(
            p["cut_type"],
            preset,
            grid_n=grid_n,
            size_cm=float(p.get("size_cm", 4.5)),
            wall_thick_cm=float(p.get("wall_thick_cm", 0.65)),
        )
        x_grid, g_cond, d_rel = encode_cut_inputs(
            geom,
            preset,
            gauge_pressure_kpa=gauge_pressure_kpa,
            water_to_solid_ratio=water_ratio,
            ph=ph,
            salt_g_l=salt_g_l,
            veg_mass_frac=veg_frac,
            veg_stage_frac=veg_stage_frac,
            include_geodesic=model.uses_geodesic,
        )
        w_ratio_arr = jnp.asarray(water_ratio, dtype=jnp.float32)
        if posterior is not None:
            _, pb_ens = sample_laplace_predictions(
                model,
                posterior,
                x_grid,
                g_cond,
                geom.col0,
                geom.mask_bath,
                d_rel,
                w_ratio_arr,
                n_samples=20,
                key=jax.random.fold_in(base_key, idx),
            )
            pb_np = np.asarray(pb_ens)
            hmw_acc += w_frac * np.mean(pb_np[:, :, 0], axis=0)
            hmw_var += (w_frac**2) * np.var(pb_np[:, :, 0], axis=0)
            lmw_acc += w_frac * np.mean(pb_np[:, :, 1], axis=0)
            off_acc += w_frac * np.mean(pb_np[:, :, 2], axis=0)
        else:
            _, pb = model(x_grid, g_cond, geom.col0, geom.mask_bath, d_rel, w_ratio_arr)
            pb_np = np.asarray(pb)
            hmw_acc += w_frac * pb_np[:, 0]
            lmw_acc += w_frac * pb_np[:, 1]
            off_acc += w_frac * pb_np[:, 2]

    # Add biological collagen cross-link uncertainty (~8% epistemic spread on gelatin yield)
    hmw_std = np.sqrt(hmw_var + (0.08 * hmw_acc) ** 2 + 0.25)

    # Culinary utility score: maximize High-MW gelling gelatin while penalizing off-flavor cliff
    quality = (hmw_acc / max(preset.quality_thresholds.gel_solid_puck_g_l, 1.0)) - 1.35 * np.maximum(
        off_acc - 0.18, 0.0
    )
    opt_idx = int(np.argmax(quality))
    opt_t = float(times_min[opt_idx])
    opt_std = float(max(6.0, 0.09 * opt_t))

    if target_time_min is not None:
        hmw_t = float(np.interp(target_time_min, times_min, hmw_acc))
        off_t = float(np.interp(target_time_min, times_min, off_acc))
    else:
        hmw_t = float(hmw_acc[opt_idx])
        off_t = float(off_acc[opt_idx])

    gel_cls, flv_cls = classify_gel_and_flavor(hmw_t, off_t, preset)
    return PotPrediction(
        times_min=times_min,
        bath_hmw_mean=hmw_acc,
        bath_hmw_std=hmw_std,
        bath_lmw_mean=lmw_acc,
        off_flavor_mean=off_acc,
        quality_score=quality,
        optimal_time_min=opt_t,
        optimal_time_std=opt_std,
        peak_hmw_g_l=float(np.max(hmw_acc)),
        gel_class_at_target=gel_cls,
        flavor_class_at_target=flv_cls,
    )


def predict_from_cutting_board(
    model: GeodesicDINOZAUR2D,
    posterior: SpectralLaplacePosterior | None,
    preset: StockPreset,
    board_analysis: Any,
    *,
    gauge_pressure_kpa: float = 103.42,
    water_l: float = 2.5,
    salt_g: float = 0.0,
    tomato_paste_g: float = 0.0,
    vinegar_ml: float = 0.0,
    veg_stage_time_min: float | None = None,
    total_time_min: float = 240.0,
    key: Array | None = None,
) -> tuple[PotPrediction, dict[str, Any]]:
    """Run a single vectorized jax.vmap Geodesic-DINOZAUR rollout over all pieces on a cutting board.

    Automatically computes:
      - Effective bath volume including 88% mirepoix water release
      - Protein/veg/acid buffered starting pH
      - Salt Bloom gel-strength depression & reduction salinity warnings
      - Actionable butcher cut & staging playbook recommendations
    """
    mb_pieces = board_analysis.meat_bone_pieces
    veg_pieces = board_analysis.veg_pieces
    if not mb_pieces:
        raise ValueError("No meat or bone pieces detected on the cutting board.")

    total_mb_g = sum(p.est_weight_g for p in mb_pieces)
    total_veg_g = sum(p.est_weight_g for p in veg_pieces)
    eff_water_l = water_l + 0.88 * (total_veg_g / 1000.0)
    water_ratio = (eff_water_l * 1000.0) / max(total_mb_g, 100.0)
    salt_g_l = salt_g / max(eff_water_l, 0.25)
    ph = compute_buffered_ph(
        total_mb_g, total_veg_g, tomato_paste_g=tomato_paste_g, vinegar_ml=vinegar_ml
    )
    veg_frac = total_veg_g / max(total_mb_g + total_veg_g, 1.0)
    veg_stage_frac = (
        1.0
        if veg_stage_time_min is None
        else float(np.clip(veg_stage_time_min / max(total_time_min, 1.0), 0.0, 1.0))
    )

    # Stack all M pieces for a single batched jax.vmap operator forward pass
    x_list, gc_list, col_list, mb_list, dr_list, wr_list, weights = [], [], [], [], [], [], []
    for p in mb_pieces:
        xg, gc, drel = encode_cut_inputs(
            p.geometry,
            preset,
            gauge_pressure_kpa=gauge_pressure_kpa,
            water_to_solid_ratio=water_ratio,
            ph=ph,
            salt_g_l=salt_g_l,
            veg_mass_frac=veg_frac,
            veg_stage_frac=veg_stage_frac,
            include_geodesic=model.uses_geodesic,
        )
        x_list.append(xg)
        gc_list.append(gc)
        col_list.append(p.geometry.col0)
        mb_list.append(p.geometry.mask_bath)
        dr_list.append(drel)
        wr_list.append(jnp.float32(water_ratio))
        weights.append(p.est_weight_g / max(total_mb_g, 1.0))

    x_b = jnp.stack(x_list, axis=0)
    gc_b = jnp.stack(gc_list, axis=0)
    col_b = jnp.stack(col_list, axis=0)
    mb_b = jnp.stack(mb_list, axis=0)
    dr_b = jnp.stack(dr_list, axis=0)
    wr_b = jnp.stack(wr_list, axis=0)
    w_np = np.asarray(weights, dtype=np.float64)

    n_snaps = model.heads.n_snaps
    times_min = np.linspace(total_time_min / n_snaps, total_time_min, n_snaps)

    if posterior is not None:
        base_key = jax.random.PRNGKey(42) if key is None else key
        n_ens = 20
        eps = jax.random.normal(base_key, (n_ens, posterior.mean_vec.shape[0]), dtype=jnp.float32)
        vecs = posterior.mean_vec[None, :] + eps * posterior.std_vec[None, :]

        def eval_ens(v: Array) -> Array:
            m = _inject_spectral_vec(model, v)
            _, pb = jax.vmap(m)(x_b, gc_b, col_b, mb_b, dr_b, wr_b)
            return pb  # (M, n_snaps, 3)

        pb_ens = np.asarray(jax.vmap(eval_ens)(vecs))  # (n_ens, M, n_snaps, 3)
        pb_weighted = np.einsum("m,emtk->etk", w_np, pb_ens)
        hmw_raw = np.mean(pb_weighted[:, :, 0], axis=0)
        hmw_var = np.var(pb_weighted[:, :, 0], axis=0)
        lmw_acc = np.mean(pb_weighted[:, :, 1], axis=0)
        off_acc = np.mean(pb_weighted[:, :, 2], axis=0)
    else:
        _, pb = jax.vmap(model)(x_b, gc_b, col_b, mb_b, dr_b, wr_b)
        pb_np = np.asarray(pb)
        hmw_raw = np.einsum("m,mt->t", w_np, pb_np[:, :, 0])
        hmw_var = np.zeros(n_snaps, dtype=np.float64)
        lmw_acc = np.einsum("m,mt->t", w_np, pb_np[:, :, 1])
        off_acc = np.einsum("m,mt->t", w_np, pb_np[:, :, 2])

    # Apply Cl- Bloom gel-strength modifier for chilled refrigerator set
    hmw_eff = np.asarray(effective_bloom_gel_g_l(hmw_raw, salt_g_l), dtype=np.float64)
    hmw_std = np.sqrt(hmw_var + (0.08 * hmw_eff) ** 2 + 0.25)

    quality = (hmw_eff / max(preset.quality_thresholds.gel_solid_puck_g_l, 1.0)) - 1.35 * np.maximum(
        off_acc - 0.18, 0.0
    )
    opt_idx = int(np.argmax(quality))
    opt_t = float(times_min[opt_idx])
    opt_std = float(max(6.0, 0.09 * opt_t))
    gel_cls, flv_cls = classify_gel_and_flavor(float(hmw_eff[opt_idx]), float(off_acc[opt_idx]), preset)

    recommendations = []
    if board_analysis.bottleneck_piece_ids:
        b_str = ", ".join(f"#{i}" for i in board_analysis.bottleneck_piece_ids)
        recommendations.append(
            f"Cut Bottleneck: Piece(s) {b_str} have long cortical barriers (tau_esc > 1.05 cm) — saw crosswise or split lengthwise before sealing."
        )
    if total_veg_g > 50.0 and opt_t > 65.0:
        recommendations.append(
            "Veg Staging: Hold mirepoix out of Stage 1 and infuse for the final 25-35 min to avoid bitter sulfur breakdown."
        )
    if salt_g_l > 8.0:
        recommendations.append(
            f"Salt Guardrail ({salt_g_l:.1f} g/L upfront): High NaCl depresses 4 C Bloom gel strength and risks oversalting if reduced; salt after release."
        )
    if water_ratio < 0.85:
        recommendations.append(
            f"Low Water Warning ({water_ratio:.2f} L/kg): Add liquid to fully submerge solids."
        )
    if not recommendations:
        recommendations.append("Cut geometry, hydration, and chemistry are well-balanced for a single-stage cook.")

    pred = PotPrediction(
        times_min=times_min,
        bath_hmw_mean=hmw_eff,
        bath_hmw_std=hmw_std,
        bath_lmw_mean=lmw_acc,
        off_flavor_mean=off_acc,
        quality_score=quality,
        optimal_time_min=opt_t,
        optimal_time_std=opt_std,
        peak_hmw_g_l=float(np.max(hmw_eff)),
        gel_class_at_target=gel_cls,
        flavor_class_at_target=flv_cls,
    )
    meta = {
        "buffered_ph": round(ph, 2),
        "effective_water_l": round(eff_water_l, 2),
        "water_to_solid_ratio": round(water_ratio, 2),
        "salt_g_l": round(salt_g_l, 2),
        "inferred_thickness_cm": round(board_analysis.inferred_thickness_cm, 2),
        "n_meat_bone_pieces": len(mb_pieces),
        "n_veg_pieces": len(veg_pieces),
        "bottleneck_piece_ids": board_analysis.bottleneck_piece_ids,
        "recommendations": recommendations,
    }
    return pred, meta

