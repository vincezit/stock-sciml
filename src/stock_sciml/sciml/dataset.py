"""Multi-topology composite PDE dataset generation (Train / Val / Held-Out OOD Cuts / Super-Res)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from stock_sciml.config import StockPreset
from stock_sciml.physics.fvm_solver import solve_cut_fvm
from stock_sciml.physics.geometry import ID_CUT_TYPES, OOD_CUT_TYPES, build_cut_geometry
from stock_sciml.sciml.operators import encode_cut_inputs

Array = jax.Array


def generate_split(
    preset: StockPreset,
    *,
    n_samples: int,
    cut_types: tuple[str, ...],
    grid_n: int = 32,
    n_snaps: int = 8,
    total_time_min: float = 240.0,
    substeps_per_snap: int = 32,
    ell_cm: float = 1.6,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a curated dataset of composite butcher-cut FVM PDE trajectories."""
    rng = np.random.default_rng(seed)
    x_list, cond_list, col0_list, bath_m_list, drel_list, wr_list = [], [], [], [], [], []
    y_fields_list, y_bath_list, cut_names = [], [], []

    # JIT-compile the core FVM solver once per (grid_n, n_snaps, substeps_per_snap)
    solve_jit = jax.jit(
        lambda geom, p_kpa, wr, ph, salt, vf, vs: solve_cut_fvm(
            geom,
            preset,
            gauge_pressure_kpa=p_kpa,
            hold_time_min=total_time_min,
            release_mode="natural",
            water_to_solid_ratio=wr,
            ph=ph,
            salt_g_l=salt,
            veg_mass_frac=vf,
            veg_stage_time_min=vs,
            n_snaps=n_snaps,
            total_time_min=total_time_min,
            substeps_per_snap=substeps_per_snap,
        )
    )

    for i in range(n_samples):
        ctype = str(cut_types[i % len(cut_types)])
        if ctype in ("longitudinal_pipe", "split_canoe", "notched_pipe", "diagonal_elbow_bone"):
            size_cm = float(rng.uniform(4.8, 9.6))
            wall_cm = float(rng.uniform(0.45, 0.95))
        elif ctype in ("crosscut_ring", "eccentric_double_wall", "joint_knuckle"):
            size_cm = float(rng.uniform(2.6, 6.2))
            wall_cm = float(rng.uniform(0.40, 0.85))
        else:
            size_cm = float(rng.uniform(1.8, 5.5))
            wall_cm = 0.50

        angle_deg = float(rng.uniform(0.0, 180.0))
        meat_collar = float(rng.uniform(0.2, 1.0))

        # Sample realistic pressure-cooker & open-simmer regimes
        p_choice = rng.choice([0.0, 55.0, 80.0, 103.42, 120.0], p=[0.10, 0.10, 0.30, 0.40, 0.10])
        p_kpa = float(p_choice + rng.uniform(-3.0, 3.0))
        p_kpa = max(p_kpa, 0.0)
        water_ratio = float(rng.uniform(1.2, 3.8))
        ph = float(rng.uniform(4.8, 6.7))
        salt_g_l = float(rng.uniform(0.0, 10.0))
        veg_frac = float(rng.uniform(0.0, 0.32))
        veg_stage_frac = float(rng.choice([0.20, 0.40, 1.0], p=[0.25, 0.25, 0.50]))
        veg_stage_min = veg_stage_frac * total_time_min

        geom = build_cut_geometry(
            ctype,  # type: ignore[arg-type]
            preset,
            grid_n=grid_n,
            size_cm=size_cm,
            wall_thick_cm=wall_cm,
            angle_deg=angle_deg,
            meat_collar_cm=meat_collar,
            ell_cm=ell_cm,
        )
        res = solve_jit(
            geom,
            jnp.float32(p_kpa),
            jnp.float32(water_ratio),
            jnp.float32(ph),
            jnp.float32(salt_g_l),
            jnp.float32(veg_frac),
            jnp.float32(veg_stage_min),
        )

        x_grid, g_cond, d_rel = encode_cut_inputs(
            geom,
            preset,
            gauge_pressure_kpa=p_kpa,
            water_to_solid_ratio=water_ratio,
            ph=ph,
            salt_g_l=salt_g_l,
            veg_mass_frac=veg_frac,
            veg_stage_frac=veg_stage_frac,
            include_geodesic=True,
        )
        y_fields = jnp.concatenate([res.fields_col, res.fields_hmw], axis=0)
        y_bath = jnp.stack([res.bath_hmw_g_l, res.bath_lmw_g_l, res.off_flavor_idx], axis=-1)

        x_list.append(np.asarray(x_grid, dtype=np.float32))
        cond_list.append(np.asarray(g_cond, dtype=np.float32))
        col0_list.append(np.asarray(geom.col0, dtype=np.float32))
        bath_m_list.append(np.asarray(geom.mask_bath, dtype=np.float32))
        drel_list.append(np.asarray(d_rel, dtype=np.float32))
        wr_list.append(np.float32(water_ratio))
        y_fields_list.append(np.asarray(y_fields, dtype=np.float32))
        y_bath_list.append(np.asarray(y_bath, dtype=np.float32))
        cut_names.append(ctype)

    return {
        "x_grid": np.stack(x_list, axis=0),
        "global_cond": np.stack(cond_list, axis=0),
        "col0": np.stack(col0_list, axis=0),
        "mask_bath": np.stack(bath_m_list, axis=0),
        "d_rel": np.stack(drel_list, axis=0),
        "water_ratio": np.asarray(wr_list, dtype=np.float32),
        "y_fields": np.stack(y_fields_list, axis=0),
        "y_bath": np.stack(y_bath_list, axis=0),
        "cut_types": np.asarray(cut_names),
    }


def load_or_generate_dataset(
    preset: StockPreset,
    cache_path: str | Path,
    *,
    n_train: int = 480,
    n_val: int = 120,
    n_ood: int = 120,
    n_superres: int = 36,
    grid_n: int = 32,
    superres_n: int = 64,
    n_snaps: int = 8,
    ell_cm: float = 1.6,
) -> dict[str, dict[str, Any]]:
    """Load cached multi-split PDE dataset or generate and save it cleanly."""
    cache = Path(cache_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        raw = np.load(cache, allow_pickle=True)
        splits: dict[str, dict[str, Any]] = {}
        for split_name in ("train", "val", "ood", "superres"):
            splits[split_name] = {
                k.split("/", 1)[1]: raw[k]
                for k in raw.files
                if k.startswith(f"{split_name}/")
            }
        return splits

    # Exclude mirepoix-only cuts from single-piece bone/meat training; mirepoix enters via veg_frac
    solid_id_cuts = tuple(c for c in ID_CUT_TYPES if c != "mirepoix_chunk")
    splits = {
        "train": generate_split(
            preset, n_samples=n_train, cut_types=solid_id_cuts, grid_n=grid_n, n_snaps=n_snaps, ell_cm=ell_cm, seed=101
        ),
        "val": generate_split(
            preset, n_samples=n_val, cut_types=solid_id_cuts, grid_n=grid_n, n_snaps=n_snaps, ell_cm=ell_cm, seed=202
        ),
        "ood": generate_split(
            preset, n_samples=n_ood, cut_types=OOD_CUT_TYPES, grid_n=grid_n, n_snaps=n_snaps, ell_cm=ell_cm, seed=303
        ),
        "superres": generate_split(
            preset,
            n_samples=n_superres,
            cut_types=OOD_CUT_TYPES,
            grid_n=superres_n,
            n_snaps=n_snaps,
            substeps_per_snap=64,
            ell_cm=ell_cm,
            seed=404,
        ),
    }

    flat = {}
    for split_name, d in splits.items():
        for k, v in d.items():
            flat[f"{split_name}/{k}"] = v
    np.savez_compressed(cache, **flat)
    return splits


def to_jax_batch(split: dict[str, np.ndarray]) -> dict[str, Array]:
    """Convert numpy split dict to JAX float32 arrays (excluding string metadata)."""
    return {
        k: jnp.asarray(v, dtype=jnp.float32)
        for k, v in split.items()
        if k != "cut_types"
    }

