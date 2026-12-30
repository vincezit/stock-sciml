"""Zero-Shot 32 -> 64 Super-Resolution Stress Test on a REAL Photograph Geometry (Osso Buco).

Extracts the real asymmetric beef shank + teardrop cortical bone wall + pink marrow core
from `benchmarks/test_photos/osso_buco.jpg` onto a 64x64 physical grid, solves the exact
64x64 FVM multi-tissue PDE ground truth, and evaluates zero-shot 32 -> 64 generalization
of DenseCompositeFNO2D vs. GeodesicDINOZAUR2D v2 (never trained on real photos!).

Usage:
  uv run python scripts/eval_real_photo_superres.py --out_dir experiments
"""

from __future__ import annotations

import argparse
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from stock_sciml.config import REPO_ROOT, load_preset
from stock_sciml.physics.fvm_solver import solve_cut_fvm
from stock_sciml.physics.geometry import CutGeometry, geometry_from_labels
from stock_sciml.sciml.dataset import load_or_generate_dataset, to_jax_batch
from stock_sciml.sciml.operators import (
    DenseCompositeFNO2D,
    GeodesicDINOZAUR2D,
    encode_cut_inputs,
)
from stock_sciml.sciml.training import train_operator
from stock_sciml.vision.cutting_board import _srgb_to_lab


def extract_real_osso_buco_64(image_path: Path, preset, grid_n: int = 64) -> CutGeometry:
    """Extract clean 64x64 real Osso Buco tissue geometry (meat + warm-ivory cortical ring + marrow)."""
    img = Image.open(image_path).convert("RGB").resize((256, 256), Image.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    lab = _srgb_to_lab(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.sqrt(a * a + b * b)

    # Foreground excluding white background, soft shadow, and green rosemary sprig
    is_herb = (a < -4.0) & (L < 85.0)
    fg = (~((L > 86.0) & (chroma < 12.0))) & (~((L > 45.0) & (chroma < 10.0))) & (~is_herb)
    # Keep largest connected component (the intact osso buco shank)
    lbl, n = ndimage.label(fg)
    sizes = [int(np.sum(lbl == i)) for i in range(1, n + 1)]
    shank = lbl == (int(np.argmax(sizes)) + 1)
    shank = ndimage.binary_fill_holes(shank)

    # Bone+marrow teardrop is the bright low-redness region inside the shank
    bone_region = shank & (L > 56.0) & (a < 32.0)
    b_lbl, bn = ndimage.label(bone_region)
    if bn > 0:
        bsizes = [int(np.sum(b_lbl == i)) for i in range(1, bn + 1)]
        bone_main = b_lbl == (int(np.argmax(bsizes)) + 1)
        bone_main = ndimage.binary_fill_holes(bone_main)
    else:
        bone_main = np.zeros_like(shank)

    # Outer dense ivory-beige rim of bone_main = impermeable cortical wall; inner pink = marrow
    inner_marrow = ndimage.binary_erosion(bone_main, iterations=7)
    cort_wall = bone_main & (~inner_marrow)

    tissue_hi = np.zeros((256, 256), dtype=np.int32)
    tissue_hi[shank] = 1
    tissue_hi[inner_marrow] = 2
    tissue_hi[cort_wall] = 3

    # Center shank into canonical 64x64 grid preserving physical ~10.2 cm width inside 12 cm box
    ys, xs = np.where(shank)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = tissue_hi[y0 : y1 + 1, x0 : x1 + 1]
    pad_n = max(crop.shape)
    sq = np.zeros((pad_n, pad_n), dtype=np.int32)
    oy = (pad_n - crop.shape[0]) // 2
    ox = (pad_n - crop.shape[1]) // 2
    sq[oy : oy + crop.shape[0], ox : ox + crop.shape[1]] = crop

    # Scale into ~52x52 inside 64x64 (leaving realistic bath margin around the 10 cm shank)
    inner_n = int(round(grid_n * 0.80))
    resized = np.asarray(
        Image.fromarray(sq.astype(np.uint8)).resize((inner_n, inner_n), Image.NEAREST),
        dtype=np.int32,
    )
    canvas = np.zeros((grid_n, grid_n), dtype=np.int32)
    off = (grid_n - inner_n) // 2
    canvas[off : off + inner_n, off : off + inner_n] = resized
    canvas[0, :] = canvas[-1, :] = canvas[:, 0] = canvas[:, -1] = 0

    return geometry_from_labels(canvas, preset, ell_cm=1.6, cut_type="real_osso_buco_64")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="experiments")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preset = load_preset("beef_pressure_stock")

    # 1. Extract real 64x64 Osso Buco geometry & compute exact 64x64 FVM PDE ground truth
    geom64 = extract_real_osso_buco_64(REPO_ROOT / "benchmarks" / "test_photos" / "osso_buco.jpg", preset, grid_n=64)
    res_true = solve_cut_fvm(
        geom64,
        preset,
        gauge_pressure_kpa=103.42,
        hold_time_min=240.0,
        water_to_solid_ratio=2.0,
        ph=6.2,
        salt_g_l=0.0,
        veg_mass_frac=0.05,
        n_snaps=8,
        total_time_min=240.0,
        substeps_per_snap=64,
    )

    # 2. Load v2 L4/local checkpoints or train fast v2 comparison on 32x32 synthetic cuts
    key = jax.random.PRNGKey(2026)
    geo_tmpl = GeodesicDINOZAUR2D(width=32, modes=12, depth=4, key=jax.random.fold_in(key, 5))
    fno_tmpl = DenseCompositeFNO2D(width=32, modes=12, depth=4, key=jax.random.fold_in(key, 2))

    l4_geo = REPO_ROOT / "experiments" / "l4_runs" / "best_geodesic_dinozaur.eqx"
    loc_geo = out_dir / "best_geodesic_dinozaur_v2.eqx"
    loc_fno = out_dir / "dense_fno_v2.eqx"

    if l4_geo.exists() and loc_fno.exists():
        geo_model = eqx.tree_deserialise_leaves(l4_geo, geo_tmpl)
        fno_model = eqx.tree_deserialise_leaves(loc_fno, fno_tmpl)
    else:
        print("Training 32x32 v2 Geodesic-DINOZAUR & Dense FNO on synthetic cuts for real-photo zero-shot 32->64 eval...")
        splits = load_or_generate_dataset(
            preset,
            REPO_ROOT / "data" / "beef_composite_cpu_v2_32.npz",
            n_train=240,
            n_val=60,
            n_ood=60,
            n_superres=16,
            grid_n=32,
            superres_n=64,
        )
        tr_b = to_jax_batch(splits["train"])
        va_b = to_jax_batch(splits["val"])
        ood_b = to_jax_batch(splits["ood"])
        sr_b = to_jax_batch(splits["superres"])

        fno_res = train_operator("dense_fno_v2", fno_tmpl, tr_b, va_b, ood_b, sr_b, epochs=45, batch_size=24)
        geo_res = train_operator("geodesic_v2", geo_tmpl, tr_b, va_b, ood_b, sr_b, epochs=45, batch_size=24)
        fno_model = fno_res.model
        geo_model = geo_res.model
        eqx.tree_serialise_leaves(loc_fno, fno_model)
        eqx.tree_serialise_leaves(loc_geo, geo_model)

    # 3. Zero-Shot 32 -> 64 Forward Pass on Real Osso Buco!
    xg, gc, drel = encode_cut_inputs(
        geom64, preset, gauge_pressure_kpa=103.42, water_to_solid_ratio=2.0, ph=6.2, salt_g_l=0.0, veg_mass_frac=0.05
    )
    wr = jnp.float32(2.0)
    pf_fno, pb_fno = fno_model(xg, gc, geom64.col0, geom64.mask_bath, drel, wr)
    pf_geo, pb_geo = geo_model(xg, gc, geom64.col0, geom64.mask_bath, drel, wr)

    snap_idx = 3  # t = 120 min
    gt_hmw = np.asarray(res_true.fields_hmw[snap_idx])
    p_fno = np.asarray(pf_fno[8 + snap_idx])
    p_geo = np.asarray(pf_geo[8 + snap_idx])
    err_fno = np.abs(p_fno - gt_hmw)
    err_geo = np.abs(p_geo - gt_hmw)
    l2_fno = 100.0 * float(np.linalg.norm(err_fno) / (np.linalg.norm(gt_hmw) + 1e-6))
    l2_geo = 100.0 * float(np.linalg.norm(err_geo) / (np.linalg.norm(gt_hmw) + 1e-6))
    vmax = max(float(np.max(gt_hmw)), 1e-3)

    # 4. Render 2x3 Zero-Shot Real-Photo Super-Resolution Figure
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2), dpi=160)

    tissue_rgb = np.zeros((64, 64, 3), dtype=np.float32)
    tissue_rgb[np.asarray(geom64.mask_bath) > 0.5] = [0.94, 0.96, 0.99]
    tissue_rgb[np.asarray(geom64.mask_meat) > 0.5] = [0.76, 0.22, 0.24]
    tissue_rgb[np.asarray(geom64.mask_trabecular) > 0.5] = [0.92, 0.62, 0.54]
    tissue_rgb[np.asarray(geom64.mask_cortical) > 0.5] = [0.16, 0.16, 0.20]
    axes[0, 0].imshow(tissue_rgb, origin="upper")
    axes[0, 0].set_title("Real Osso Buco Photo -> 64x64 Mask\n(Black=Cortical Wall, Pink=Marrow, Red=Shank)")

    im1 = axes[0, 1].imshow(np.asarray(geom64.tau_esc), origin="upper", cmap="magma")
    axes[0, 1].set_title("Varadhan Escape Geodesic $\\tau_{\\mathrm{esc}}$ (cm)\n(Marrow Trapped Behind Cortical Teardrop!)")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    # Bath HMW Gelatin Trajectory: Exact 64x64 FVM vs Zero-Shot 32->64 Models
    t_arr = np.asarray(res_true.times_min)
    axes[0, 2].plot(t_arr, np.asarray(res_true.bath_hmw_g_l), "k-", lw=2.4, label="Exact 64x64 FVM PDE")
    axes[0, 2].plot(t_arr, np.asarray(pb_fno[:, 0]), "--", color="#DD8452", lw=2.0, label="Dense FNO (2.37M params)")
    axes[0, 2].plot(t_arr, np.asarray(pb_geo[:, 0]), "-", color="#55A868", lw=2.2, label="Geodesic-DINOZAUR v2 (19k)")
    axes[0, 2].set_title("Real Osso Buco Bath Gelatin Curve\n(Zero-Shot 32->64 Transfer)")
    axes[0, 2].set_xlabel("Pressure-Cook Time @ 15 psi (min)")
    axes[0, 2].set_ylabel("Bath HMW Gelatin (g/L)")
    axes[0, 2].grid(alpha=0.25)
    axes[0, 2].legend(fontsize=7.8)

    im3 = axes[1, 0].imshow(gt_hmw, origin="upper", cmap="inferno", vmin=0, vmax=vmax)
    axes[1, 0].set_title("Exact 64x64 FVM PDE ($t=120$ min)\nInternal Soluble HMW Gelatin")
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    im4 = axes[1, 1].imshow(err_fno, origin="upper", cmap="viridis", vmin=0, vmax=vmax * 0.5)
    axes[1, 1].set_title(f"Dense FNO Zero-Shot 32->64 |Error|\nRel $L^2$: {l2_fno:.1f}% (2.37M params)")
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    im5 = axes[1, 2].imshow(err_geo, origin="upper", cmap="viridis", vmin=0, vmax=vmax * 0.5)
    axes[1, 2].set_title(f"Geodesic-DINOZAUR v2 32->64 |Error|\nRel $L^2$: {l2_geo:.1f}% (19.3k params)")
    plt.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1], axes[1, 2]]:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Zero-Shot 32->64 Super-Resolution on a REAL Asymmetric Osso Buco Photograph (Zero Photo Training Data!)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_png = out_dir / "real_osso_buco_superres_64.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} | Real Osso Buco 32->64 Field L2: Dense FNO={l2_fno:.2f}% vs Geodesic-DINOZAUR v2={l2_geo:.2f}%")


if __name__ == "__main__":
    main()

