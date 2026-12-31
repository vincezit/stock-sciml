"""Analyze a cutting-board photo of raw meat/bones/veggies & run the 4-parameter
Counterfactual Sensitivity Audit (Water Volume, Salt, Mirepoix/Acid, 3D Thickness).

Usage:
  # Run built-in multi-piece cutting-board demo + counterfactual physics audit:
  uv run python scripts/analyze_cutting_board.py --demo --out_dir experiments

  # Run on your own cutting-board photo:
  uv run python scripts/analyze_cutting_board.py --image my_board.jpg \
      --board_width_cm 36 --meat_g 1400 --veg_g 350 --water_l 2.5 --salt_g 0 --pressure_psi 15
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from stock_sciml.config import REPO_ROOT, load_preset
from stock_sciml.physics.fvm_solver import solve_cut_fvm
from stock_sciml.physics.geometry import build_cut_geometry
from stock_sciml.physics.thermodynamics import compute_buffered_ph, effective_bloom_gel_g_l
from stock_sciml.sciml.dataset import load_or_generate_dataset, to_jax_batch
from stock_sciml.sciml.operators import GeodesicDINOZAUR2D, encode_cut_inputs
from stock_sciml.sciml.uq_and_pot import (
    fit_spectral_laplace_posterior,
    predict_from_cutting_board,
)
from stock_sciml.vision.cutting_board import (
    CuttingBoardAnalysis,
    generate_demo_cutting_board_photo,
    parse_multi_piece_board,
)
from stock_sciml.vision.foundation_board import (
    foundation_vision_available,
    parse_board_foundation,
)


def _load_trained_model(out_dir: Path, preset) -> tuple[GeodesicDINOZAUR2D, object | None]:
    candidates = [
        out_dir / "best_geodesic_dinozaur.eqx",
        out_dir / "best_geodesic_dinozaur_v2.eqx",
        REPO_ROOT / "experiments" / "l4_runs" / "best_geodesic_dinozaur.eqx",
        REPO_ROOT / "experiments" / "best_geodesic_dinozaur_v2.eqx",
        REPO_ROOT / "experiments" / "best_geodesic_dinozaur.eqx",
    ]
    key = jax.random.PRNGKey(2026)
    template = GeodesicDINOZAUR2D(width=32, modes=12, depth=4, key=jax.random.fold_in(key, 4))
    for ckpt in candidates:
        if not ckpt.exists():
            continue
        try:
            model = eqx.tree_deserialise_leaves(ckpt, template)
            cache_cpu = REPO_ROOT / "data" / "beef_composite_cpu_v2_32.npz"
            cache_l4 = REPO_ROOT / "data" / "beef_composite_l4_v2_32.npz"
            cache = cache_l4 if cache_l4.exists() else cache_cpu
            if cache.exists():
                splits = load_or_generate_dataset(preset, cache)
                va_b = to_jax_batch(splits["val"])
                posterior = fit_spectral_laplace_posterior(model, va_b, prior_prec=2.0, max_samples=64)
                return model, posterior
            return model, None
        except Exception:
            continue
    return template, None


def _render_cutting_board_playbook(
    board: CuttingBoardAnalysis,
    pred,
    meta: dict,
    preset,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(14.5, 9.2), dpi=160)
    ax0 = fig.add_subplot(2, 2, 1)
    ax1 = fig.add_subplot(2, 2, 2)
    ax2 = fig.add_subplot(2, 2, 3, projection="3d")
    ax3 = fig.add_subplot(2, 2, 4)

    # Panel 1: Original photo + bounding boxes & Varadhan bottleneck callouts
    ax0.imshow(board.image_rgb)
    for p in board.meat_bone_pieces + board.veg_pieces:
        y0, x0, y1, x1 = p.bbox_px
        is_bot = p.piece_id in board.bottleneck_piece_ids
        if is_bot:
            ec, lw = "#FF3B30", 2.4
            tag = f"#{p.piece_id} CUT! {p.est_weight_g:.0f}g (tau={p.max_tau_esc_cm:.1f}cm)"
        elif p.dominant_tissue == "mirepoix":
            ec, lw = "#34C759", 1.5
            tag = f"#{p.piece_id} Veg ({p.est_weight_g:.0f}g)"
        else:
            ec, lw = "#00C7BE", 1.6
            tag = f"#{p.piece_id} OK ({p.est_weight_g:.0f}g)"
        rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=lw, edgecolor=ec, facecolor="none")
        ax0.add_patch(rect)
        ax0.text(
            x0,
            max(y0 - 4, 8),
            tag,
            color="white",
            fontsize=6.8,
            fontweight="bold",
            bbox=dict(facecolor=ec, alpha=0.82, pad=1.2, edgecolor="none"),
        )
    sub_title = (
        f"(Scale: {board.px_per_cm:.1f} px/cm | Mean 3D Height: {board.inferred_thickness_cm:.1f} cm)"
        if not board.batch_note
        else board.batch_note
    )
    ax0.set_title(
        f"1. Photo -> {len(board.meat_bone_pieces)} Meat/Bone + {len(board.veg_pieces)} Veg\n{sub_title}",
        fontsize=9.5,
    )
    ax0.set_xticks([])
    ax0.set_yticks([])

    # Panel 2: 2D Multi-Tissue Segmentation + Cortical Barrier Map
    cmap_rgb = np.zeros((*board.tissue_map.shape, 3), dtype=np.float32)
    cmap_rgb[board.tissue_map == 0] = [0.12, 0.14, 0.18]   # board
    cmap_rgb[board.tissue_map == 1] = [0.78, 0.22, 0.24]   # meat
    cmap_rgb[board.tissue_map == 2] = [0.92, 0.62, 0.54]   # trabecular marrow
    cmap_rgb[board.tissue_map == 3] = [0.96, 0.95, 0.88]   # cortical bone barrier
    cmap_rgb[board.tissue_map == 4] = [0.35, 0.78, 0.36]   # mirepoix
    ax1.imshow(cmap_rgb)
    ax1.set_title("2. Multi-Tissue Segmentation\n(White=Cortical Wall, Pink=Marrow, Red=Meat, Green=Veg)")
    ax1.set_xticks([])
    ax1.set_yticks([])

    # Panel 3: Reconstructed 3D Multi-Tissue Relief Surface (X, Y, Z in physical cm!)
    H, W = board.height_cm_map.shape
    step = max(1, max(H, W) // 96)
    z_sub = board.height_cm_map[::step, ::step]
    c_sub = cmap_rgb[::step, ::step]
    xs_cm = np.linspace(0.0, float(W) / board.px_per_cm, z_sub.shape[1])
    ys_cm = np.linspace(0.0, float(H) / board.px_per_cm, z_sub.shape[0])
    X3, Y3 = np.meshgrid(xs_cm, ys_cm)
    ax2.plot_surface(
        X3,
        Y3,
        z_sub,
        facecolors=c_sub,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=True,
    )
    ax2.view_init(elev=42, azim=-62)
    ax2.set_xlabel("X (cm)", fontsize=8)
    ax2.set_ylabel("Y (cm)", fontsize=8)
    ax2.set_zlabel("Height Z (cm)", fontsize=8)
    ax2.set_zlim(0.0, max(float(np.max(z_sub)) * 1.35, 4.0))
    ax2.set_title("3. Reconstructed 3D Tissue Relief (Depth-Calibrated cm)")

    # Panel 4: Batched Geodesic-DINOZAUR Extraction Curve + Laplace UQ & Playbook
    t = pred.times_min
    ax3.plot(t, pred.bath_hmw_mean, color="#4C72B0", lw=2.3, label="Effective Bloom Gelatin (g/L)")
    ax3.fill_between(
        t,
        np.maximum(pred.bath_hmw_mean - 1.64 * pred.bath_hmw_std, 0.0),
        pred.bath_hmw_mean + 1.64 * pred.bath_hmw_std,
        color="#4C72B0",
        alpha=0.18,
        label="90% Laplace Credible Band",
    )
    ax3.axhline(preset.quality_thresholds.gel_solid_puck_g_l, color="k", ls="--", lw=1.1, label="Solid Gel (13 g/L)")
    ax3.axvline(pred.optimal_time_min, color="#55A868", ls=":", lw=1.8, label=f"Optimal: {pred.optimal_time_min:.0f} ± {pred.optimal_time_std:.0f}m")
    ax_r = ax3.twinx()
    ax_r.plot(t, pred.off_flavor_mean, color="#C44E52", ls="-.", lw=1.8, label="Off-Flavor Index")
    ax_r.set_ylabel("Off-Flavor Index", color="#C44E52")
    ax3.set_xlabel("Pressure-Cook Time (min)")
    ax3.set_ylabel("Bath HMW Gelatin (g/L)", color="#4C72B0")
    ax3.set_title(
        f"4. Batched Geodesic-DINOZAUR v2 Playbook\n"
        f"(pH={meta['buffered_ph']}, V_eff={meta['effective_water_l']}L, Salt={meta['salt_g_l']}g/L)"
    )
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("End-to-End Photo -> 3D Multi-Tissue Reconstruction -> Varadhan Geodesic Pressure-Cooker Playbook", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _run_counterfactual_audit(model: GeodesicDINOZAUR2D, preset, out_path: Path) -> dict:
    """Verify exact FVM PDE vs Geodesic-DINOZAUR counterfactual sensitivity across Water, Salt, Veg/Acid, Thickness."""
    geom = build_cut_geometry("crosscut_ring", preset, grid_n=32, size_cm=3.4, wall_thick_cm=0.6)
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.8), dpi=160)

    # 1. Water Volume Sweep (1.2 -> 4.0 L for 1.4 kg solids)
    waters = np.linspace(1.2, 4.0, 7)
    fvm_w, no_w = [], []
    for wl in waters:
        wr = (wl * 1000.0) / 1400.0
        res = solve_cut_fvm(geom, preset, gauge_pressure_kpa=103.42, hold_time_min=120.0, water_to_solid_ratio=wr, ph=6.1, n_snaps=8, total_time_min=240.0, substeps_per_snap=32)
        fvm_w.append(float(res.bath_hmw_g_l[3]))  # t = 120 min
        xg, gc, dr = encode_cut_inputs(geom, preset, gauge_pressure_kpa=103.42, water_to_solid_ratio=wr, ph=6.1, salt_g_l=0.0, veg_mass_frac=0.15)
        _, pb = model(xg, gc, geom.col0, geom.mask_bath, dr, jnp.float32(wr))
        no_w.append(float(pb[3, 0]))
    axes[0].plot(waters, fvm_w, "o-", color="#4C72B0", lw=2.0, label="Exact FVM PDE")
    axes[0].plot(waters, no_w, "s--", color="#DD8452", lw=2.0, label="Geodesic-DINOZAUR")
    axes[0].set_title("Water Volume Sweep\n($\\partial G/\\partial V < 0$)")
    axes[0].set_xlabel("Water Volume (L)")
    axes[0].set_ylabel("Bath HMW Gelatin @ 120m (g/L)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5)

    # 2. Salt Content Sweep (0 -> 25 g/L NaCl): Bloom Gel Strength Depression
    salts = np.linspace(0.0, 25.0, 7)
    fvm_s, no_s = [], []
    for sg in salts:
        res = solve_cut_fvm(geom, preset, gauge_pressure_kpa=103.42, hold_time_min=120.0, water_to_solid_ratio=1.8, ph=6.1, salt_g_l=float(sg), n_snaps=8, total_time_min=240.0, substeps_per_snap=32)
        fvm_s.append(float(effective_bloom_gel_g_l(res.bath_hmw_g_l[3], sg)))
        xg, gc, dr = encode_cut_inputs(geom, preset, gauge_pressure_kpa=103.42, water_to_solid_ratio=1.8, ph=6.1, salt_g_l=float(sg), veg_mass_frac=0.15)
        _, pb = model(xg, gc, geom.col0, geom.mask_bath, dr, jnp.float32(1.8))
        no_s.append(float(effective_bloom_gel_g_l(pb[3, 0], sg)))
    axes[1].plot(salts, fvm_s, "o-", color="#4C72B0", lw=2.0, label="Exact FVM + Bloom")
    axes[1].plot(salts, no_s, "s--", color="#DD8452", lw=2.0, label="Geodesic-DINOZAUR")
    axes[1].set_title("Salt (NaCl) Sweep\n(Salting-In -> Cl- Bloom Drop)")
    axes[1].set_xlabel("Upfront Salt (g/L)")
    axes[1].set_ylabel("Effective 4 C Gel Strength (g/L)")
    axes[1].grid(alpha=0.25)

    # 3. Mirepoix + Acid Sweep (0 -> 700 g veg + vinegar -> pH drop & off-flavor rise)
    vegs = np.linspace(0.0, 700.0, 7)
    fvm_v_off, no_v_off = [], []
    for vg in vegs:
        vf = float(vg / (1400.0 + vg))
        ph_v = compute_buffered_ph(1400.0, vg, vinegar_ml=vg * 0.04)
        res = solve_cut_fvm(geom, preset, gauge_pressure_kpa=103.42, hold_time_min=150.0, water_to_solid_ratio=1.8, ph=ph_v, veg_mass_frac=vf, n_snaps=8, total_time_min=240.0, substeps_per_snap=32)
        fvm_v_off.append(float(res.off_flavor_idx[4]))
        xg, gc, dr = encode_cut_inputs(geom, preset, gauge_pressure_kpa=103.42, water_to_solid_ratio=1.8, ph=ph_v, salt_g_l=0.0, veg_mass_frac=vf)
        _, pb = model(xg, gc, geom.col0, geom.mask_bath, dr, jnp.float32(1.8))
        no_v_off.append(float(pb[4, 2]))
    axes[2].plot(vegs, fvm_v_off, "o-", color="#4C72B0", lw=2.0, label="Exact FVM PDE")
    axes[2].plot(vegs, no_v_off, "s--", color="#DD8452", lw=2.0, label="Geodesic-DINOZAUR")
    axes[2].set_title("Mirepoix + Acid Sweep\n($\\partial \\mathrm{Off}/\\partial M_{\\mathrm{veg}} > 0$)")
    axes[2].set_xlabel("Mirepoix Mass (g)")
    axes[2].set_ylabel("Off-Flavor Index @ 150m")
    axes[2].grid(alpha=0.25)

    # 4. 3D Piece Thickness Sweep (1.4 -> 5.5 cm inferred from scale weight)
    thicks = np.linspace(1.4, 5.5, 7)
    fvm_th = []
    for th in thicks:
        res = solve_cut_fvm(geom, preset, gauge_pressure_kpa=103.42, hold_time_min=90.0, water_to_solid_ratio=1.8, ph=6.1, thickness_cm=float(th), n_snaps=8, total_time_min=240.0, substeps_per_snap=32)
        fvm_th.append(float(res.extraction_frac[2]))  # t = 90 min
    axes[3].plot(thicks, [100.0 * x for x in fvm_th], "o-", color="#55A868", lw=2.2)
    axes[3].set_title("3D Piece Thickness Sweep\n(2.5D Vertical Escape Scaling)")
    axes[3].set_xlabel("Inferred Piece Height H (cm)")
    axes[3].set_ylabel("Collagen Extracted @ 90m (%)")
    axes[3].grid(alpha=0.25)

    fig.suptitle("Counterfactual Parameter Sensitivity Audit: Water, Salt, Mirepoix/Acid & 3D Thickness", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "water_monotone_decreasing_fvm": bool(fvm_w[0] > fvm_w[-1]),
        "water_monotone_decreasing_no": bool(no_w[0] > no_w[-1]),
        "salt_high_bloom_drop_fvm": bool(fvm_s[0] > fvm_s[-1]),
        "veg_off_flavor_increasing_fvm": bool(fvm_v_off[-1] > fvm_v_off[0]),
        "veg_off_flavor_increasing_no": bool(no_v_off[-1] > no_v_off[0]),
        "thickness_thin_faster_than_thick": bool(fvm_th[0] > fvm_th[-1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None, help="Path to top-down cutting-board photo")
    parser.add_argument("--demo", action="store_true", help="Run built-in synthetic cutting-board demo + counterfactual audit")
    parser.add_argument("--preset", type=str, default="beef_pressure_stock")
    parser.add_argument("--board_width_cm", type=float, default=36.0)
    parser.add_argument("--meat_g", type=float, default=1400.0)
    parser.add_argument("--veg_g", type=float, default=350.0)
    parser.add_argument("--water_l", type=float, default=2.5)
    parser.add_argument("--salt_g", type=float, default=0.0)
    parser.add_argument("--tomato_paste_g", type=float, default=0.0)
    parser.add_argument("--vinegar_ml", type=float, default=0.0)
    parser.add_argument("--veg_stage_min", type=float, default=None, help="Minutes mirepoix is cooked (e.g. 30 for 2-stage beef stock)")
    parser.add_argument("--pressure_psi", type=float, default=15.0)
    parser.add_argument("--backend", choices=("auto", "heuristic", "foundation"), default="auto")
    parser.add_argument("--out_dir", type=str, default="experiments")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preset = load_preset(args.preset)
    model, posterior = _load_trained_model(out_dir, preset)

    if args.image is None:
        img_path = generate_demo_cutting_board_photo(out_dir / "demo_cutting_board_photo.png")
    else:
        img_path = Path(args.image)

    use_foundation = (args.backend == "foundation") or (
        args.backend == "auto" and args.image is not None and foundation_vision_available()
    )
    if use_foundation:
        print("[Vision] Running OWLv2 + SAM + Depth Anything V2 foundation pipeline...")
        board = parse_board_foundation(
            img_path,
            preset,
            board_width_cm=args.board_width_cm,
            total_meat_bone_g=args.meat_g,
            total_veg_g=args.veg_g,
            grid_n=32,
        )
    else:
        board = parse_multi_piece_board(
            img_path,
            preset,
            board_width_cm=args.board_width_cm,
            total_meat_bone_g=args.meat_g,
            total_veg_g=args.veg_g,
            grid_n=32,
        )
    gauge_kpa = args.pressure_psi * 6.89476
    pred, meta = predict_from_cutting_board(
        model,
        posterior,
        preset,
        board,
        gauge_pressure_kpa=gauge_kpa,
        water_l=args.water_l,
        salt_g=args.salt_g,
        tomato_paste_g=args.tomato_paste_g,
        vinegar_ml=args.vinegar_ml,
        veg_stage_time_min=args.veg_stage_min,
    )
    _render_cutting_board_playbook(board, pred, meta, preset, out_dir / "cutting_board_to_playbook_demo.png")
    cf_audit = _run_counterfactual_audit(model, preset, out_dir / "counterfactual_sensitivity_audit.png")

    report = {
        "image": str(img_path),
        "optimal_time_min": pred.optimal_time_min,
        "optimal_time_std": pred.optimal_time_std,
        "peak_effective_bloom_g_l": round(pred.peak_hmw_g_l, 2),
        "gel_class": pred.gel_class_at_target,
        "flavor_class": pred.flavor_class_at_target,
        "chemistry_and_board": meta,
        "counterfactual_audit": cf_audit,
    }
    (out_dir / "cutting_board_playbook_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

