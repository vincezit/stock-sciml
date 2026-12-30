"""Validate calibrated multi-tissue PDE + Geodesic-DINOZAUR against:
  1. 10 documented real-world pressure-cooker stock protocols (Serious Eats, ChefSteps, ATK, etc.)
  2. Config-swappable Industrial Autoclave Twin (hydrometallurgical ore/cathode acid leaching)

Usage:
  uv run python scripts/validate_culinary_and_industrial.py --out_dir experiments
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from stock_sciml.config import REPO_ROOT, load_preset
from stock_sciml.physics.fvm_solver import solve_cut_fvm
from stock_sciml.physics.geometry import build_cut_geometry
from stock_sciml.physics.thermodynamics import classify_gel_and_flavor


def evaluate_protocol_fvm(proto: dict, grid_n: int = 32) -> dict:
    preset = load_preset(proto["preset"])
    pieces = proto["pieces"]
    meat_bone = [p for p in pieces if p["cut_type"] != "mirepoix_chunk"]
    veg = [p for p in pieces if p["cut_type"] == "mirepoix_chunk"]

    total_solid_g = sum(float(p["weight_g"]) for p in meat_bone)
    total_veg_g = sum(float(p["weight_g"]) for p in veg)
    veg_frac = total_veg_g / max(total_solid_g + total_veg_g, 1.0)
    water_ratio = (float(proto["water_l"]) * 1000.0) / max(total_solid_g, 100.0)

    hold_t = float(proto["hold_time_min"])
    release_extra = (
        preset.thermodynamics.natural_release_min
        if proto["release_mode"] == "natural"
        else preset.thermodynamics.quick_release_min
    )
    total_t = preset.thermodynamics.ramp_up_min + hold_t + release_extra

    hmw_final = 0.0
    lmw_final = 0.0
    off_final = 0.0
    for p in meat_bone:
        w_frac = float(p["weight_g"]) / max(total_solid_g, 1.0)
        geom = build_cut_geometry(
            p["cut_type"],
            preset,
            grid_n=grid_n,
            size_cm=float(p["size_cm"]),
        )
        res = solve_cut_fvm(
            geom,
            preset,
            gauge_pressure_kpa=float(proto["pressure_kpa"]),
            hold_time_min=hold_t,
            release_mode=proto["release_mode"],
            water_to_solid_ratio=water_ratio,
            ph=float(proto["ph"]),
            salt_g_l=float(proto["salt_g_l"]),
            veg_mass_frac=veg_frac,
            veg_stage_time_min=float(proto["veg_stage_time_min"]),
            n_snaps=8,
            total_time_min=total_t,
            substeps_per_snap=32,
        )
        hmw_final += w_frac * float(res.bath_hmw_g_l[-1])
        lmw_final += w_frac * float(res.bath_lmw_g_l[-1])
        off_final += w_frac * float(res.off_flavor_idx[-1])

    gel_cls, flv_cls = classify_gel_and_flavor(hmw_final, off_final, preset)
    return {
        "id": proto["id"],
        "source": proto["source"],
        "pred_hmw_g_l": round(hmw_final, 2),
        "pred_lmw_g_l": round(lmw_final, 2),
        "pred_off_flavor": round(off_final, 3),
        "pred_gel_class": gel_cls,
        "empirical_gel_class": proto["empirical_gel_class"],
        "gel_match": gel_cls == proto["empirical_gel_class"],
        "pred_flavor_class": flv_cls,
        "empirical_off_flavor": proto["empirical_off_flavor"],
        "flavor_match": flv_cls == proto["empirical_off_flavor"],
    }


def _plot_culinary_scorecard(rows: list[dict], out_path: Path) -> None:
    labels = [r["id"].replace("_", "\n", 2) for r in rows]
    hmws = [r["pred_hmw_g_l"] for r in rows]
    offs = [r["pred_off_flavor"] for r in rows]
    y = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=160, sharey=True)
    gel_colors = ["#55A868" if r["gel_match"] else "#C44E52" for r in rows]
    flv_colors = ["#4C72B0" if r["flavor_match"] else "#DD8452" for r in rows]

    axes[0].barh(y, hmws, color=gel_colors, alpha=0.88)
    axes[0].axvline(7.0, color="gray", ls=":", lw=1.2, label="Liquid/Soft (7 g/L)")
    axes[0].axvline(13.0, color="k", ls="--", lw=1.2, label="Solid Gel (13 g/L)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Predicted Bath HMW Gelatin (g/L)")
    axes[0].set_title(f"Gel-Set Classification ({sum(r['gel_match'] for r in rows)}/{len(rows)} Matched)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y, offs, color=flv_colors, alpha=0.88)
    axes[1].axvline(0.35, color="orange", ls=":", lw=1.2, label="Overcooked Warn (0.35)")
    axes[1].axvline(0.60, color="#C44E52", ls="--", lw=1.2, label="Bitter/Metallic Cliff (0.60)")
    axes[1].set_xlabel("Predicted Off-Flavor Index")
    axes[1].set_title(f"Flavor / Overcook Audit ({sum(r['flavor_match'] for r in rows)}/{len(rows)} Matched)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Real-World Test-Kitchen & Culinary Pressure-Stock Protocol Validation", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _run_industrial_twin(out_path: Path) -> dict[str, float]:
    """Config-swappable Industrial Autoclave Twin: Hydrometallurgical Ore/Cathode Acid Leaching."""
    preset = load_preset("hydromet_cathode_leaching")
    cuts = {
        "Uncrushed Encased Fragment (Pipe)": ("longitudinal_pipe", 8.8),
        "Single-Notched Fragment (OOD)": ("notched_pipe", 8.8),
        "Crushed Open-Face Fragment (Ring)": ("crosscut_ring", 3.4),
    }
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=160)
    colors = ["#C44E52", "#DD8452", "#55A868"]
    summary: dict[str, float] = {}

    for idx, (label, (ctype, sz)) in enumerate(cuts.items()):
        geom = build_cut_geometry(ctype, preset, grid_n=32, size_cm=sz, wall_thick_cm=0.65)
        res = solve_cut_fvm(
            geom,
            preset,
            gauge_pressure_kpa=170.0,
            hold_time_min=180.0,
            water_to_solid_ratio=2.2,
            ph=1.5,
            salt_g_l=0.0,
            veg_mass_frac=0.05,
            n_snaps=12,
            total_time_min=180.0,
            substeps_per_snap=32,
        )
        t = np.asarray(res.times_min)
        y_li = np.asarray(res.bath_hmw_g_l)
        imp = np.asarray(res.off_flavor_idx)
        selectivity = y_li / (1.0 + 3.0 * imp)
        ax.plot(t, y_li, color=colors[idx], lw=2.2, label=f"{label} (peak={float(np.max(y_li)):.1f} g/L)")
        summary[ctype + "_peak_target_g_l"] = round(float(np.max(y_li)), 2)
        summary[ctype + "_peak_selectivity"] = round(float(np.max(selectivity)), 2)

    ax.set_title("Industrial Dual-Use Twin: Pressurized Autoclave Cathode/Ore Acid Leaching (130 C)")
    ax.set_xlabel("Autoclave Residence Time (min)")
    ax.set_ylabel("Dissolved Target Metal Concentration (g/L)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="experiments")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (REPO_ROOT / "benchmarks" / "culinary_protocols.yaml").open("r", encoding="utf-8") as f:
        protocols = yaml.safe_load(f)["protocols"]

    rows = [evaluate_protocol_fvm(p, grid_n=32) for p in protocols]
    gel_acc = sum(r["gel_match"] for r in rows) / len(rows)
    flv_acc = sum(r["flavor_match"] for r in rows) / len(rows)

    _plot_culinary_scorecard(rows, out_dir / "culinary_protocol_validation.png")
    ind_summary = _run_industrial_twin(out_dir / "industrial_autoclave_twin.png")

    report = {
        "gel_accuracy": round(gel_acc, 4),
        "flavor_accuracy": round(flv_acc, 4),
        "protocols": rows,
        "industrial_autoclave_twin": ind_summary,
    }
    (out_dir / "culinary_and_industrial_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Culinary Validation: Gel-Set={100*gel_acc:.1f}% ({sum(r['gel_match'] for r in rows)}/{len(rows)}) | Flavor={100*flv_acc:.1f}% ({sum(r['flavor_match'] for r in rows)}/{len(rows)})")
    for r in rows:
        print(
            f"  {r['id']:42s} | HMW={r['pred_hmw_g_l']:5.1f} g/L ({r['pred_gel_class']:9s} vs {r['empirical_gel_class']:9s}) "
            f"| Off={r['pred_off_flavor']:.2f} ({r['pred_flavor_class']:18s} vs {r['empirical_off_flavor']})"
        )
    print("Industrial Autoclave Twin:", ind_summary)


if __name__ == "__main__":
    main()

