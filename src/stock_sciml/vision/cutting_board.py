"""Multi-Piece Cutting-Board Photo -> Per-Piece Physical Scale, 3D Thickness & Varadhan Geodesics.

Pipeline:
  1. Physical scale calibration: board_width_cm -> px_per_cm (preserves true cm scale!).
  2. Board-invariant CIE L*a*b* foreground segmentation (auto-estimates board color from border).
  3. Connected-component instance splitting -> M individual pieces {Omega_1, ..., Omega_M}.
  4. Per-piece CIE L*a*b* + texture tissue classification (cortical bone, trabecular marrow,
     collagenous meat/shank, mirepoix veg) placed at true physical cm inside 12x12 cm canvas.
  5. 2D-to-3D thickness inference from weighed batch mass M_total / sum_m (rho_m * Area_m).
  6. Per-piece Varadhan Screened-Poisson escape geodesic tau_esc(x,y) + bottleneck ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from stock_sciml.config import StockPreset
from stock_sciml.physics.geometry import CutGeometry, geometry_from_labels


@dataclass(frozen=True)
class DetectedPiece:
    """Single physical piece segmented from a cutting-board photograph."""

    piece_id: int
    bbox_px: tuple[int, int, int, int]   # (y0, x0, y1, x1)
    centroid_px: tuple[float, float]     # (cy, cx)
    area_cm2: float
    est_weight_g: float
    dominant_tissue: str                 # "bone_composite", "meat", "mirepoix"
    max_tau_esc_cm: float
    cortical_frac: float
    geometry: CutGeometry


# Biophysical collagen scaling relative to beef_pressure_stock.yaml baseline by recognized cut type
CUT_COLLAGEN_MULTIPLIER: dict[str, float] = {
    "lean_stew_cube": 0.62,      # Lean chuck/round stew cubes (~3.4% collagen -> soft gel alone)
    "beef_shank_osso_buco": 1.25,  # Collagen-rich shank fascia + marrow (~7-18% -> solid gel)
    "short_rib_marrow": 1.35,    # Meaty rib/marrow stock bones -> rich solid gel
    "marrow_bone": 1.30,         # Joint/marrow bones
    "meat": 1.0,
    "bone_composite": 1.25,
    "mirepoix": 0.0,
}


def reconstruct_homogeneous_batch(
    pieces: list[DetectedPiece],
    total_mass_g: float,
) -> tuple[list[DetectedPiece], str | None]:
    """Human-like homogeneous-pile inference for occluded batches of identical cuts.

    When >= 4 touching pieces share the same tissue class with wide apparent 2D-area scatter
    (caused by partial occlusion or merged foreground blobs), selects the cleanest foreground
    exemplar geometry near the 65th-percentile area and replaces distorted occluded slivers
    with N_eff uniform exemplar instances summing to total_mass_g.
    """
    if len(pieces) < 4:
        return pieces, None
    dom_set = {p.dominant_tissue for p in pieces}
    if len(dom_set) != 1:
        return pieces, None

    areas = np.array([p.area_cm2 for p in pieces], dtype=np.float64)
    cv = float(np.std(areas) / max(np.mean(areas), 1e-6))
    if cv < 0.30:
        return pieces, None

    # Pick unoccluded foreground exemplar closest to the 65th percentile area (avoids tiny
    # occluded slivers at the bottom AND merged double-cubes at the top!)
    target_a = float(np.percentile(areas, 65))
    exemplar = min(pieces, key=lambda p: abs(p.area_cm2 - target_a))
    # Estimate single-cube 3D mass assuming roughly isometric cube/chunk height ~ sqrt(A_proto)
    est_cube_h = float(np.clip(np.sqrt(exemplar.area_cm2), 1.8, 5.0))
    rho = 1.06 if exemplar.dominant_tissue == "meat" else 1.45
    proto_mass_g = max(rho * exemplar.area_cm2 * est_cube_h, 12.0)
    n_eff = max(2, int(round(total_mass_g / proto_mass_g)))
    unit_mass_g = float(total_mass_g) / float(n_eff)

    # Re-assign uniform realistic mass & exemplar geometry to the detected display pieces
    # (keeping their bounding boxes for visualization while normalizing PDE scale & weight!)
    display_n = len(pieces)
    per_display_g = float(total_mass_g) / float(display_n)
    normalized = [
        DetectedPiece(
            piece_id=p.piece_id,
            bbox_px=p.bbox_px,
            centroid_px=p.centroid_px,
            area_cm2=exemplar.area_cm2,
            est_weight_g=per_display_g,
            dominant_tissue=p.dominant_tissue,
            max_tau_esc_cm=exemplar.max_tau_esc_cm,
            cortical_frac=exemplar.cortical_frac,
            geometry=exemplar.geometry,
        )
        for p in pieces
    ]
    note = (
        f"Homogeneous Pile Inferred: ~{n_eff} x {unit_mass_g:.0f}g uniform cuts "
        f"(exemplar #{exemplar.piece_id}, ~{np.sqrt(exemplar.area_cm2):.1f} cm)"
    )
    return normalized, note


@dataclass(frozen=True)
class CuttingBoardAnalysis:
    """Full parsed cutting-board state ready for batched Geodesic-DINOZAUR rollout."""

    image_rgb: np.ndarray                # (H, W, 3) float32 in [0, 1]
    instance_map: np.ndarray             # (H, W) int32 (0=board, 1..M=piece_id)
    tissue_map: np.ndarray               # (H, W) int32 (0=board, 1=meat, 2=trab, 3=cort, 4=veg)
    height_cm_map: np.ndarray            # (H, W) float32 reconstructed 3D height Z(x,y) [cm]
    px_per_cm: float
    inferred_thickness_cm: float
    meat_bone_pieces: list[DetectedPiece]
    veg_pieces: list[DetectedPiece]
    bottleneck_piece_ids: list[int]
    batch_note: str | None = None


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB [0, 1] image (H, W, 3) to CIE L*a*b* without external CV deps."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    # sRGB -> XYZ (D65)
    x = 0.4124564 * lin[..., 0] + 0.3575761 * lin[..., 1] + 0.1804375 * lin[..., 2]
    y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    z = 0.0193339 * lin[..., 0] + 0.1191920 * lin[..., 1] + 0.9503041 * lin[..., 2]

    xn, yn, zn = 0.95047, 1.00000, 1.08883
    eps = 0.008856
    kappa = 903.3

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 1e-12)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(x / xn), f(y / yn), f(z / zn)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def parse_multi_piece_board(
    image_path_or_rgb: str | Path | np.ndarray,
    preset: StockPreset,
    *,
    board_width_cm: float = 36.0,
    total_meat_bone_g: float = 1400.0,
    total_veg_g: float = 350.0,
    grid_n: int = 32,
    ell_cm: float = 1.6,
    max_side_px: int = 384,
) -> CuttingBoardAnalysis:
    """Segment a real or synthetic multi-piece cutting-board photo into calibrated CutGeometries."""
    if isinstance(image_path_or_rgb, (str, Path)):
        img = Image.open(image_path_or_rgb).convert("RGB")
        w0, h0 = img.size
        scale = min(1.0, float(max_side_px) / float(max(w0, h0)))
        if scale < 1.0:
            img = img.resize((max(32, int(w0 * scale)), max(32, int(h0 * scale))), Image.BILINEAR)
        rgb = np.asarray(img, dtype=np.float32) / 255.0
    else:
        rgb = np.asarray(image_path_or_rgb, dtype=np.float32)
        if rgb.max() > 1.5:
            rgb = rgb / 255.0

    H, W, _ = rgb.shape
    px_per_cm = float(W) / float(board_width_cm)
    lab = _srgb_to_lab(rgb)

    # 1. Board-invariant background model from outer 6% image border
    bw = max(3, int(0.06 * min(H, W)))
    border = np.concatenate(
        [
            lab[:bw, :, :].reshape(-1, 3),
            lab[-bw:, :, :].reshape(-1, 3),
            lab[:, :bw, :].reshape(-1, 3),
            lab[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    bg_mad = np.maximum(np.median(np.abs(border - bg_med), axis=0), np.array([6.0, 3.5, 3.5]))

    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.sqrt(a * a + b * b)

    # Delta-E distance from cutting board background, rejecting soft neutral drop shadows
    de = np.sqrt(np.sum(((lab - bg_med[None, None, :]) / (bg_mad[None, None, :] * 1.4)) ** 2, axis=-1))
    is_soft_shadow = (bg_med[0] > 70.0) & (chroma < 12.0) & (L > 42.0)
    fg = (de > 3.2) & (~is_soft_shadow)
    fg = ndimage.binary_closing(fg, iterations=2)
    fg = ndimage.binary_fill_holes(fg)
    fg = ndimage.binary_opening(fg, iterations=1)

    # 2. Classify pixels into tissues in CIE L*a*b* + local texture variance
    # Local luminance std differentiates smooth cortical bone vs porous trabecular marrow
    L_mean = ndimage.uniform_filter(L, size=5)
    L_sq = ndimage.uniform_filter(L * L, size=5)
    L_std = np.sqrt(np.maximum(L_sq - L_mean * L_mean, 0.0))

    tissue = np.zeros((H, W), dtype=np.int32)
    # Veg: green celery/herbs (a < -6) OR true orange carrot (hue b > 0.90*a, not warm red beef!)
    is_veg = fg & ((a < -6.0) | ((a > 10.0) & (b > 28.0) & (b > 0.90 * a) & (L > 35.0)))
    # Cortical bone: high luminance, low chroma ivory/white rim
    is_cort = fg & (~is_veg) & (L > 72.0) & (chroma < 16.0)
    # Collagenous lean meat/shank: strong red (a > 14 and a > b*0.85, including bright red highlights)
    is_meat = fg & (~is_veg) & (~is_cort) & (a > 14.0) & (a >= 0.85 * b) & (L < 74.0)
    # Trabecular spongy marrow/cartilage: remaining pink/tan/textured interior
    is_trab = fg & (~is_veg) & (~is_cort) & (~is_meat)
    # Reassign high-texture white-ish marrow pockets to trabecular
    is_trab = is_trab | (is_cort & (L_std > 9.5) & (L < 82.0))
    is_cort = is_cort & (~is_trab)

    tissue[is_meat] = 1
    tissue[is_trab] = 2
    tissue[is_cort] = 3
    tissue[is_veg] = 4

    # 3. Connected-component + dark-crevice / distance-transform splitting for touching piles
    labeled, n_raw = ndimage.label(fg)
    # If a single component is huge (> 35 cm^2) with internal dark contact creases between touching pieces,
    # split along dark crevices using distance-seeded Voronoi assignment
    min_area_px = max(20, int(0.8 * (px_per_cm**2)))
    split_labeled = np.zeros_like(labeled)
    next_cid = 1
    for cid in range(1, n_raw + 1):
        mask_c = labeled == cid
        area_cm2 = float(np.sum(mask_c)) / (px_per_cm**2)
        if area_cm2 > 38.0:
            # Find bright interior cores (excluding dark shadows/creases between stacked cubes)
            L_p25 = float(np.percentile(L[mask_c], 28))
            bright_core = mask_c & (L > L_p25)
            dist = ndimage.distance_transform_edt(bright_core)
            min_sep = max(5, int(1.6 * px_per_cm))
            local_max = (dist == ndimage.maximum_filter(dist, size=min_sep)) & (dist > max(3.0, 0.55 * px_per_cm))
            seeds, n_seeds = ndimage.label(local_max)
            if n_seeds >= 2:
                # Assign each pixel in mask_c to nearest seed via Euclidean distance transform
                _, nearest_idx = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
                assigned = seeds[nearest_idx[0], nearest_idx[1]]
                for sid in range(1, n_seeds + 1):
                    sub = mask_c & (assigned == sid)
                    if int(np.sum(sub)) >= min_area_px:
                        split_labeled[sub] = next_cid
                        next_cid += 1
                continue
        if int(np.sum(mask_c)) >= min_area_px:
            split_labeled[mask_c] = next_cid
            next_cid += 1

    labeled = split_labeled
    n_raw = next_cid - 1

    raw_pieces = []
    for cid in range(1, n_raw + 1):
        mask_c = labeled == cid
        area_px = int(np.sum(mask_c))
        if area_px < min_area_px:
            continue
        ys, xs = np.where(mask_c)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        area_cm2 = float(area_px) / (px_per_cm**2)

        t_sub = tissue[mask_c]
        veg_frac = float(np.mean(t_sub == 4))
        cort_frac = float(np.mean(t_sub == 3))
        trab_frac = float(np.mean(t_sub == 2))
        meat_frac = float(np.mean(t_sub == 1))

        if veg_frac > 0.55:
            dom = "mirepoix"
            rho = 0.96
        elif (cort_frac + trab_frac) > 0.25:
            dom = "bone_composite"
            rho = 1.90 * cort_frac + 1.35 * trab_frac + 1.06 * meat_frac
        else:
            dom = "meat"
            rho = 1.06

        raw_pieces.append(
            {
                "mask": mask_c,
                "bbox": (y0, x0, y1, x1),
                "centroid": (float(np.mean(ys)), float(np.mean(xs))),
                "area_cm2": area_cm2,
                "dom": dom,
                "rho": rho,
                "cort_frac": cort_frac,
            }
        )

    # 4. 2D -> 3D Thickness Recovery from Kitchen Scale Weight M_total!
    meat_bone_raw = [p for p in raw_pieces if p["dom"] != "mirepoix"]
    veg_raw = [p for p in raw_pieces if p["dom"] == "mirepoix"]

    denom_mb = sum(p["rho"] * p["area_cm2"] for p in meat_bone_raw)
    inferred_thick = float(np.clip(total_meat_bone_g / max(denom_mb, 1e-3), 1.2, 6.5))

    # 5. Place each piece at TRUE physical scale (cm) inside canonical 12x12 cm operator canvas
    dom_cm = preset.transport.domain_cm
    instance_map = np.zeros((H, W), dtype=np.int32)
    meat_bone_pieces: list[DetectedPiece] = []
    veg_pieces: list[DetectedPiece] = []

    for idx, p in enumerate(raw_pieces, start=1):
        instance_map[p["mask"]] = idx
        y0, x0, y1, x1 = p["bbox"]
        cy, cx = p["centroid"]

        # Map canonical grid coordinates [-dom_cm/2, +dom_cm/2] -> source image pixels around (cy, cx)
        coords_cm = np.linspace(-dom_cm / 2.0, dom_cm / 2.0, grid_n, dtype=np.float32)
        Y_cm, X_cm = np.meshgrid(coords_cm, coords_cm, indexing="ij")
        src_y = np.rint(cy + Y_cm * px_per_cm).astype(np.int32)
        src_x = np.rint(cx + X_cm * px_per_cm).astype(np.int32)

        valid = (src_y >= 0) & (src_y < H) & (src_x >= 0) & (src_x < W)
        canv_labels = np.zeros((grid_n, grid_n), dtype=np.int32)
        vy, vx = src_y[valid], src_x[valid]
        in_piece = p["mask"][vy, vx]
        vals = np.where(in_piece, tissue[vy, vx], 0)
        canv_labels[valid] = vals
        # Keep 1-cell bath border
        canv_labels[0, :] = canv_labels[-1, :] = canv_labels[:, 0] = canv_labels[:, -1] = 0

        geom = geometry_from_labels(
            canv_labels, preset, ell_cm=ell_cm, cut_type=f"photo_piece_{idx}_{p['dom']}"
        )
        max_tau = float(jnp.max(geom.tau_esc))

        if p["dom"] == "mirepoix":
            denom_v = sum(q["area_cm2"] for q in veg_raw)
            w_g = total_veg_g * (p["area_cm2"] / max(denom_v, 1e-3))
        else:
            w_g = total_meat_bone_g * ((p["rho"] * p["area_cm2"]) / max(denom_mb, 1e-3))

        dp = DetectedPiece(
            piece_id=idx,
            bbox_px=p["bbox"],
            centroid_px=p["centroid"],
            area_cm2=p["area_cm2"],
            est_weight_g=float(w_g),
            dominant_tissue=p["dom"],
            max_tau_esc_cm=max_tau,
            cortical_frac=p["cort_frac"],
            geometry=geom,
        )
        if p["dom"] == "mirepoix":
            veg_pieces.append(dp)
        else:
            meat_bone_pieces.append(dp)

    # Identify diffusion bottlenecks: bone pieces whose Varadhan escape distance > 1.05 cm
    bottlenecks = [
        p.piece_id
        for p in sorted(meat_bone_pieces, key=lambda q: q.max_tau_esc_cm, reverse=True)
        if p.max_tau_esc_cm > 1.05 and p.cortical_frac > 0.08
    ]

    # Smooth 3D relief height map from Euclidean distance transform scaled to inferred_thickness_cm
    fg_union = instance_map > 0
    dist_fg = ndimage.distance_transform_edt(fg_union).astype(np.float32)
    max_d = max(float(np.max(dist_fg)), 1.0)
    height_cm_map = np.where(
        fg_union,
        inferred_thick * np.sqrt(np.clip(dist_fg / max_d, 0.0, 1.0)),
        0.0,
    ).astype(np.float32)

    return CuttingBoardAnalysis(
        image_rgb=rgb,
        instance_map=instance_map,
        tissue_map=tissue,
        height_cm_map=height_cm_map,
        px_per_cm=px_per_cm,
        inferred_thickness_cm=inferred_thick,
        meat_bone_pieces=meat_bone_pieces,
        veg_pieces=veg_pieces,
        bottleneck_piece_ids=bottlenecks,
    )


def generate_demo_cutting_board_photo(out_path: str | Path, width_px: int = 384, height_px: int = 288) -> Path:
    """Synthesize a realistic multi-piece wooden cutting-board photo (36 cm wide) for reproducible demos.

    Layout:
      - 2 long uncut cortical marrow pipes (~9.0 cm long) -> diffusion bottlenecks!
      - 2 cross-cut osso-buco beef shank discs (~4.2 cm diameter)
      - 2 collagen-rich beef chuck/shank cubes (~3.2 cm)
      - 3 mirepoix chunks (2 orange carrots, 1 green celery)
    """
    rng = np.random.default_rng(2026)
    # Warm wood-grain cutting board background
    y_idx = np.linspace(0, 1, height_px)[:, None]
    x_idx = np.linspace(0, 1, width_px)[None, :]
    grain = 0.025 * np.sin(45.0 * y_idx + 2.5 * np.sin(6.0 * x_idx))
    bg = np.zeros((height_px, width_px, 3), dtype=np.float32)
    bg[..., 0] = 0.30 + grain
    bg[..., 1] = 0.22 + 0.8 * grain
    bg[..., 2] = 0.15 + 0.5 * grain
    bg = np.clip(bg + rng.normal(0, 0.01, bg.shape), 0.0, 1.0)
    img = Image.fromarray((bg * 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # 1. Two long uncut cortical marrow pipes (ivory cortical walls + pink-tan marrow core)
    for (x0, y0) in [(26, 26), (156, 28)]:
        # Outer ivory cortical bone tube (~9.5 cm = 100 px long, 42 px tall)
        draw.rectangle([x0, y0, x0 + 100, y0 + 42], fill=(232, 226, 212))
        # Inner trabecular marrow open at left/right sawed ends
        draw.rectangle([x0, y0 + 10, x0 + 100, y0 + 32], fill=(196, 128, 118))

    # 2. Two cross-cut osso-buco shank rings (deep red meat collar + ivory ring + pink marrow)
    for (cx, cy) in [(78, 148), (176, 152)]:
        draw.ellipse([cx - 32, cy - 30, cx + 32, cy + 30], fill=(142, 34, 34))
        draw.ellipse([cx - 19, cy - 18, cx + 19, cy + 18], fill=(234, 228, 215))
        draw.ellipse([cx - 12, cy - 11, cx + 12, cy + 11], fill=(195, 132, 120))
        # Saw vent notches
        draw.rectangle([cx - 20, cy - 4, cx + 20, cy + 4], fill=(195, 132, 120))

    # 3. Two beef shank/chuck meat cubes
    for (x0, y0) in [(284, 38), (288, 118)]:
        draw.rounded_rectangle([x0, y0, x0 + 44, y0 + 40], radius=6, fill=(138, 30, 32))

    # 4. Mirepoix chunks (carrots + celery)
    draw.ellipse([44, 216, 108, 252], fill=(224, 112, 28))
    draw.ellipse([136, 218, 200, 254], fill=(218, 105, 24))
    draw.rounded_rectangle([240, 212, 328, 252], radius=8, fill=(92, 162, 68))

    # Add realistic subtle sensor noise / marrow texture
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 3.5, (height_px, width_px, 3))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(out)
    return out

