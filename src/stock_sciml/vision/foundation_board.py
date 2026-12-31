"""Foundation-Model Cutting-Board Vision Frontend (OWLv2 + SAM + Depth Anything V2).

Runs cleanly on Colab L4 GPU using standard Hugging Face `transformers` (no custom C++ CUDA builds):
  1. `google/owlv2-base-patch16-ensemble` — Open-vocab detection of individual meat pieces,
     bones/marrow, and herbs/vegetables (prevents over-splitting a single osso buco or fusing herbs).
  2. `facebook/sam-vit-base` — Pixel-exact instance masks (eliminates white-background drop shadows)
     + adaptive cortical-bone rim vs. porous trabecular marrow separation inside bone masks.
  3. `depth-anything/Depth-Anything-V2-Small-hf` — Monocular relative height field Z(x,y) above
     the cutting-board plane, calibrated globally to kitchen-scale mass M_total for true per-piece
     3D volume & weight estimation!
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from PIL import Image
from scipy import ndimage

from stock_sciml.config import StockPreset
from stock_sciml.physics.geometry import geometry_from_labels
from stock_sciml.vision.cutting_board import (
    CUT_COLLAGEN_MULTIPLIER,
    CuttingBoardAnalysis,
    DetectedPiece,
    _srgb_to_lab,
    reconstruct_homogeneous_batch,
)


def foundation_vision_available() -> bool:
    """Return True if PyTorch + Hugging Face transformers are importable."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _box_iou(b1: np.ndarray, b2: np.ndarray) -> float:
    x0 = max(float(b1[0]), float(b2[0]))
    y0 = max(float(b1[1]), float(b2[1]))
    x1 = min(float(b1[2]), float(b2[2]))
    y1 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    a1 = max(0.0, float(b1[2] - b1[0])) * max(0.0, float(b1[3] - b1[1]))
    a2 = max(0.0, float(b2[2] - b2[0])) * max(0.0, float(b2[3] - b2[1]))
    return inter / max(a1 + a2 - inter, 1e-6)


def parse_board_foundation(
    image_path: str | Path,
    preset: StockPreset,
    *,
    board_width_cm: float = 30.0,
    total_meat_bone_g: float = 1000.0,
    total_veg_g: float = 200.0,
    grid_n: int = 32,
    ell_cm: float = 1.6,
    score_threshold: float = 0.14,
) -> CuttingBoardAnalysis:
    """Run OWLv2 + SAM + Depth Anything V2 on a real cutting-board photo."""
    import torch
    from transformers import (
        AutoImageProcessor,
        AutoModelForDepthEstimation,
        Owlv2ForObjectDetection,
        Owlv2Processor,
        SamModel,
        SamProcessor,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    img = Image.open(image_path).convert("RGB")
    # Cap max side at 640px for fast L4 inference (<3s total)
    w0, h0 = img.size
    scale = min(1.0, 640.0 / float(max(w0, h0)))
    if scale < 1.0:
        img = img.resize((int(w0 * scale), int(h0 * scale)), Image.BILINEAR)
    W, H = img.size
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    lab = _srgb_to_lab(rgb)
    px_per_cm = float(W) / float(board_width_cm)

    # --- 1. OWLv2 Open-Vocab Cut-Type & Ingredient Detection ---
    # Distinguishes lean stew cubes vs collagen-rich shanks/short-ribs vs marrow bones vs mirepoix
    prompts = [[
        "raw beef stew cube",
        "beef shank osso buco",
        "beef short rib",
        "beef marrow bone",
        "carrot",
        "celery",
        "onion",
        "leek",
        "green herb",
        "salt bowl or peppercorns",
    ]]
    owl_proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
    owl_model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(device)
    owl_inputs = owl_proc(text=prompts, images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        owl_out = owl_model(**owl_inputs)
    target_sizes = torch.tensor([[H, W]], device=device)
    det = owl_proc.post_process_grounded_object_detection(
        owl_out, threshold=score_threshold, target_sizes=target_sizes
    )[0]

    boxes = det["boxes"].cpu().numpy()
    scores = det["scores"].cpu().numpy()
    raw_labels = det["labels"].cpu().numpy()

    # Track recognized cut_class alongside coarse tissue group (0=meat, 1=bone, 2=veg)
    cut_class_names = {
        0: "lean_stew_cube",
        1: "beef_shank_osso_buco",
        2: "short_rib_marrow",
        3: "marrow_bone",
    }
    kept = []
    detected_cut_votes: list[str] = []
    order = np.argsort(-scores)
    for idx in order:
        b = boxes[idx]
        rl = int(raw_labels[idx])
        if rl == 9:
            continue
        if rl in (0, 1, 2):
            lbl = 0
            detected_cut_votes.append(cut_class_names[rl])
        elif rl == 3:
            lbl = 1
            detected_cut_votes.append("marrow_bone")
        else:
            lbl = 2
        if any(k[1] == lbl and _box_iou(b, k[0]) > 0.45 for k in kept):
            continue
        kept.append((b, lbl, float(scores[idx])))

    if not kept:
        kept = [(np.array([0.05 * W, 0.05 * H, 0.95 * W, 0.95 * H], dtype=np.float32), 0, 1.0)]
    dominant_cut_label = (
        max(set(detected_cut_votes), key=detected_cut_votes.count) if detected_cut_votes else "meat"
    )

    # --- 2. SAM Pixel-Exact Masking ---
    sam_proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
    sam_model = SamModel.from_pretrained("facebook/sam-vit-base").to(device)

    sam_masks = []
    for box, lbl, sc in kept:
        inp = sam_proc(img, input_boxes=[[[float(c) for c in box]]], return_tensors="pt").to(device)
        with torch.no_grad():
            out = sam_model(**inp)
        masks = sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu()
        )[0]
        iou_scores = out.iou_scores.cpu().numpy()[0, 0]
        best_m = masks[0, int(np.argmax(iou_scores))].numpy().astype(bool)
        sam_masks.append((best_m, box, lbl, sc))

    # --- 3. Depth Anything V2 Monocular 3D Height Field ---
    d_proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    d_model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device)
    d_inp = d_proc(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        d_pred = d_model(**d_inp).predicted_depth
    d_up = torch.nn.functional.interpolate(
        d_pred.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy()

    # Foreground union & linear tilted table-plane fit (removes angled camera perspective tilt!)
    union_fg = np.zeros((H, W), dtype=bool)
    for m, _, _, _ in sam_masks:
        union_fg |= m
    bg_mask = ~union_fg
    yy_n, xx_n = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    if int(np.sum(bg_mask)) > 50:
        A_bg = np.stack([np.ones(int(np.sum(bg_mask))), xx_n[bg_mask], yy_n[bg_mask]], axis=-1)
        coef, _, _, _ = np.linalg.lstsq(A_bg, d_up[bg_mask], rcond=None)
        board_plane = coef[0] + coef[1] * xx_n + coef[2] * yy_n
    else:
        board_plane = np.full_like(d_up, float(np.percentile(d_up, 15)))
    # Depth Anything V2 outputs inverse-depth (higher = closer to camera = taller above board)
    rel_height = np.maximum(d_up - board_plane, 0.0)
    h_scale_norm = float(np.percentile(rel_height[union_fg], 90)) if np.any(union_fg) else 1.0
    rel_height_norm = np.clip(rel_height / max(h_scale_norm, 1e-4), 0.15, 1.4)

    # --- 4. Assemble Semantic Tissue Map (0=board, 1=meat, 2=trabecular, 3=cortical, 4=veg) ---
    tissue = np.zeros((H, W), dtype=np.int32)
    L, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]

    # First paint meat & veg instances; then paint bone+marrow masks with adaptive cortical rim!
    meat_veg_instances = [item for item in sam_masks if item[2] in (0, 2)]
    bone_instances = [item for item in sam_masks if item[2] == 1]

    for m, _, lbl, _ in meat_veg_instances:
        if lbl == 2:
            tissue[m] = 4  # veg/herb
        else:
            tissue[m] = 1  # meat

    for m_bone, _, _, _ in bone_instances:
        # Inside a bone mask: thin outer ivory-beige rim (~0.25 cm) = impermeable cortical wall (3),
        # inner pinker/spongy core = porous collagen-rich trabecular marrow/cartilage (2)
        erode_px = max(2, int(0.25 * px_per_cm))
        inner_core = ndimage.binary_erosion(m_bone, iterations=erode_px)
        rim = m_bone & (~inner_core)
        L_bone_hi = float(np.percentile(L[m_bone], 78)) if np.any(m_bone) else 76.0
        bright_wall = m_bone & (L >= L_bone_hi) & (a < 14.0)
        cort_m = rim | bright_wall
        trab_m = m_bone & (~cort_m)
        tissue[trab_m] = 2
        tissue[cort_m] = 3

    # Merge bone masks that sit inside a meat shank into the parent shank instance;
    # deduplicate whole-pile container boxes (wrapping >=2 individual pieces) AND redundant
    # sub-boxes (>70% contained inside a single intact shank), enforcing mutually exclusive pixels!
    min_px = max(35, int(1.0 * px_per_cm**2))
    meat_cand = [m for m, _, lbl, _ in meat_veg_instances if lbl == 0 and int(np.sum(m)) >= min_px]
    veg_cand = [m for m, _, lbl, _ in meat_veg_instances if lbl == 2 and int(np.sum(m)) >= min_px]

    # Step A: Drop a whole-pile container mask ONLY if >= 4 distinct smaller cubes cover >65% of it
    # (prevents dropping an intact osso buco shank that happens to have 2 noisy sub-boxes!)
    keep_meat = []
    for i, m_i in enumerate(meat_cand):
        a_i = float(np.sum(m_i))
        child_union = np.zeros_like(m_i)
        children = 0
        for j, m_j in enumerate(meat_cand):
            if i == j:
                continue
            a_j = float(np.sum(m_j))
            if a_j < 0.45 * a_i:
                cov = float(np.sum(m_i & m_j)) / max(a_j, 1.0)
                if cov > 0.65:
                    children += 1
                    child_union |= m_j
        if children >= 4 and (float(np.sum(m_i & child_union)) / max(a_i, 1.0)) > 0.65:
            continue
        keep_meat.append(m_i)

    # Step B: Drop redundant sub-masks >70% contained inside a single larger meat mask
    # (e.g. small sub-regions detected inside one intact osso buco shank)
    keep_meat.sort(key=lambda m: int(np.sum(m)), reverse=True)
    dedup_meat = []
    for m_i in keep_meat:
        a_i = float(np.sum(m_i))
        if any(float(np.sum(m_i & m_k)) / max(a_i, 1.0) > 0.70 for m_k in dedup_meat):
            continue
        dedup_meat.append(m_i)

    # Step C: Enforce mutually exclusive pixel ownership across meat instances (no double-counting!)
    claimed = np.zeros((H, W), dtype=bool)
    final_instances = []
    for m in dedup_meat:
        m_full = m.copy()
        for m_b, _, _, _ in bone_instances:
            if float(np.sum(m & m_b)) / max(float(np.sum(m_b)), 1.0) > 0.25:
                m_full |= m_b
        m_excl = m_full & (~claimed)
        if int(np.sum(m_excl)) >= min_px:
            claimed |= m_excl
            final_instances.append((m_excl, 0))

    # Add standalone bones not already absorbed into a shank
    for m_b, _, _, _ in bone_instances:
        m_excl = m_b & (~claimed)
        if int(np.sum(m_excl)) >= min_px:
            claimed |= m_excl
            final_instances.append((m_excl, 1))

    # Add non-overlapping veg/herb instances
    for m_v in veg_cand:
        m_excl = m_v & (~claimed)
        if int(np.sum(m_excl)) >= max(20, int(0.4 * px_per_cm**2)):
            claimed |= m_excl
            final_instances.append((m_excl, 2))

    # Drop tiny residual meat/bone slivers (< 12% of median meat/bone area)
    mb_areas = [int(np.sum(m)) for m, lbl in final_instances if lbl in (0, 1)]
    if len(mb_areas) >= 2:
        med_a = float(np.median(mb_areas))
        final_instances = [
            (m, lbl)
            for m, lbl in final_instances
            if lbl == 2 or int(np.sum(m)) >= 0.15 * med_a
        ]

    # --- 5. Calibrate Monocular 3D Volume to Kitchen-Scale Weight M_total ---
    raw_items = []
    for m, lbl in final_instances:
        ys, xs = np.where(m)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        area_cm2 = float(np.sum(m)) / (px_per_cm**2)
        t_sub = tissue[m]
        veg_f = float(np.mean(t_sub == 4))
        cort_f = float(np.mean(t_sub == 3))
        trab_f = float(np.mean(t_sub == 2))
        meat_f = float(np.mean(t_sub == 1))

        if lbl == 2 or veg_f > 0.55:
            dom = "mirepoix"
            rho = 0.96
        elif (cort_f + trab_f) > 0.12 or lbl == 1:
            dom = "bone_composite"
            rho = 1.90 * cort_f + 1.35 * trab_f + 1.06 * meat_f
        else:
            dom = "meat"
            rho = 1.06

        # Relative 3D volume integral = area_cm2 * mean(rel_height_norm)
        rel_vol = area_cm2 * float(np.mean(rel_height_norm[m]))
        raw_items.append(
            {
                "mask": m,
                "bbox": (y0, x0, y1, x1),
                "centroid": (float(np.mean(ys)), float(np.mean(xs))),
                "area_cm2": area_cm2,
                "rel_vol": rel_vol,
                "rho": rho,
                "dom": dom,
                "cort_f": cort_f,
            }
        )

    mb_raw = [p for p in raw_items if p["dom"] != "mirepoix"]
    veg_raw = [p for p in raw_items if p["dom"] == "mirepoix"]
    denom_vol_mb = sum(p["rho"] * p["rel_vol"] for p in mb_raw)
    alpha_z_cm = float(np.clip(total_meat_bone_g / max(denom_vol_mb, 1e-3), 1.0, 6.5))
    inferred_thick = float(
        np.clip(
            np.mean([alpha_z_cm * (p["rel_vol"] / max(p["area_cm2"], 1e-3)) for p in mb_raw])
            if mb_raw
            else 3.0,
            1.0,
            6.5,
        )
    )

    # --- 6. Canonical 12x12 cm Physical Projection + Varadhan Escape Geodesic ---
    dom_cm = preset.transport.domain_cm
    instance_map = np.zeros((H, W), dtype=np.int32)
    meat_bone_pieces: list[DetectedPiece] = []
    veg_pieces: list[DetectedPiece] = []

    for idx, p in enumerate(raw_items, start=1):
        instance_map[p["mask"]] = idx
        cy, cx = p["centroid"]
        coords_cm = np.linspace(-dom_cm / 2.0, dom_cm / 2.0, grid_n, dtype=np.float32)
        Y_cm, X_cm = np.meshgrid(coords_cm, coords_cm, indexing="ij")
        src_y = np.rint(cy + Y_cm * px_per_cm).astype(np.int32)
        src_x = np.rint(cx + X_cm * px_per_cm).astype(np.int32)

        valid = (src_y >= 0) & (src_y < H) & (src_x >= 0) & (src_x < W)
        canv_labels = np.zeros((grid_n, grid_n), dtype=np.int32)
        vy, vx = src_y[valid], src_x[valid]
        in_piece = p["mask"][vy, vx]
        canv_labels[valid] = np.where(in_piece, tissue[vy, vx], 0)
        canv_labels[0, :] = canv_labels[-1, :] = canv_labels[:, 0] = canv_labels[:, -1] = 0

        geom = geometry_from_labels(
            canv_labels, preset, ell_cm=ell_cm, cut_type=f"sam_{dominant_cut_label}_{idx}"
        )
        # Apply recognized cut-type collagen multiplier (e.g. lean stew cubes vs shank/marrow)
        cut_mult = (
            CUT_COLLAGEN_MULTIPLIER.get(dominant_cut_label, 1.0)
            if p["dom"] != "mirepoix"
            else 0.0
        )
        if cut_mult != 1.0 and p["dom"] != "mirepoix":
            geom = eqx.tree_at(lambda g: g.col0, geom, geom.col0 * jnp.float32(cut_mult))

        max_tau = float(jnp.max(geom.tau_esc))
        if p["dom"] == "mirepoix":
            denom_v = sum(q["rel_vol"] for q in veg_raw)
            w_g = total_veg_g * (p["rel_vol"] / max(denom_v, 1e-3))
        else:
            w_g = total_meat_bone_g * ((p["rho"] * p["rel_vol"]) / max(denom_vol_mb, 1e-3))

        dp = DetectedPiece(
            piece_id=idx,
            bbox_px=p["bbox"],
            centroid_px=p["centroid"],
            area_cm2=p["area_cm2"],
            est_weight_g=float(w_g),
            dominant_tissue=p["dom"],
            max_tau_esc_cm=max_tau,
            cortical_frac=p["cort_f"],
            geometry=geom,
        )
        if p["dom"] == "mirepoix":
            veg_pieces.append(dp)
        else:
            meat_bone_pieces.append(dp)

    # Human-like homogeneous-pile reconstruction (normalizes occluded slivers in uniform cube piles!)
    meat_bone_pieces, batch_note = reconstruct_homogeneous_batch(meat_bone_pieces, total_meat_bone_g)
    if batch_note is None:
        batch_note = f"Recognized Cut Class: {dominant_cut_label.replace('_', ' ')} (collagen x{CUT_COLLAGEN_MULTIPLIER.get(dominant_cut_label, 1.0):.2f})"

    bottlenecks = [
        p.piece_id
        for p in sorted(meat_bone_pieces, key=lambda q: q.max_tau_esc_cm, reverse=True)
        if p.max_tau_esc_cm > 1.05 and p.cortical_frac > 0.08
    ]

    # Calibrated 3D height field Z(x,y) [cm] over full segmented tissue mask (smooth & complete)
    height_cm_map = np.where(tissue > 0, alpha_z_cm * rel_height_norm, 0.0).astype(np.float32)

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
        batch_note=batch_note,
    )

