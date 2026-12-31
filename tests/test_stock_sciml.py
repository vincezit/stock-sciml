"""Unit, physics-invariant, geodesic-routing, and neural-operator tests for stock-sciml."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from stock_sciml.config import load_preset
from stock_sciml.physics.fvm_solver import solve_cut_fvm
from stock_sciml.physics.geometry import (
    build_cut_geometry,
    parse_cutting_board_image,
)
from stock_sciml.physics.thermodynamics import arrhenius_rates, saturation_temp_c
from stock_sciml.sciml.operators import (
    DenseCompositeFNO2D,
    GeodesicDINOZAUR2D,
    VanillaDINOZAUR2D,
    count_parameters,
    encode_cut_inputs,
)
from stock_sciml.sciml.uq_and_pot import compute_h_minus_1_residual


def test_clausius_clapeyron_and_arrhenius_ramp_suppression():
    t0 = float(saturation_temp_c(0.0))
    t_ip = float(saturation_temp_c(80.0))
    t_15 = float(saturation_temp_c(103.42))
    assert 99.5 < t0 < 100.5
    assert 116.0 < t_ip < 118.2
    assert 120.0 < t_15 < 122.0

    preset = load_preset("beef_pressure_stock")
    r_85 = arrhenius_rates(85.0, ph=6.2, salt_g_l=0.0, kinetics=preset.kinetics)
    r_121 = arrhenius_rates(120.8, ph=6.2, salt_g_l=0.0, kinetics=preset.kinetics)
    ratio = float(r_121["k1"] / r_85["k1"])
    assert ratio > 35.0, f"Expected >35x Arrhenius speedup from 85C to 121C, got {ratio:.1f}x"


def test_varadhan_geodesic_routes_around_cortical_bone_walls():
    preset = load_preset("beef_pressure_stock")
    pipe = build_cut_geometry("longitudinal_pipe", preset, grid_n=32, size_cm=9.0, wall_thick_cm=0.7)
    canoe = build_cut_geometry("split_canoe", preset, grid_n=32, size_cm=9.0, wall_thick_cm=0.7)

    # Inside trabecular marrow, an uncut cortical pipe has a much longer diffusive escape geodesic
    # than a lengthwise split canoe of identical length!
    mean_tau_pipe = float(
        jnp.sum(pipe.tau_esc * pipe.mask_trabecular) / jnp.maximum(jnp.sum(pipe.mask_trabecular), 1.0)
    )
    mean_tau_canoe = float(
        jnp.sum(canoe.tau_esc * canoe.mask_trabecular) / jnp.maximum(jnp.sum(canoe.mask_trabecular), 1.0)
    )
    assert mean_tau_pipe > mean_tau_canoe * 1.4, (
        f"Expected uncut pipe tau_esc ({mean_tau_pipe:.2f}) >> split canoe ({mean_tau_canoe:.2f})"
    )


def test_fvm_mass_conservation_and_cut_speedup():
    preset = load_preset("beef_pressure_stock")
    pipe = build_cut_geometry("longitudinal_pipe", preset, grid_n=24, size_cm=9.0, wall_thick_cm=0.7)
    ring = build_cut_geometry("crosscut_ring", preset, grid_n=24, size_cm=3.2, wall_thick_cm=0.6)

    res_pipe = solve_cut_fvm(pipe, preset, gauge_pressure_kpa=103.42, hold_time_min=90.0, n_snaps=6, total_time_min=120.0)
    res_ring = solve_cut_fvm(ring, preset, gauge_pressure_kpa=103.42, hold_time_min=90.0, n_snaps=6, total_time_min=120.0)

    assert float(res_pipe.mass_balance_err) < 1e-4
    assert float(res_ring.mass_balance_err) < 1e-4
    # Cross-cut ring must extract significantly faster than long cortical pipe
    assert float(res_ring.extraction_frac[-1]) > float(res_pipe.extraction_frac[-1]) * 1.25


def test_operators_compression_and_zero_shot_superres():
    preset = load_preset("beef_pressure_stock")
    key = jax.random.PRNGKey(0)
    fno = DenseCompositeFNO2D(width=32, modes=12, depth=4, key=key)
    van = VanillaDINOZAUR2D(width=32, modes=12, depth=4, key=key)
    geo = GeodesicDINOZAUR2D(width=32, modes=12, depth=4, key=key)

    p_fno, p_van, p_geo = count_parameters(fno), count_parameters(van), count_parameters(geo)
    assert p_fno / p_geo > 20.0, f"Expected >20x param compression, got {p_fno}/{p_geo}"
    assert p_van < p_fno

    # Zero-shot 64x64 forward pass + H^-1 residual check
    geom64 = build_cut_geometry("diagonal_elbow_bone", preset, grid_n=64, size_cm=7.0)
    xg, gc, drel = encode_cut_inputs(
        geom64, preset, gauge_pressure_kpa=103.42, water_to_solid_ratio=2.2, ph=6.0, salt_g_l=0.0, veg_mass_frac=0.15
    )
    pf, pb = geo(xg, gc, geom64.col0, geom64.mask_bath, drel, jnp.float32(2.2))
    assert pf.shape == (16, 64, 64)
    assert pb.shape == (8, 3)
    assert bool(jnp.all(jnp.isfinite(pf))) and bool(jnp.all(jnp.isfinite(pb)))

    h_res = float(compute_h_minus_1_residual(pf, geom64.col0, geom64.mask_bath, drel))
    assert np.isfinite(h_res) and h_res >= 0.0


def test_cutting_board_image_parser_and_industrial_preset(tmp_path: Path):
    preset = load_preset("beef_pressure_stock")
    # Synthesize a dark cutting-board photo with ivory bone rim + red meat core
    rgb = np.full((64, 64, 3), 25, dtype=np.uint8)
    rgb[18:46, 18:46] = [235, 232, 220]  # ivory cortical bone
    rgb[24:40, 24:40] = [155, 35, 35]    # deep red meat/marrow
    img_path = tmp_path / "board.png"
    Image.fromarray(rgb).save(img_path)

    geom = parse_cutting_board_image(img_path, preset, grid_n=32)
    assert float(jnp.sum(geom.mask_cortical)) > 20.0
    assert float(jnp.sum(geom.mask_meat)) > 10.0

    # Verify config-swappable industrial autoclave preset runs cleanly
    ind = load_preset("hydromet_cathode_leaching")
    ind_geom = build_cut_geometry("notched_pipe", ind, grid_n=24, size_cm=7.5)
    ind_res = solve_cut_fvm(ind_geom, ind, gauge_pressure_kpa=170.0, hold_time_min=120.0, n_snaps=4, total_time_min=120.0)
    assert float(ind_res.mass_balance_err) < 1e-4
    assert float(ind_res.bath_hmw_g_l[-1]) > 1.0


def test_counterfactual_water_salt_veg_thickness_and_multi_piece_board(tmp_path: Path):
    from stock_sciml.physics.thermodynamics import compute_buffered_ph, effective_bloom_gel_g_l
    from stock_sciml.vision.cutting_board import (
        generate_demo_cutting_board_photo,
        parse_multi_piece_board,
    )

    preset = load_preset("beef_pressure_stock")
    geom = build_cut_geometry("crosscut_ring", preset, grid_n=24, size_cm=3.4)

    # 1. Water dilution monotonicity
    r_low_w = solve_cut_fvm(geom, preset, gauge_pressure_kpa=103.42, hold_time_min=120.0, water_to_solid_ratio=1.4, n_snaps=4, total_time_min=120.0)
    r_high_w = solve_cut_fvm(geom, preset, gauge_pressure_kpa=103.42, hold_time_min=120.0, water_to_solid_ratio=3.5, n_snaps=4, total_time_min=120.0)
    assert float(r_low_w.bath_hmw_g_l[-1]) > float(r_high_w.bath_hmw_g_l[-1]) * 1.4

    # 2. Buffered pH + high-salt Bloom depression + 3D thickness escape
    ph_plain = compute_buffered_ph(1400.0, 0.0)
    ph_acid = compute_buffered_ph(1400.0, 400.0, tomato_paste_g=40.0, vinegar_ml=30.0)
    assert ph_acid < ph_plain - 0.5
    assert float(effective_bloom_gel_g_l(20.0, 25.0)) < float(effective_bloom_gel_g_l(20.0, 0.0))

    r_thin = solve_cut_fvm(geom, preset, gauge_pressure_kpa=103.42, hold_time_min=90.0, thickness_cm=1.5, n_snaps=4, total_time_min=90.0)
    r_thick = solve_cut_fvm(geom, preset, gauge_pressure_kpa=103.42, hold_time_min=90.0, thickness_cm=5.5, n_snaps=4, total_time_min=90.0)
    assert float(r_thin.extraction_frac[-1]) > float(r_thick.extraction_frac[-1])

    # 3. Multi-piece cutting board photo segmentation & bottleneck detection
    board_img = generate_demo_cutting_board_photo(tmp_path / "demo_board.png")
    analysis = parse_multi_piece_board(board_img, preset, board_width_cm=36.0, total_meat_bone_g=1400.0, total_veg_g=350.0, grid_n=32)
    assert len(analysis.meat_bone_pieces) >= 5
    assert len(analysis.veg_pieces) >= 2
    assert len(analysis.bottleneck_piece_ids) >= 1
    assert 1.5 <= analysis.inferred_thickness_cm <= 6.5

    # 4. Regression check: bright red beef on white studio background with soft gray shadow
    # must NOT be misclassified as green veg or bone
    white_bg = np.full((128, 128, 3), 252, dtype=np.uint8)
    white_bg[75:92, 40:95] = [215, 215, 215]  # soft gray drop shadow
    white_bg[35:80, 35:85] = [195, 45, 40]    # bright warm-red beef highlight
    res_beef = parse_multi_piece_board(white_bg, preset, board_width_cm=15.0, total_meat_bone_g=300.0, total_veg_g=0.0, grid_n=32)
    assert len(res_beef.veg_pieces) == 0
    assert len(res_beef.meat_bone_pieces) == 1
    assert res_beef.meat_bone_pieces[0].dominant_tissue == "meat"

    # 5. Homogeneous-pile exemplar reconstruction normalizes occluded slivers to uniform cube scale
    from stock_sciml.vision.cutting_board import DetectedPiece, reconstruct_homogeneous_batch

    g_cube = build_cut_geometry("meat_cube", preset, grid_n=24, size_cm=3.2)
    fake_pile = [
        DetectedPiece(i + 1, (0, 0, 10, 10), (5.0, 5.0), a, w, "meat", 0.9, 0.0, g_cube)
        for i, (a, w) in enumerate([(2.0, 12.0), (10.5, 55.0), (9.8, 49.0), (22.0, 120.0), (8.5, 42.0), (3.0, 18.0)])
    ]
    norm_pieces, note = reconstruct_homogeneous_batch(fake_pile, total_mass_g=450.0)
    assert note is not None and "Homogeneous Pile Inferred" in note
    weights = [p.est_weight_g for p in norm_pieces]
    assert max(weights) - min(weights) < 1e-3 and abs(sum(weights) - 450.0) < 1e-3

