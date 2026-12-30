"""Multi-tissue composite butcher-cut geometry generator, SDF encoding, cutting-board
image parser, and Varadhan Screened-Poisson diffusive escape-geodesic preconditioning.

Key Physical Insight:
  Dense cortical bone acts as an impermeable diffusion wall (D_cort ~ 1e-4 * D_meat).
  Euclidean distance to the outer boundary (standard SDF) completely ignores cortical
  walls, causing vanilla FNO and vanilla DINOZAUR to tunnel mass straight through solid
  bone. Solving the heterogeneous Screened-Poisson PDE with harmonic-mean zero-flux faces:

      (I - ell^2 * div(D_rel(x) * grad)) u(x) = 0   in Omega_solid,   u = 1 in Omega_bath

  yields the Varadhan short-time diffusive escape geodesic tau_esc(x) = -ell * ln(u(x))
  and unit escape vector field g_esc(x) = -grad(tau_esc) / ||grad(tau_esc)||, which route
  strictly *around* cortical bone walls out through the butcher's saw-cut openings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from stock_sciml.config import StockPreset

Array = jax.Array

CutType = Literal[
    "longitudinal_pipe",
    "crosscut_ring",
    "split_canoe",
    "joint_knuckle",
    "meat_cube",
    "mirepoix_chunk",
    # Held-out OOD topologies (never seen in training!)
    "diagonal_elbow_bone",
    "notched_pipe",
    "eccentric_double_wall",
]

ID_CUT_TYPES: tuple[CutType, ...] = (
    "longitudinal_pipe",
    "crosscut_ring",
    "split_canoe",
    "joint_knuckle",
    "meat_cube",
    "mirepoix_chunk",
)

OOD_CUT_TYPES: tuple[CutType, ...] = (
    "diagonal_elbow_bone",
    "notched_pipe",
    "eccentric_double_wall",
)


class CutGeometry(eqx.Module):
    """2D multi-material composite cut representation on an (nx, ny) grid (JAX PyTree)."""

    mask_bath: Array        # (nx, ny) in {0, 1}
    mask_meat: Array        # (nx, ny) in {0, 1}
    mask_trabecular: Array  # (nx, ny) in {0, 1}
    mask_cortical: Array    # (nx, ny) in {0, 1}  (impermeable barrier!)
    mask_veg: Array         # (nx, ny) in {0, 1}
    sdf_cm: Array           # (nx, ny) Euclidean SDF (<0 inside solid, >0 in bath)
    d_base: Array           # (nx, ny) base diffusivity field [cm^2 / min]
    col0: Array             # (nx, ny) initial extractable collagen [g / cm^3]
    tau_esc: Array          # (nx, ny) Varadhan diffusive escape geodesic [cm]
    grad_esc_x: Array       # (nx, ny) normalized escape direction x
    grad_esc_y: Array       # (nx, ny) normalized escape direction y
    domain_cm: float = eqx.field(static=True)
    cut_type: str = eqx.field(static=True, default="custom")


def _harmonic_faces(d_field: Array) -> tuple[Array, Array]:
    """Harmonic-mean face diffusivities enforcing exact zero-flux across cortical barriers."""
    eps = 1e-12
    dx_face = 2.0 * d_field[:-1, :] * d_field[1:, :] / (d_field[:-1, :] + d_field[1:, :] + eps)
    dy_face = 2.0 * d_field[:, :-1] * d_field[:, 1:] / (d_field[:, :-1] + d_field[:, 1:] + eps)
    return dx_face, dy_face


def compute_varadhan_geodesic(
    d_base: Array,
    mask_bath: Array,
    *,
    domain_cm: float = 12.0,
    ell_cm: float = 1.6,
    maxiter: int = 120,
) -> tuple[Array, Array, Array]:
    """Compute Varadhan diffusive escape geodesic tau_esc(x) via JAX matrix-free CG.

    Solves (I - ell^2 * div(D_norm * grad)) u = 0 inside solid cells with Dirichlet u = 1
    in bath cells and harmonic-mean zero-flux across cortical bone walls.
    """
    nx, ny = d_base.shape
    h = domain_cm / float(nx)
    # Normalize diffusivity relative to permeable meat/trabecular scale so ell_cm is in physical cm
    d_ref = jnp.maximum(jnp.percentile(jnp.where(mask_bath < 0.5, d_base, 0.0), 85), 1e-4)
    d_norm = jnp.where(mask_bath > 0.5, 1.0, jnp.clip(d_base / d_ref, 1e-4, 2.5))
    dx_face, dy_face = _harmonic_faces(d_norm)
    solid = 1.0 - mask_bath
    scale = (ell_cm / h) ** 2

    def matvec(u: Array) -> Array:
        # Fluxes only evaluated on solid interior; bath cells are Dirichlet identity u = 1
        u_solid = u * solid
        fx = dx_face * (u_solid[1:, :] - u_solid[:-1, :])
        fy = dy_face * (u_solid[:, 1:] - u_solid[:, :-1])
        div = jnp.zeros_like(u)
        div = div.at[:-1, :].add(fx)
        div = div.at[1:, :].add(-fx)
        div = div.at[:, :-1].add(fy)
        div = div.at[:, 1:].add(-fy)
        lhs_solid = u_solid - scale * div
        return solid * lhs_solid + mask_bath * u

    # Move known Dirichlet bath boundary (u_bath = 1) to RHS
    u_dir = mask_bath
    fx_b = dx_face * (u_dir[1:, :] - u_dir[:-1, :])
    fy_b = dy_face * (u_dir[:, 1:] - u_dir[:, :-1])
    div_b = jnp.zeros_like(u_dir)
    div_b = div_b.at[:-1, :].add(fx_b)
    div_b = div_b.at[1:, :].add(-fx_b)
    div_b = div_b.at[:, :-1].add(fy_b)
    div_b = div_b.at[:, 1:].add(-fy_b)
    rhs = solid * (scale * div_b) + mask_bath * 1.0

    u_sol, _ = jax.scipy.sparse.linalg.cg(matvec, rhs, x0=mask_bath + 0.5 * solid, maxiter=maxiter, tol=1e-5)
    u_clamped = jnp.clip(u_sol, 1e-8, 1.0)
    tau_esc = jnp.where(mask_bath > 0.5, 0.0, -ell_cm * jnp.log(u_clamped))

    # Unit escape direction pointing downhill along tau_esc toward open apertures
    gx = jnp.zeros_like(tau_esc)
    gy = jnp.zeros_like(tau_esc)
    gx = gx.at[1:-1, :].set(-(tau_esc[2:, :] - tau_esc[:-2, :]) / (2.0 * h))
    gy = gy.at[:, 1:-1].set(-(tau_esc[:, 2:] - tau_esc[:, :-2]) / (2.0 * h))
    gnorm = jnp.sqrt(gx * gx + gy * gy + 1e-8)
    grad_esc_x = jnp.where(mask_bath > 0.5, 0.0, gx / gnorm)
    grad_esc_y = jnp.where(mask_bath > 0.5, 0.0, gy / gnorm)
    return tau_esc.astype(jnp.float32), grad_esc_x.astype(jnp.float32), grad_esc_y.astype(jnp.float32)


def _compute_euclidean_sdf(mask_bath_np: np.ndarray, domain_cm: float) -> np.ndarray:
    """Signed distance function in cm (<0 inside solid, >0 in bath)."""
    h = domain_cm / float(mask_bath_np.shape[0])
    dist_out = ndimage.distance_transform_edt(mask_bath_np > 0.5) * h
    dist_in = ndimage.distance_transform_edt(mask_bath_np <= 0.5) * h
    return (dist_out - dist_in).astype(np.float32)


def build_cut_geometry(
    cut_type: CutType,
    preset: StockPreset,
    *,
    grid_n: int = 32,
    size_cm: float = 5.0,
    wall_thick_cm: float = 0.65,
    angle_deg: float = 0.0,
    meat_collar_cm: float = 0.8,
    ell_cm: float = 1.6,
    rng: np.random.Generator | None = None,
) -> CutGeometry:
    """Construct a composite multi-tissue butcher cut with exact SDF & Varadhan geodesic."""
    domain_cm = preset.transport.domain_cm
    coords = np.linspace(-domain_cm / 2.0, domain_cm / 2.0, grid_n, dtype=np.float32)
    X, Y = np.meshgrid(coords, coords, indexing="ij")

    theta = np.deg2rad(angle_deg)
    xr = X * np.cos(theta) + Y * np.sin(theta)
    yr = -X * np.sin(theta) + Y * np.cos(theta)

    # Tissue label map: 0=bath, 1=meat, 2=trabecular/marrow, 3=cortical_bone, 4=veg
    labels = np.zeros((grid_n, grid_n), dtype=np.int32)
    half_len = np.clip(size_cm * 0.5, 0.8, domain_cm * 0.43)
    half_rad = np.clip(size_cm * 0.28, 0.7, domain_cm * 0.34)
    wt = np.clip(wall_thick_cm, 0.35, half_rad * 0.65)
    mc = np.clip(meat_collar_cm, 0.0, 1.5)

    if cut_type == "longitudinal_pipe":
        # Long tubular marrow bone: cortical walls along top/bottom, open sawed ends at +/- half_len
        in_x = np.abs(xr) <= half_len
        in_core = in_x & (np.abs(yr) <= (half_rad - wt))
        in_wall = in_x & (np.abs(yr) > (half_rad - wt)) & (np.abs(yr) <= half_rad)
        in_meat = in_x & (np.abs(yr) > half_rad) & (np.abs(yr) <= half_rad + mc)
        labels[in_meat] = 1
        labels[in_core] = 2
        labels[in_wall] = 3

    elif cut_type == "crosscut_ring":
        # Osso-buco / oxtail disc: porous trabecular core inside cortical ring with sawed radial vent
        r = np.sqrt(xr**2 + yr**2)
        r_outer = np.clip(size_cm * 0.5, 1.0, domain_cm * 0.40)
        r_bone = max(r_outer * 0.62, wt + 0.45)
        r_core = max(r_bone - wt, 0.35)
        labels[r <= r_outer] = 1
        labels[r <= r_bone] = 3
        labels[r <= r_core] = 2
        # Cross-cut exposed trabecular face modeled via permeable end-vent apertures
        ang = np.arctan2(yr, xr)
        vent = (np.abs(ang) < 0.42) | (np.abs(np.abs(ang) - np.pi) < 0.42)
        labels[(r <= r_bone) & (r > r_core) & vent] = 2

    elif cut_type == "split_canoe":
        # Lengthwise split marrow bone: bottom cortical cradle, entire top face wide open to bath!
        in_x = np.abs(xr) <= half_len
        in_core = in_x & (yr >= -(half_rad - wt)) & (yr <= half_rad * 0.35)
        in_wall = in_x & (yr >= -half_rad) & (yr < -(half_rad - wt))
        in_meat = in_x & (yr >= -(half_rad + mc)) & (yr < -half_rad)
        labels[in_meat] = 1
        labels[in_core] = 2
        labels[in_wall] = 3

    elif cut_type == "joint_knuckle":
        # Irregular cartilage/trabecular knuckle with partial cortical cap
        r1 = np.sqrt((xr - 0.25 * half_len) ** 2 + (yr + 0.1 * half_rad) ** 2)
        r2 = np.sqrt((xr + 0.30 * half_len) ** 2 + (yr - 0.15 * half_rad) ** 2)
        rad = np.clip(size_cm * 0.36, 0.9, domain_cm * 0.34)
        body = (r1 <= rad) | (r2 <= rad * 0.88)
        labels[body] = 2
        collar = ((r1 <= rad + mc * 0.6) | (r2 <= rad * 0.88 + mc * 0.6)) & (~body)
        labels[collar] = 1
        # Partial cortical shell on bottom quadrant only
        shell = body & (yr < -rad * 0.35) & ((r1 > rad - wt) & (r2 > rad * 0.88 - wt))
        labels[shell] = 3

    elif cut_type == "meat_cube":
        # Collagen-rich beef shank / chuck cube (no bone barrier)
        side = np.clip(size_cm * 0.5, 0.6, domain_cm * 0.38)
        in_cube = (np.abs(xr) <= side) & (np.abs(yr) <= side * 0.85)
        labels[in_cube] = 1

    elif cut_type == "mirepoix_chunk":
        # Carrot / onion / celery chunk
        side = np.clip(size_cm * 0.45, 0.6, domain_cm * 0.35)
        in_veg = (xr / side) ** 2 + (yr / (side * 0.78)) ** 2 <= 1.0
        labels[in_veg] = 4

    elif cut_type == "diagonal_elbow_bone":
        # OOD topology 1: L-shaped cortical bone elbow forcing 90-degree geodesic escape!
        arm_w = np.clip(half_rad * 0.85, 0.8, 1.8)
        arm_l = np.clip(half_len, 2.2, domain_cm * 0.42)
        h_arm = (xr >= -arm_w) & (xr <= arm_l) & (np.abs(yr + arm_w * 0.3) <= arm_w)
        v_arm = (yr >= -arm_w * 1.3) & (yr <= arm_l * 0.85) & (np.abs(xr + arm_w * 0.2) <= arm_w)
        elbow = h_arm | v_arm
        labels[elbow] = 2
        # Cortical walls along exterior of L-shape except at the two open sawed tips
        eroded = ndimage.binary_erosion(elbow, iterations=max(1, int(round(wt / (domain_cm / grid_n)))))
        shell = elbow & (~eroded)
        open_tip_1 = xr >= (arm_l - wt * 1.1)
        open_tip_2 = yr >= (arm_l * 0.85 - wt * 1.1)
        labels[shell & (~open_tip_1) & (~open_tip_2)] = 3

    elif cut_type == "notched_pipe":
        # OOD topology 2: Long cortical pipe with a single butcher saw-notch midway on top wall!
        in_x = np.abs(xr) <= half_len
        in_core = in_x & (np.abs(yr) <= (half_rad - wt))
        in_wall = in_x & (np.abs(yr) > (half_rad - wt)) & (np.abs(yr) <= half_rad)
        labels[in_core] = 2
        labels[in_wall] = 3
        notch = (np.abs(xr) <= wt * 1.2) & (yr > 0.0) & (yr <= half_rad + 0.1)
        labels[notch] = 0  # Bath penetrates right into the saw notch!

    elif cut_type == "eccentric_double_wall":
        # OOD topology 3: Eccentric nested cortical baffle with narrow exit slot
        r = np.sqrt(xr**2 + yr**2)
        r_out = np.clip(size_cm * 0.48, 1.4, domain_cm * 0.40)
        labels[r <= r_out] = 2
        ang = np.arctan2(yr, xr)
        outer_shell = (r <= r_out) & (r > r_out - wt) & (np.abs(ang) > 0.55)
        inner_baffle = (r <= r_out * 0.52) & (r > r_out * 0.52 - wt * 0.8) & (np.abs(ang - np.pi) > 0.7)
        labels[outer_shell | inner_baffle] = 3
    else:
        raise ValueError(f"Unknown cut_type: {cut_type}")

    # Guarantee 1-cell bath border around the simulation box
    labels[0, :] = 0
    labels[-1, :] = 0
    labels[:, 0] = 0
    labels[:, -1] = 0

    return geometry_from_labels(labels, preset, ell_cm=ell_cm, cut_type=cut_type)


def geometry_from_labels(
    labels: np.ndarray,
    preset: StockPreset,
    *,
    ell_cm: float = 1.6,
    cut_type: str = "custom",
) -> CutGeometry:
    """Build full CutGeometry (SDF, diffusivities, collagen, Varadhan geodesic) from label map."""
    tr = preset.transport
    comp = preset.composition

    m_bath = (labels == 0).astype(np.float32)
    m_meat = (labels == 1).astype(np.float32)
    m_trab = (labels == 2).astype(np.float32)
    m_cort = (labels == 3).astype(np.float32)
    m_veg = (labels == 4).astype(np.float32)

    sdf_np = _compute_euclidean_sdf(m_bath, tr.domain_cm)

    d_base_np = (
        m_bath * tr.d_bath_cm2_min
        + m_meat * tr.d_meat_cm2_min
        + m_trab * tr.d_trabecular_cm2_min
        + m_cort * tr.d_cortical_cm2_min
        + m_veg * tr.d_veg_cm2_min
    ).astype(np.float32)

    col0_np = (
        m_meat * comp.col_meat_g_cm3
        + m_trab * comp.col_trabecular_g_cm3
        + m_cort * comp.col_cortical_g_cm3
        + m_veg * comp.col_veg_g_cm3
    ).astype(np.float32)

    d_base = jnp.asarray(d_base_np)
    mask_bath = jnp.asarray(m_bath)
    tau_esc, gx, gy = compute_varadhan_geodesic(
        d_base, mask_bath, domain_cm=tr.domain_cm, ell_cm=ell_cm
    )

    return CutGeometry(
        mask_bath=mask_bath,
        mask_meat=jnp.asarray(m_meat),
        mask_trabecular=jnp.asarray(m_trab),
        mask_cortical=jnp.asarray(m_cort),
        mask_veg=jnp.asarray(m_veg),
        sdf_cm=jnp.asarray(sdf_np),
        d_base=d_base,
        col0=jnp.asarray(col0_np),
        tau_esc=tau_esc,
        grad_esc_x=gx,
        grad_esc_y=gy,
        domain_cm=tr.domain_cm,
        cut_type=cut_type,
    )


def parse_cutting_board_image(
    image_path: str | Path,
    preset: StockPreset,
    *,
    grid_n: int = 32,
    ell_cm: float = 1.6,
) -> CutGeometry:
    """Segment a top-down cutting-board photo into tissue masks & Varadhan escape geodesics.

    Uses robust HSV/RGB chromaticity heuristics for dark cutting-board backgrounds:
      - Bright low-saturation ivory -> cortical bone wall (3)
      - Pink/tan mid-saturation -> porous trabecular marrow (2)
      - Deep red high-saturation -> collagenous meat/shank (1)
      - Orange/green -> mirepoix vegetables (4)
      - Dark/neutral board -> bath background (0)
    """
    from PIL import Image

    img = Image.open(image_path).convert("RGB").resize((grid_n, grid_n))
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    sat = (maxc - minc) / (maxc + 1e-6)

    labels = np.zeros((grid_n, grid_n), dtype=np.int32)
    fg = maxc > 0.22
    # Ivory/white cortical bone
    cort = fg & (maxc > 0.72) & (sat < 0.25)
    # Deep red meat
    meat = fg & (r > g * 1.25) & (r > b * 1.25) & (sat >= 0.30) & (maxc <= 0.72)
    # Trabecular pink/tan marrow
    trab = fg & (~cort) & (~meat) & (r >= g) & (maxc > 0.42)
    # Mirepoix (orange carrot or green celery/herbs)
    veg = fg & ((g > r * 1.08) | ((r > 0.65) & (g > 0.32) & (b < 0.25) & (sat > 0.45)))

    labels[meat] = 1
    labels[trab] = 2
    labels[cort] = 3
    labels[veg] = 4
    labels[0, :] = labels[-1, :] = labels[:, 0] = labels[:, -1] = 0
    return geometry_from_labels(labels, preset, ell_cm=ell_cm, cut_type="cutting_board_photo")
