"""Neural Operators for Blocked-Boundary Composite Reaction-Diffusion:
  1. DenseCompositeFNO2D  — Standard dense complex Fourier Neural Operator baseline
  2. VanillaDINOZAUR2D    — Isotropic 1-scalar/ch heat-kernel DINOZAUR (no geodesic/barrier mask)
  3. GeodesicDINOZAUR2D   — Varadhan escape-geodesic preconditioned + cortical flux-masked DINOZAUR

All three architectures share the exact same forward API:
    pred_fields, pred_bath = model(x_grid, global_cond, col0, mask_bath, d_rel)
where:
    pred_fields: (2 * n_snaps, Nx, Ny)  -> [C_col(t_1..T), G_HMW(t_1..T)]
    pred_bath:   (n_snaps, 3)           -> [bath_hmw_g_l, bath_lmw_g_l, off_flavor_idx]
"""

from __future__ import annotations

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from stock_sciml.config import StockPreset
from stock_sciml.physics.geometry import CutGeometry, _harmonic_faces
from stock_sciml.physics.thermodynamics import saturation_temp_c

Array = jax.Array


def encode_cut_inputs(
    geom: CutGeometry,
    preset: StockPreset,
    *,
    gauge_pressure_kpa: float,
    water_to_solid_ratio: float,
    ph: float,
    salt_g_l: float,
    veg_mass_frac: float,
    veg_stage_frac: float = 1.0,
    include_geodesic: bool = True,
) -> tuple[Array, Array, Array]:
    """Encode spatial tissue geometry + Varadhan escape geodesic + scalar recipe parameters.

    Returns:
      - x_grid: (C_in, Nx, Ny)  (10 channels if include_geodesic=False else 13 channels)
      - global_cond: (6,) normalized thermodynamic & recipe vector
      - d_rel: (Nx, Ny) permeability mask in [0, 1] (0 in cortical bone, ~1 in permeable tissue)
    """
    t_sat = float(saturation_temp_c(gauge_pressure_kpa, preset.thermodynamics.p_atm_kpa))
    t_norm = (t_sat - 110.0) / 15.0
    w_norm = (water_to_solid_ratio - 2.0) / 1.5
    ph_norm = (ph - 6.0) / 1.5
    salt_norm = salt_g_l / 15.0
    veg_norm = veg_mass_frac / 0.35
    stage_norm = veg_stage_frac

    nx, ny = geom.d_base.shape
    d_ref = max(preset.transport.d_meat_cm2_min, 1e-4)
    d_rel = jnp.clip(geom.d_base / d_ref, 0.0, 1.5)
    log_d = jnp.log10(jnp.clip(geom.d_base, 1e-6, 1.0) / d_ref) / 4.0

    # Broadcast scalar recipe conditions as spatial maps for clean operator conditioning
    ones = jnp.ones((nx, ny), dtype=jnp.float32)
    # Analytical Arrhenius cumulative reaction doses at t_ref = 120 min (for physics anchoring)
    from stock_sciml.physics.thermodynamics import arrhenius_rates

    rates_sat = arrhenius_rates(
        t_sat, ph=ph, salt_g_l=salt_g_l, kinetics=preset.kinetics
    )
    log_k1 = jnp.log(jnp.maximum(rates_sat["k1"], 1e-6) / 0.026) / 2.5
    log_k2 = jnp.log(jnp.maximum(rates_sat["k2"], 1e-6) / 0.0024) / 2.5

    base_channels = [
        geom.mask_meat,
        geom.mask_trabecular,
        geom.mask_cortical,
        geom.mask_veg,
        geom.sdf_cm / 4.0,
        log_d,
        geom.col0 * 10.0,
        ones * t_norm,
        ones * ph_norm,
        ones * w_norm,
    ]
    if include_geodesic:
        geo_channels = [
            jnp.clip(geom.tau_esc / 5.0, 0.0, 3.0),
            geom.grad_esc_x,
            geom.grad_esc_y,
        ]
        x_grid = jnp.stack(base_channels + geo_channels, axis=0).astype(jnp.float32)
    else:
        x_grid = jnp.stack(base_channels, axis=0).astype(jnp.float32)

    global_cond = jnp.asarray(
        [t_norm, w_norm, ph_norm, salt_norm, veg_norm, stage_norm, float(log_k1), float(log_k2)],
        dtype=jnp.float32,
    )
    return x_grid, global_cond, d_rel.astype(jnp.float32)


def _spatial_grad(x: Array, domain_cm: float) -> tuple[Array, Array]:
    """Central spatial derivatives (dx, dy) on (C, Nx, Ny)."""
    nx = x.shape[-2]
    h = domain_cm / float(nx)
    gx = (jnp.roll(x, -1, axis=-2) - jnp.roll(x, 1, axis=-2)) / (2.0 * h)
    gy = (jnp.roll(x, -1, axis=-1) - jnp.roll(x, 1, axis=-1)) / (2.0 * h)
    return gx, gy


def _barrier_fvm_diffusion(x: Array, perm_mask: Array, domain_cm: float) -> Array:
    """Apply exact harmonic-mean barrier-respecting local diffusion on (C, Nx, Ny).

    Zero flux holds across cortical bone barriers where perm_mask ~ 1e-4.
    """
    nx = x.shape[-2]
    h = domain_cm / float(nx)
    dx_f, dy_f = _harmonic_faces(perm_mask)
    fx = dx_f[None, :, :] * (x[:, 1:, :] - x[:, :-1, :]) / (h * h)
    fy = dy_f[None, :, :] * (x[:, :, 1:] - x[:, :, :-1]) / (h * h)
    div = jnp.zeros_like(x)
    div = div.at[:, :-1, :].add(fx)
    div = div.at[:, 1:, :].add(-fx)
    div = div.at[:, :, :-1].add(fy)
    div = div.at[:, :, 1:].add(-fy)
    return div * (h * h)  # Dimensionless stencil normalization for stable resolution transfer


class _SpectralConv2D(eqx.Module):
    """Dense complex Fourier convolution layer O(modes_x * modes_y * C^2)."""

    w1_re: Array
    w1_im: Array
    w2_re: Array
    w2_im: Array
    modes: int = eqx.field(static=True)

    def __init__(self, width: int, modes: int, *, key: Array) -> None:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        scale = 1.0 / math.sqrt(width * width)
        shape = (width, width, modes, modes)
        self.w1_re = jax.random.normal(k1, shape, dtype=jnp.float32) * scale
        self.w1_im = jax.random.normal(k2, shape, dtype=jnp.float32) * scale
        self.w2_re = jax.random.normal(k3, shape, dtype=jnp.float32) * scale
        self.w2_im = jax.random.normal(k4, shape, dtype=jnp.float32) * scale
        self.modes = int(modes)

    def __call__(self, x: Array) -> Array:
        c, nx, ny = x.shape
        m = min(self.modes, nx // 2, ny // 2 + 1)
        xf = jnp.fft.rfft2(x, axes=(-2, -1))
        out_f = jnp.zeros_like(xf)

        w1 = (self.w1_re[:, :, :m, :m] + 1j * self.w1_im[:, :, :m, :m]).astype(jnp.complex64)
        w2 = (self.w2_re[:, :, :m, :m] + 1j * self.w2_im[:, :, :m, :m]).astype(jnp.complex64)

        out_f = out_f.at[:, :m, :m].set(jnp.einsum("ixy,oixy->oxy", xf[:, :m, :m], w1))
        out_f = out_f.at[:, -m:, :m].set(jnp.einsum("ixy,oixy->oxy", xf[:, -m:, :m], w2))
        return jnp.fft.irfft2(out_f, s=(nx, ny), axes=(-2, -1)).real


class _IsotropicDINOZAURMultiplier(eqx.Module):
    """Vanilla DINOZAUR 1-scalar-per-channel isotropic heat multiplier exp(-tau_c |k|^2)."""

    log_tau: Array
    domain_cm: float = eqx.field(static=True)
    modes: int = eqx.field(static=True)

    def __init__(self, width: int, domain_cm: float = 12.0, modes: int = 16, *, key: Array) -> None:
        self.log_tau = jnp.linspace(-2.2, 0.3, width, dtype=jnp.float32) + 0.05 * jax.random.normal(
            key, (width,), dtype=jnp.float32
        )
        self.domain_cm = float(domain_cm)
        self.modes = int(modes)

    def __call__(self, x: Array) -> Array:
        _, nx, ny = x.shape
        dx = self.domain_cm / float(nx)
        kx = (2.0 * math.pi * jnp.fft.fftfreq(nx, d=dx)).astype(jnp.float32)
        ky = (2.0 * math.pi * jnp.fft.rfftfreq(ny, d=dx)).astype(jnp.float32)
        KX, KY = jnp.meshgrid(kx, ky, indexing="ij")
        k2 = KX * KX + KY * KY
        # Optional spectral mode cutoff for systematic hyperparameter sweeps
        if self.modes > 0:
            k_max = 2.0 * math.pi * self.modes / self.domain_cm
            mask_k = (k2 <= k_max * k_max).astype(jnp.float32)
        else:
            mask_k = 1.0
        tau = jax.nn.softplus(self.log_tau)[:, None, None]
        mult = jnp.exp(-tau * k2[None, :, :]) * mask_k
        xf = jnp.fft.rfft2(x, axes=(-2, -1))
        return jnp.fft.irfft2(xf * mult, s=(nx, ny), axes=(-2, -1)).real


class _GeodesicDINOZAURBlock(eqx.Module):
    """Varadhan Geodesic-Preconditioned + Cortical-Flux-Masked DINOZAUR Block.

    Only 4 physical scalars per channel govern global+local transport:
      - tau_c    : diffusive spectral length scale exp(-tau_c |k|^2) on permeability-masked field
      - gamma_c  : reaction damping rate exp(-gamma_c)
      - alpha_geo: geodesic drift-escape transport along Varadhan g_esc = -grad(tau_esc)/||.||
      - alpha_fvm: barrier-respecting harmonic-mean FVM diffusion gate (zero cortical tunneling!)
    """

    log_tau: Array
    log_gamma: Array
    alpha_geo: Array
    alpha_fvm: Array
    local_dw: eqx.nn.Conv2d
    pw_mix: eqx.nn.Conv2d
    cond_film: eqx.nn.Linear
    domain_cm: float = eqx.field(static=True)
    modes: int = eqx.field(static=True)

    def __init__(
        self,
        width: int,
        cond_dim: int,
        domain_cm: float = 12.0,
        modes: int = 12,
        *,
        key: Array,
    ) -> None:
        k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)
        self.log_tau = jnp.linspace(-2.5, 0.2, width, dtype=jnp.float32) + 0.05 * jax.random.normal(
            k1, (width,), dtype=jnp.float32
        )
        self.log_gamma = jnp.full((width,), -2.5, dtype=jnp.float32) + 0.05 * jax.random.normal(
            k2, (width,), dtype=jnp.float32
        )
        self.alpha_geo = 0.15 * jax.random.normal(k3, (width,), dtype=jnp.float32)
        self.alpha_fvm = jnp.full((width,), 0.25, dtype=jnp.float32) + 0.03 * jax.random.normal(
            k4, (width,), dtype=jnp.float32
        )
        # Depthwise 3x3 local curvature branch (only 9*width params!) for sharp boundary layers
        self.local_dw = eqx.nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width, key=k5)
        self.pw_mix = eqx.nn.Conv2d(width * 2, width, kernel_size=1, key=k6)
        self.cond_film = eqx.nn.Linear(cond_dim, width * 2, key=k7)
        self.domain_cm = float(domain_cm)
        self.modes = int(modes)

    def __call__(
        self,
        h: Array,
        global_cond: Array,
        perm_mask: Array,
        grad_esc_x: Array,
        grad_esc_y: Array,
    ) -> Array:
        c, nx, ny = h.shape
        dx = self.domain_cm / float(nx)
        kx = (2.0 * math.pi * jnp.fft.fftfreq(nx, d=dx)).astype(jnp.float32)
        ky = (2.0 * math.pi * jnp.fft.rfftfreq(ny, d=dx)).astype(jnp.float32)
        KX, KY = jnp.meshgrid(kx, ky, indexing="ij")
        k2 = KX * KX + KY * KY
        if self.modes > 0:
            k_max = 2.0 * math.pi * self.modes / self.domain_cm
            mask_k = (k2 <= k_max * k_max).astype(jnp.float32)
        else:
            mask_k = 1.0

        tau = jax.nn.softplus(self.log_tau)[:, None, None]
        gamma = jax.nn.softplus(self.log_gamma)[:, None, None]
        mult = jnp.exp(-gamma - tau * k2[None, :, :]) * mask_k

        # 1. Permeability-masked spectral diffusion (zero tunneling across cortical bone!)
        perm_gate = jnp.clip(perm_mask, 0.0, 1.0)[None, :, :]
        h_masked = h * perm_gate
        hf = jnp.fft.rfft2(h_masked, axes=(-2, -1))
        h_spec = jnp.fft.irfft2(hf * mult, s=(nx, ny), axes=(-2, -1)).real * perm_gate

        # 2. Geodesic-aligned escape drift along Varadhan g_esc = -grad(tau_esc)/||.||
        gx, gy = _spatial_grad(h, self.domain_cm)
        geo_adv = self.alpha_geo[:, None, None] * (
            grad_esc_x[None, :, :] * gx + grad_esc_y[None, :, :] * gy
        ) * perm_gate

        # 3. Barrier-respecting harmonic-mean FVM diffusion + local 3x3 depthwise curvature branch
        h_fvm = self.alpha_fvm[:, None, None] * _barrier_fvm_diffusion(h, perm_mask, self.domain_cm)
        h_loc = self.local_dw(h_masked) * perm_gate

        local_branch = h_spec + geo_adv + h_fvm + 0.25 * h_loc
        mixed = self.pw_mix(jnp.concatenate([h, local_branch], axis=0))

        # FiLM thermodynamic modulation (T_sat, pH, water ratio, salt, log_k1, log_k2)
        film = self.cond_film(global_cond)
        scale_f, shift_f = jnp.split(film, 2, axis=0)
        mixed = mixed * (1.0 + 0.5 * jnp.tanh(scale_f)[:, None, None]) + (
            0.25 * shift_f[:, None, None]
        )
        # Allow local reaction evolution inside impermeable cortical cells too (via solid mask),
        # while spatial transport branches remain strictly permeability-gated!
        return h + jax.nn.gelu(mixed)


class _SharedOutputHeads(eqx.Module):
    """Physics-anchored spatial field & mass-conserving bath readout head."""

    field_head_1: eqx.nn.Conv2d
    field_head_2: eqx.nn.Conv2d
    bath_mlp_1: eqx.nn.Linear
    bath_mlp_2: eqx.nn.Linear
    n_snaps: int = eqx.field(static=True)

    def __init__(self, width: int, cond_dim: int, n_snaps: int, *, key: Array) -> None:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.field_head_1 = eqx.nn.Conv2d(width, width, kernel_size=1, key=k1)
        self.field_head_2 = eqx.nn.Conv2d(width, 2 * n_snaps, kernel_size=1, key=k2)
        # Bath head combines exact extracted mass-balance integral with latent summary + cond
        self.bath_mlp_1 = eqx.nn.Linear(width + cond_dim + n_snaps, 64, key=k3)
        self.bath_mlp_2 = eqx.nn.Linear(64, 3 * n_snaps, key=k4)
        self.n_snaps = int(n_snaps)

    def __call__(
        self,
        h: Array,
        global_cond: Array,
        col0: Array,
        mask_bath: Array,
        water_to_solid_ratio: Array,
    ) -> tuple[Array, Array]:
        solid = (1.0 - mask_bath)[None, :, :]
        raw = self.field_head_2(jax.nn.gelu(self.field_head_1(h)))
        raw_col = raw[: self.n_snaps]
        raw_hmw = raw[self.n_snaps :]

        # Hard physical bounds: remaining collagen in [0, col0], internal gelatin bounded by col0
        pred_col = col0[None, :, :] * jax.nn.sigmoid(raw_col) * solid
        pred_hmw = col0[None, :, :] * jax.nn.sigmoid(raw_hmw - 1.0) * solid
        pred_fields = jnp.concatenate([pred_col, pred_hmw], axis=0)

        # Exact mass-balance anchor: total mass released from solid interior -> finite bath [g/L]
        solid_cells = jnp.maximum(jnp.sum(1.0 - mask_bath), 1.0)
        bath_cells = jnp.maximum(water_to_solid_ratio * solid_cells, 1.0)
        released_mass = jnp.sum(
            jnp.maximum(col0[None, :, :] - pred_col - pred_hmw, 0.0), axis=(-2, -1)
        )
        # Theoretical max total dissolved protein (HMW + LMW) in bath [g/L]
        bath_anchor_gl = (released_mass / bath_cells) * 1000.0

        # Global latent pooling over solid interior
        h_pool = jnp.sum(h * solid, axis=(-2, -1)) / solid_cells
        z_in = jnp.concatenate([h_pool, global_cond, bath_anchor_gl / 30.0], axis=0)
        b_raw = self.bath_mlp_2(jax.nn.gelu(self.bath_mlp_1(z_in))).reshape(self.n_snaps, 3)

        # Split bath_anchor into HMW gelling fraction (in [0, 1]) + LMW peptides + off-flavor
        hmw_frac = jax.nn.sigmoid(b_raw[:, 0] + 1.0)
        hmw_corr = jax.nn.softplus(b_raw[:, 1]) * 2.0
        pred_bath_hmw = jnp.maximum(bath_anchor_gl * hmw_frac + 0.1 * (hmw_corr - 1.0), 0.0)
        pred_bath_lmw = jnp.maximum(bath_anchor_gl * (1.0 - hmw_frac), 0.0)
        pred_off = jax.nn.softplus(b_raw[:, 2] - 1.0) * 0.5
        pred_bath = jnp.stack([pred_bath_hmw, pred_bath_lmw, pred_off], axis=-1)
        return pred_fields, pred_bath


class DenseCompositeFNO2D(eqx.Module):
    """Baseline 1: Dense complex-tensor 2D FNO (Euclidean SDF, no Varadhan geodesic)."""

    lift: eqx.nn.Conv2d
    spec_layers: list[_SpectralConv2D]
    pw_layers: list[eqx.nn.Conv2d]
    heads: _SharedOutputHeads
    in_channels: int = eqx.field(static=True)
    modes: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    uses_geodesic: bool = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int = 10,
        cond_dim: int = 8,
        n_snaps: int = 8,
        *,
        width: int = 32,
        modes: int = 10,
        depth: int = 4,
        key: Array,
    ) -> None:
        keys = jax.random.split(key, 2 * depth + 2)
        self.lift = eqx.nn.Conv2d(in_channels, width, kernel_size=1, key=keys[0])
        self.spec_layers = [_SpectralConv2D(width, modes, key=keys[1 + i]) for i in range(depth)]
        self.pw_layers = [
            eqx.nn.Conv2d(width, width, kernel_size=1, key=keys[1 + depth + i]) for i in range(depth)
        ]
        self.heads = _SharedOutputHeads(width, cond_dim, n_snaps, key=keys[-1])
        self.in_channels = in_channels
        self.modes = modes
        self.width = width
        self.uses_geodesic = False

    def __call__(
        self,
        x_grid: Array,
        global_cond: Array,
        col0: Array,
        mask_bath: Array,
        d_rel: Array,
        water_to_solid_ratio: Array,
    ) -> tuple[Array, Array]:
        h = jax.nn.gelu(self.lift(x_grid[: self.in_channels]))
        for sp, pw in zip(self.spec_layers, self.pw_layers):
            h = h + jax.nn.gelu(sp(h) + pw(h))
        return self.heads(h, global_cond, col0, mask_bath, water_to_solid_ratio)


class VanillaDINOZAUR2D(eqx.Module):
    """Baseline 2: Isotropic DINOZAUR heat multiplier + spatial gradients (no geodesic/barrier)."""

    lift: eqx.nn.Conv2d
    multipliers: list[_IsotropicDINOZAURMultiplier]
    pw_layers: list[eqx.nn.Conv2d]
    heads: _SharedOutputHeads
    in_channels: int = eqx.field(static=True)
    modes: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    domain_cm: float = eqx.field(static=True)
    uses_geodesic: bool = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int = 10,
        cond_dim: int = 8,
        n_snaps: int = 8,
        *,
        width: int = 32,
        modes: int = 12,
        depth: int = 4,
        domain_cm: float = 12.0,
        key: Array,
    ) -> None:
        keys = jax.random.split(key, 2 * depth + 2)
        self.lift = eqx.nn.Conv2d(in_channels, width, kernel_size=1, key=keys[0])
        self.multipliers = [
            _IsotropicDINOZAURMultiplier(width, domain_cm=domain_cm, modes=modes, key=keys[1 + i])
            for i in range(depth)
        ]
        # Takes [h_diff, dx, dy] -> 3*width channels
        self.pw_layers = [
            eqx.nn.Conv2d(width * 3, width, kernel_size=1, key=keys[1 + depth + i])
            for i in range(depth)
        ]
        self.heads = _SharedOutputHeads(width, cond_dim, n_snaps, key=keys[-1])
        self.in_channels = in_channels
        self.modes = modes
        self.width = width
        self.domain_cm = float(domain_cm)
        self.uses_geodesic = False

    def __call__(
        self,
        x_grid: Array,
        global_cond: Array,
        col0: Array,
        mask_bath: Array,
        d_rel: Array,
        water_to_solid_ratio: Array,
    ) -> tuple[Array, Array]:
        h = jax.nn.gelu(self.lift(x_grid[: self.in_channels]))
        for mult, pw in zip(self.multipliers, self.pw_layers):
            h_d = mult(h)
            gx, gy = _spatial_grad(h_d, self.domain_cm)
            h = h + jax.nn.gelu(pw(jnp.concatenate([h_d, gx, gy], axis=0)))
        return self.heads(h, global_cond, col0, mask_bath, water_to_solid_ratio)


class GeodesicDINOZAUR2D(eqx.Module):
    """Flagship: Varadhan Geodesic-Preconditioned & Cortical-Flux-Masked DINOZAUR Operator."""

    lift: eqx.nn.Conv2d
    blocks: list[_GeodesicDINOZAURBlock]
    heads: _SharedOutputHeads
    in_channels: int = eqx.field(static=True)
    modes: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    domain_cm: float = eqx.field(static=True)
    uses_geodesic: bool = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int = 13,
        cond_dim: int = 8,
        n_snaps: int = 8,
        *,
        width: int = 32,
        modes: int = 12,
        depth: int = 4,
        domain_cm: float = 12.0,
        key: Array,
    ) -> None:
        keys = jax.random.split(key, depth + 2)
        # +5 channels: 3 multi-scale Varadhan escape bases + 2 analytical Arrhenius reaction priors
        self.lift = eqx.nn.Conv2d(in_channels + 5, width, kernel_size=1, key=keys[0])
        self.blocks = [
            _GeodesicDINOZAURBlock(
                width, cond_dim, domain_cm=domain_cm, modes=modes, key=keys[1 + i]
            )
            for i in range(depth)
        ]
        self.heads = _SharedOutputHeads(width, cond_dim, n_snaps, key=keys[-1])
        self.in_channels = in_channels
        self.modes = modes
        self.width = width
        self.domain_cm = float(domain_cm)
        self.uses_geodesic = True

    def __call__(
        self,
        x_grid: Array,
        global_cond: Array,
        col0: Array,
        mask_bath: Array,
        d_rel: Array,
        water_to_solid_ratio: Array,
    ) -> tuple[Array, Array]:
        # Channels 10, 11, 12 are Varadhan tau_esc/5 and unit escape vector (grad_esc_x, grad_esc_y)
        tau_norm = x_grid[10]
        grad_esc_x = x_grid[11]
        grad_esc_y = x_grid[12]

        # Analytical Arrhenius reaction rates from global_cond[6], global_cond[7]
        k1_est = 0.026 * jnp.exp(jnp.clip(global_cond[6] * 2.5, -5.0, 5.0))
        k2_est = 0.0024 * jnp.exp(jnp.clip(global_cond[7] * 2.5, -5.0, 5.0))
        # Mid-horizon (t=120m) analytical collagen survival & consecutive HMW gelatin reaction prior
        e1 = jnp.exp(-k1_est * 110.0)
        e2 = jnp.exp(-k2_est * 110.0)
        col_prior = col0 * e1 * 10.0
        hmw_prior = col0 * (k1_est / jnp.maximum(jnp.abs(k1_est - k2_est), 1e-4)) * jnp.abs(e2 - e1) * (1.0 - jnp.exp(-tau_norm * 4.0)) * 10.0

        # Multi-scale Varadhan exponential escape basis + analytical Arrhenius priors
        geo_basis = jnp.stack(
            [
                jnp.exp(-tau_norm * 1.0),
                jnp.exp(-tau_norm * 3.0),
                jnp.exp(-tau_norm * 8.0),
                col_prior,
                hmw_prior,
            ],
            axis=0,
        )
        h = jax.nn.gelu(self.lift(jnp.concatenate([x_grid, geo_basis], axis=0)))
        for blk in self.blocks:
            h = blk(h, global_cond, d_rel, grad_esc_x, grad_esc_y)
        return self.heads(h, global_cond, col0, mask_bath, water_to_solid_ratio)


def count_parameters(model: eqx.Module) -> int:
    """Count total trainable scalar parameters in an Equinox module."""
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    return int(sum(int(x.size) for x in leaves))

