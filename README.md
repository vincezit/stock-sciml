# StockPot-SciML (`Geodesic-DINOZAUR`): Varadhan Geodesic-Preconditioned Neural Operators for Blocked-Boundary Composite Reaction-Diffusion (JAX)

A config-driven, end-to-end differentiable **JAX** (`jax`, `equinox`, `diffrax`, `optax`) physics simulator and **Varadhan Geodesic-Preconditioned Neural Operator** toolkit for **pressure-cooker stock extraction optimization**—with a zero-code-change config swap to **pressurized industrial autoclave ore/battery-cathode acid leaching**.

---

## Why Pressure-Cooker Stock Is a Mathematically Closed SciML Problem

Unlike open-pan cooking (uncontrolled stove hot spots, pan warping, flipping schedules), a sealed pressure cooker **thermodynamically clamps the bath boundary temperature** via Clausius–Clapeyron liquid-vapor equilibrium (`11.6 psi` / `80 kPa` electric $\to 117.1\text{ °C}$; `15 psi` / `103.4 kPa` stovetop $\to 120.9\text{ °C}$) with zero evaporation loss. Because mature bovine collagen hydrolysis has a high activation energy ($E_{a,1} \approx 124\text{ kJ/mol}$), reaction rates at `121 °C` are **`>40×` faster** than at `85 °C`—making sub-`100 °C` ramp-up heater variance negligible.

Inside each submerged composite cut $\Omega_m$ coupled to the finite liquid bath $V_{\text{water}}$, an interior optimal release time $t^*$ emerges from competing kinetics and blocked-boundary transport:

$$\text{Insoluble Collagen } C_{\text{col}}(\mathbf{x},t) \xrightarrow{k_1(T,\text{pH},I)} \text{High-MW Gelling Gelatin } G_{\text{HMW}}(\mathbf{x},t) \xrightarrow{k_2(T,\text{pH})} \text{Non-Gelling Peptides } P_{\text{LMW}}$$

- **Impermeable Cortical Bone Walls:** Dense cortical bone ($D_{\text{cort}} / D_{\text{meat}} \approx 10^{-4}$) blocks radial diffusion, forcing macromolecules to route around bone walls out through the butcher's saw-cut apertures.
- **Why Vanilla FNO & Vanilla DINOZAUR Struggle:** Global periodic Fourier multipliers ($e^{-\tau |\mathbf{k}|^2}$) tunnel mass illegally across cortical bone barriers and overfit training topologies (`2.37M`-param FNO drops from `32.59%` ID to `40.36%` OOD).
- **Our Architectural Fix (`Geodesic-DINOZAUR`):** Solves a sub-millisecond matrix-free JAX CG **Varadhan Screened-Poisson Geodesic PDE** $(I - \ell^2 \nabla \cdot (D_{\text{rel}}\nabla))u = 0$ with harmonic-mean zero-flux faces to compute the true diffusive escape distance $\tau_{\text{esc}}(\mathbf{x}) = -\ell \ln u(\mathbf{x})$ around cortical barriers, pairing multi-scale escape bases with permeability-masked spectral multipliers (`4 physical scalars/ch`), geodesic escape drift, barrier-respecting FVM flux gating, and **Empirical-Fisher Diagonal-Laplace UQ**.

---

## Visual Highlights

### 1. Zero-Shot `32 -> 64` Super-Resolution on Unseen OOD L-Elbow Composite Bone Geometry
*`GeodesicDINOZAUR2D` (`17,320` params — **`136.8×` smaller** than `2.37M`-param `DenseCompositeFNO2D`) routes gelatin escape around impermeable cortical bone walls via the Varadhan geodesic $\tau_{\text{esc}}$, eliminating FNO ringing on unseen topologies:*

![Geodesic-DINOZAUR vs Dense FNO on OOD 64x64 L-Elbow](experiments/geodesic_vs_fno_ood_hero.png)

### 2. Step-by-Step Training, Validation & Held-Out OOD Generalization Curves (6-Model Sweep)
*Logged across `360` train / `90` val / `90` held-out OOD-cut-topology (`diagonal_elbow_bone`, `notched_pipe`, `eccentric_double_wall`) + `24` `64×64` zero-shot super-resolution FVM trajectories (CPU baseline; scale to `1,800+` samples on Colab L4):*

![6-Model Architectural and Spectral Sweep](experiments/loss_and_generalization_curves.png)

### 3. Differentiable Butcher Cut-Playbook with Native Spectral-Laplace Bayesian UQ
*Same `1.4 kg` beef bones in `2.5 L` water at `15 psi`, three cut geometries—showing why cross-cutting or splitting long cortical marrow pipes unlocks solid refrigerator gel (`>=13 g/L`) before hitting the metallic/bitter off-flavor cliff:*

![Differentiable Butcher Cut Playbook with Laplace UQ](experiments/butcher_cut_playbook_uq.png)

### 4. Real-World Culinary Protocol Validation & Config-Swappable Industrial Autoclave Twin
*Evaluated against 10 documented pressure-cooker stock protocols (`10/10` flavor/overcook audit, `7/10` exact gel-set tier) and swapped via one YAML preset (`hydromet_cathode_leaching.yaml`) to pressurized `130 °C` battery-cathode/ore acid leaching:*

![Culinary Protocol Validation](experiments/culinary_protocol_validation.png)

![Industrial Autoclave Dual-Use Twin](experiments/industrial_autoclave_twin.png)

### 5. Cutting-Board Photo $\to$ Multi-Piece Varadhan Geodesic Playbook & Counterfactual Sensitivity Audit
*CIE $L^*a^*b^*$ multi-piece segmentation preserves true physical scale (`px/cm`), recovers 3D piece thickness from kitchen-scale mass, runs all pieces in a single `jax.vmap` `Geodesic-DINOZAUR` batch, and tracks exact FVM PDE partial derivatives across Water Volume, Salt (`NaCl`), Mirepoix/Acid, and 3D Thickness:*

![Cutting-Board Photo to Pressure-Cooker Playbook](experiments/cutting_board_to_playbook_demo.png)

![Counterfactual Parameter Sensitivity Audit](experiments/counterfactual_sensitivity_audit.png)

---

## Verified Local CPU Benchmark Table (`experiments/sweep_summary.csv`)

| Model | Params | Compression | Val $L^2$ (ID) | OOD Cut $L^2$ | Zero-Shot `32->64` SR | Inference |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_fno_m8_w32` | `1,059,304` | `1.0×` | `33.21%` | `42.31%` | `40.82%` | `2.00 ms` |
| `dense_fno_m12_w32` | `2,370,024` | `1.0×` | `32.59%` | `40.36%` | `39.26%` | `3.38 ms` |
| `vanilla_dinozaur_m12_w32` | `19,048` | `124.4×` | `34.64%` | `39.39%` | `39.06%` | `2.25 ms` |
| **`geodesic_dinozaur_m6_w32`** | **`17,320`** | **`136.8×`** | `34.17%` | **`35.50%`** | **`34.27%`** | `3.31 ms` |
| `geodesic_dinozaur_m12_w32` | `17,320` | `136.8×` | `34.36%` | `36.64%` | `35.20%` | `3.26 ms` |
| `geodesic_dinozaur_m16_w32` | `17,320` | `136.8×` | `33.55%` | `36.28%` | `35.25%` | `3.26 ms` |

- **Laplace UQ fit time:** `1.23 s` on CPU over the compact physical transport parameters.
- **$H^{-1}$ Sobolev OOD Residual:** `0.0108` (ID) $\to$ `0.0172` (OOD unseen cut topologies).

---

## Quick Start & Colab L4 Git Push/Pull Workflow

```bash
# 1. Install environment & run physics + operator verification suite
uv sync
uv run pytest -v

# 2. Reproduce local CPU sweep, UQ, culinary validation, industrial twin & cutting-board demo
uv run python scripts/run_geodesic_dinozaur_sweep.py --mode cpu --out_dir experiments
uv run python scripts/validate_culinary_and_industrial.py --out_dir experiments
uv run python scripts/analyze_cutting_board.py --demo --out_dir experiments

# 3. Analyze your own top-down cutting-board photo
uv run python scripts/analyze_cutting_board.py --image my_board.jpg \
    --board_width_cm 36 --meat_g 1400 --veg_g 350 --water_l 2.5 --salt_g 0 --pressure_psi 15
```

### Scaling to NVIDIA L4 GPU on Google Colab (Git Push/Pull)
1. Push this repo to GitHub (`git init && git add . && git commit -m "init: stock-sciml Geodesic-DINOZAUR" && git push`).
2. Open [notebooks/colab_l4_geodesic_dinozaur.ipynb](notebooks/colab_l4_geodesic_dinozaur.ipynb) in Google Colab on an **L4 GPU**, set `GITHUB_REPO_URL` (and `GH_TOKEN` in Colab Secrets if private), and click **Runtime -> Run All**.
3. Cell 2 runs the full `1,800`-sample + `64×64` L4 sweep (`--mode l4 --out_dir experiments/l4_runs`), and Cell 3 commits and pushes the CSV telemetry and plots straight back to GitHub (`git pull` locally to sync).

---

## Swappable Presets (`configs/`)
- `configs/beef_pressure_stock.yaml` — Mature bovine collagen ($E_{a,1}=124\text{ kJ/mol}$), cortical barriers, mirepoix off-flavor.
- `configs/poultry_wing_stock.yaml` — Labile avian collagen ($E_{a,1}=108.5\text{ kJ/mol}$), `~45 min` peak at `15 psi`.
- `configs/hydromet_cathode_leaching.yaml` — Industrial twin: `130 °C` pressurized autoclave battery-cathode/ore acid leaching.
