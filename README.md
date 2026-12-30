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

### 1. Zero-Shot `32 -> 64` Super-Resolution on Unseen OOD L-Elbow Composite Bone Geometry (L4 v2 Run)
*`GeodesicDINOZAUR2D v2` (`19,304` params — **`122.8×` smaller** than `2.37M`-param `DenseCompositeFNO2D`) routes gelatin escape around impermeable cortical bone walls via the Varadhan geodesic $\tau_{\text{esc}}$ + Arrhenius-Varadhan physics anchoring, cutting held-out OOD Field $L^2$ in half (**`9.13%`** vs. **`18.64%`** Dense FNO and **`18.21%`** Vanilla DINOZAUR) and achieving **`10.17%`** zero-shot `32 -> 64` super-resolution across all unseen OOD topologies:*

![Geodesic-DINOZAUR vs Dense FNO on OOD 64x64 L-Elbow](experiments/l4_runs/geodesic_vs_fno_ood_hero.png)

### 2. Step-by-Step Training, Validation & Held-Out OOD Generalization Curves (L4 `1,800`-Sample Sweep)
*Logged across `1,200` train / `300` val / `300` held-out OOD-cut-topology (`diagonal_elbow_bone`, `notched_pipe`, `eccentric_double_wall`) + `64` `64×64` zero-shot super-resolution FVM trajectories on NVIDIA L4 GPU (`110` epochs):*

![6-Model Architectural and Spectral Sweep](experiments/l4_runs/loss_and_generalization_curves.png)

### 3. Differentiable Butcher Cut-Playbook with Native Spectral-Laplace Bayesian UQ
*Same `1.4 kg` beef bones in `2.5 L` water at `15 psi`, three cut geometries—showing why cross-cutting or splitting long cortical marrow pipes unlocks solid refrigerator gel (`>=13 g/L`) before hitting the metallic/bitter off-flavor cliff:*

![Differentiable Butcher Cut Playbook with Laplace UQ](experiments/l4_runs/butcher_cut_playbook_uq.png)

### 4. Real-World Culinary Protocol Validation & Config-Swappable Industrial Autoclave Twin
*Evaluated against 10 documented pressure-cooker stock protocols (`10/10` flavor/overcook audit, `7/10` exact gel-set tier) and swapped via one YAML preset (`hydromet_cathode_leaching.yaml`) to pressurized `130 °C` battery-cathode/ore acid leaching:*

![Culinary Protocol Validation](experiments/culinary_protocol_validation.png)

![Industrial Autoclave Dual-Use Twin](experiments/industrial_autoclave_twin.png)

### 5. Multi-Geometry & Real-Photo Generalization Showcase (`OWLv2 + SAM + Depth Anything V2` $\to$ `Geodesic-DINOZAUR v2`)
*Same `19.3k`-param operator and zero-shot foundation-vision frontend evaluated across **4 distinct geometries and cut compositions**—proving it is not tuned to a single meat or cut shape:*

| Trial | Detected Composition | Mean 3D Height | Optimal Time | Peak Bloom Gel | Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Synthetic Wood Board** (pipe bones + rings + cubes + veg) | `6` meat/bone + `3` veg | `6.5 cm` | `60 ± 6 m` | `7.95 g/L` | Flags cortical bottlenecks |
| **Real Osso Buco Shank** (`osso_buco.jpg`) | `1` intact shank (`450 g`) + `1` herb (`10 g`) | `3.9 cm` | `180 ± 16 m` | `9.22 g/L` | `soft_gel` / `clean` |
| **Real Boneless Beef Cubes** (`beef_cubes.jpg`) | `10` boneless cubes + `0` veg | `3.5 cm` | `150 ± 14 m` | `10.81 g/L` | `soft_gel` / `clean` |
| **Full *Mise en Place* Flat-Lay** (`stock_mise_en_place.jpg`) | `9` marrow/short-rib + `19` veg/herbs | `3.0 cm` | `30 ± 6 m` | `9.01 g/L` | Flags bottlenecks + veg stage |

#### a) Real Osso Buco Shank (Intact Bone + Marrow + Touching Rosemary)
![Real Osso Buco Foundation Vision to Playbook](experiments/l4_runs/foundation_osso_buco/cutting_board_to_playbook_demo.png)

#### b) Real Boneless Beef Cubes (Touching 3D Pile, Zero False Bone/Veg)
![Real Beef Cubes Foundation Vision to Playbook](experiments/l4_runs/foundation_beef_cubes/cutting_board_to_playbook_demo.png)

#### c) Full Stock *Mise en Place* Flat-Lay (Marrow Bones, Short Ribs, Leeks, Celery, Carrots, Onions, Herbs)
![Full Mise en Place Foundation Vision to Playbook](experiments/l4_runs/foundation_mise_en_place/cutting_board_to_playbook_demo.png)

#### d) Synthetic Multi-Piece Wood Cutting Board (Uncut Pipe Bones + Osso Buco Rings + Meat Cubes + Mirepoix)
![Synthetic Multi-Piece Cutting Board Demo](experiments/l4_runs/cutting_board_to_playbook_demo.png)

### 6. Zero-Shot `32 -> 64` Super-Resolution on a REAL Asymmetric Osso Buco Photograph (Zero Photo Training Data)
*Trained strictly on synthetic `32×32` cuts and tested zero-shot at `64×64` on a real Osso Buco photograph: `2.37M`-param Dense FNO tunnels trapped marrow straight through the teardrop cortical bone wall (**`40.7%`** $L^2$ error), while `19.3k`-param `Geodesic-DINOZAUR v2` captures the exact blocked-boundary trapping at **`12.6%`** $L^2$ (**`3.22×` lower error at `122.8×` fewer parameters**):*

![Real Osso Buco Zero-Shot 32->64 Super-Resolution](experiments/real_osso_buco_superres_64.png)

![Counterfactual Parameter Sensitivity Audit](experiments/l4_runs/counterfactual_sensitivity_audit.png)

---

## Verified NVIDIA L4 GPU Benchmark Table (`experiments/l4_runs/sweep_summary.csv`)

| Model | Params | Compression | Val Field $L^2$ | Val Bath $L^2$ | OOD Field $L^2$ | OOD Bath $L^2$ | Zero-Shot `32->64` SR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_fno_m8_w32` | `1,059,432` | `1.0×` | `3.24%` | `13.02%` | `19.66%` | `16.04%` | `17.19%` |
| `dense_fno_m12_w32` | `2,370,152` | `1.0×` | `3.24%` | `15.57%` | `18.64%` | `22.47%` | `16.66%` |
| `vanilla_dinozaur_m12_w32` | `19,176` | `123.6×` | `3.68%` | `12.18%` | `18.21%` | `15.19%` | `15.95%` |
| `geodesic_dinozaur_m6_w32` | `19,304` | `122.8×` | **`2.86%`** | `11.53%` | `9.37%` | `13.97%` | `10.79%` |
| `geodesic_dinozaur_m12_w32` | `19,304` | `122.8×` | `2.96%` | **`10.84%`** | `9.43%` | **`12.65%`** | **`10.17%`** |
| **`geodesic_dinozaur_m16_w32`** | **`19,304`** | **`122.8×`** | `3.02%` | `11.90%` | **`9.13%`** | `13.32%` | `10.76%` |

- **OOD Cut-Topology Generalization:** **`2.04×` lower OOD Field $L^2$** (`9.13%` vs. `18.64%`) and **`1.78×` lower OOD Bath $L^2$** (`12.65%` vs. `22.47%`) than `2.37M`-param FNO, and **`1.99×` lower OOD Field $L^2$** than Vanilla DINOZAUR (`18.21%`).
- **Zero-Shot `32 -> 64` Super-Resolution:** **`10.17%`** vs. `16.66%` (Dense FNO) and `15.95%` (Vanilla DINOZAUR).
- **Laplace UQ fit time:** `4.05 s` over the compact physical transport scalars.
- **$H^{-1}$ Sobolev OOD Residual:** `0.0240` (ID) $\to$ `0.0394` (OOD unseen cut topologies).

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
