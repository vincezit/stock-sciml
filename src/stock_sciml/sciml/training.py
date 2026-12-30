"""Training, evaluation, cortical-tunneling audit, and step-by-step telemetry logging."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from stock_sciml.sciml.operators import count_parameters

Array = jax.Array


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    model: eqx.Module
    param_count: int
    history: list[dict[str, float]]
    best_val_field_l2: float
    best_val_bath_l2: float
    ood_field_l2: float
    ood_bath_l2: float
    ood_cortical_leak: float
    superres_field_l2: float
    superres_bath_l2: float
    train_seconds: float
    infer_ms: float


def _batch_forward(model: eqx.Module, batch: dict[str, Array]) -> tuple[Array, Array]:
    return jax.vmap(model)(
        batch["x_grid"],
        batch["global_cond"],
        batch["col0"],
        batch["mask_bath"],
        batch["d_rel"],
        batch["water_ratio"],
    )


def _evaluate_split_jax(model: eqx.Module, batch: dict[str, Array]) -> dict[str, Array]:
    """JIT-safe relative L2 field error, bath curve error, and cortical barrier leakage."""
    pf, pb = _batch_forward(model, batch)
    yf = batch["y_fields"]
    yb = batch["y_bath"]

    f_num = jnp.sqrt(jnp.sum((pf - yf) ** 2, axis=(1, 2, 3)))
    f_den = jnp.sqrt(jnp.sum(yf**2, axis=(1, 2, 3))) + 1e-6
    field_rel_l2 = jnp.mean(f_num / f_den)

    scale = jnp.array([25.0, 15.0, 0.5], dtype=jnp.float32)[None, None, :]
    b_num = jnp.sqrt(jnp.sum(((pb - yb) / scale) ** 2, axis=(1, 2)))
    b_den = jnp.sqrt(jnp.sum((yb / scale) ** 2, axis=(1, 2))) + 1e-5
    bath_rel_l2 = jnp.mean(b_num / b_den)

    hmw_mae_gl = jnp.mean(jnp.abs(pb[:, :, 0] - yb[:, :, 0]))

    n_snaps = pf.shape[1] // 2
    p_hmw = pf[:, n_snaps:]
    y_hmw = yf[:, n_snaps:]
    cort_mask = ((batch["d_rel"] < 0.02) & (batch["mask_bath"] < 0.5)).astype(jnp.float32)[:, None, :, :]
    cort_leak = jnp.sum(jnp.abs(p_hmw - y_hmw) * cort_mask) / (jnp.sum(cort_mask) * n_snaps + 1e-6)

    loss = jnp.mean((pf - yf) ** 2) * 100.0 + jnp.mean(((pb - yb) / scale) ** 2)
    return {
        "loss": loss,
        "field_rel_l2": field_rel_l2,
        "bath_rel_l2": bath_rel_l2,
        "hmw_mae_gl": hmw_mae_gl,
        "cortical_leak": cort_leak,
    }


def evaluate_split(model: eqx.Module, batch: dict[str, Array]) -> dict[str, float]:
    """Compute float metrics dict for a split."""
    return {k: float(v) for k, v in _evaluate_split_jax(model, batch).items()}


def train_operator(
    run_id: str,
    model: eqx.Module,
    train_batch: dict[str, Array],
    val_batch: dict[str, Array],
    ood_batch: dict[str, Array],
    superres_batch: dict[str, Array],
    *,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    lambda_phys: float = 0.20,
    history_csv: Path | None = None,
    seed: int = 0,
) -> TrainResult:
    """Train a neural operator with step-by-step train/val/OOD logging and best-val checkpointing."""
    n_train = int(train_batch["x_grid"].shape[0])
    steps_per_epoch = max(1, n_train // batch_size)
    total_steps = epochs * steps_per_epoch

    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(total_steps, 1), alpha=0.05)
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.5),
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay),
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    scale = jnp.array([25.0, 15.0, 0.5], dtype=jnp.float32)[None, None, :]

    def loss_fn(m: eqx.Module, b: dict[str, Array]) -> Array:
        pf, pb = _batch_forward(m, b)
        yf = b["y_fields"]
        yb = b["y_bath"]

        # Direct relative L2 + MSE field loss (aligns gradient with evaluation metric across cuts)
        f_num = jnp.sqrt(jnp.sum((pf - yf) ** 2, axis=(1, 2, 3)) + 1e-8)
        f_den = jnp.sqrt(jnp.sum(yf**2, axis=(1, 2, 3)) + 1e-6)
        l_field_rel = jnp.mean(f_num / f_den)
        l_field_mse = jnp.mean((pf - yf) ** 2) * 80.0
        l_bath = jnp.mean(((pb - yb) / scale) ** 2)

        # Physics-informed penalty: monotonic collagen decay & mass upper bound (<= col0)
        # (Note: cortical bone holds col_cortical that hydrolyzes in place, so we do NOT zero it!)
        n_snaps = pf.shape[1] // 2
        p_col = pf[:, :n_snaps]
        p_hmw = pf[:, n_snaps:]
        solid = (1.0 - b["mask_bath"])[:, None, :, :]
        mono_viol = jnp.mean(jnp.maximum(p_col[:, 1:] - p_col[:, :-1], 0.0) ** 2) * 200.0
        mass_viol = jnp.mean(jnp.maximum((p_col + p_hmw) - 1.02 * b["col0"][:, None, :, :], 0.0) ** 2 * solid) * 200.0

        return l_field_rel + l_field_mse + 1.0 * l_bath + lambda_phys * (mono_viol + mass_viol)

    @eqx.filter_jit
    def make_step(m: eqx.Module, state: Any, b: dict[str, Array]):
        loss_val, grads = eqx.filter_value_and_grad(loss_fn)(m, b)
        updates, state = optimizer.update(grads, state, eqx.filter(m, eqx.is_array))
        m = eqx.apply_updates(m, updates)
        return m, state, loss_val

    eval_jit = eqx.filter_jit(_evaluate_split_jax)
    rng = np.random.default_rng(seed)

    history: list[dict[str, float]] = []
    best_val_score = float("inf")
    best_model = model
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        ep_losses = []
        for s in range(steps_per_epoch):
            idx = perm[s * batch_size : (s + 1) * batch_size]
            mb = {k: v[idx] for k, v in train_batch.items()}
            model, opt_state, l_val = make_step(model, opt_state, mb)
            ep_losses.append(float(l_val))

        tr_loss = float(np.mean(ep_losses))
        # Log full val & OOD telemetry every epoch for transparent convergence plots
        val_m = {k: float(v) for k, v in eval_jit(model, val_batch).items()}
        ood_m = {k: float(v) for k, v in eval_jit(model, ood_batch).items()}
        row = {
            "epoch": float(epoch),
            "train_loss": tr_loss,
            "val_loss": val_m["loss"],
            "val_field_l2": val_m["field_rel_l2"],
            "val_bath_l2": val_m["bath_rel_l2"],
            "val_hmw_mae_gl": val_m["hmw_mae_gl"],
            "ood_field_l2": ood_m["field_rel_l2"],
            "ood_bath_l2": ood_m["bath_rel_l2"],
            "ood_cortical_leak": ood_m["cortical_leak"],
        }
        history.append(row)

        val_score = val_m["field_rel_l2"] + 0.5 * val_m["bath_rel_l2"]
        if val_score < best_val_score:
            best_val_score = val_score
            best_model = model

    train_sec = time.perf_counter() - t0
    best_val = evaluate_split(best_model, val_batch)
    best_ood = evaluate_split(best_model, ood_batch)
    best_sr = evaluate_split(best_model, superres_batch)

    # Measure single-cut inference latency (warmed JIT)
    single_fn = eqx.filter_jit(best_model)
    _ = single_fn(
        val_batch["x_grid"][0],
        val_batch["global_cond"][0],
        val_batch["col0"][0],
        val_batch["mask_bath"][0],
        val_batch["d_rel"][0],
        val_batch["water_ratio"][0],
    )
    t_inf0 = time.perf_counter()
    for _ in range(25):
        out_f, _ = single_fn(
            val_batch["x_grid"][0],
            val_batch["global_cond"][0],
            val_batch["col0"][0],
            val_batch["mask_bath"][0],
            val_batch["d_rel"][0],
            val_batch["water_ratio"][0],
        )
        out_f.block_until_ready()
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0 / 25.0

    if history_csv is not None:
        history_csv.parent.mkdir(parents=True, exist_ok=True)
        with history_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    return TrainResult(
        run_id=run_id,
        model=best_model,
        param_count=count_parameters(best_model),
        history=history,
        best_val_field_l2=best_val["field_rel_l2"],
        best_val_bath_l2=best_val["bath_rel_l2"],
        ood_field_l2=best_ood["field_rel_l2"],
        ood_bath_l2=best_ood["bath_rel_l2"],
        ood_cortical_leak=best_ood["cortical_leak"],
        superres_field_l2=best_sr["field_rel_l2"],
        superres_bath_l2=best_sr["bath_rel_l2"],
        train_seconds=train_sec,
        infer_ms=infer_ms,
    )

