"""Sequence simulation, loss, and metric utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf

from .data_io import normalize_numpy, normalize_tensor
from .physics import powertrain_step_np, powertrain_step_tf


def build_model_inputs_tf(row, norm_params):
    """Build the seven TensorFlow model inputs from one standardized row."""
    (
        F_min, F_max, R_min, R_max, M_min, M_max, beta_min, beta_max,
        CpF_min, CpF_max, CpR_min, CpR_max, Aux_min, Aux_max,
    ) = norm_params

    v_tgt = row[1]
    slope = row[2]
    ubat = row[3]
    soc = row[5]
    n_f = row[6]
    t_f = row[7]
    p_f = row[10]
    n_r = row[11]
    t_r = row[12]
    p_r = row[15]
    p_total = row[16]
    ags_open = row[17]
    tin_f = row[18]
    tout_f = row[19]
    tin_r = row[20]
    tout_r = row[21]
    temp_f = row[22]
    temp_r = row[23]
    mdot_f = row[24]
    mdot_r = row[25]

    F_in = normalize_tensor(tf.stack([v_tgt, slope, soc, p_f, t_f, n_f])[None, :], F_min, F_max)
    R_in = normalize_tensor(tf.stack([v_tgt, slope, soc, p_r, t_r, n_r])[None, :], R_min, R_max)
    M_in = normalize_tensor(tf.stack([v_tgt, slope, soc, t_f, n_f, t_r, n_r])[None, :], M_min, M_max)
    beta_in = normalize_tensor(tf.stack([v_tgt, soc, ags_open, tin_f, tout_f, tin_r, tout_r])[None, :], beta_min, beta_max)
    CpF_in = normalize_tensor(tf.stack([v_tgt, slope, tin_f, tout_f, temp_f, mdot_f])[None, :], CpF_min, CpF_max)
    CpR_in = normalize_tensor(tf.stack([v_tgt, slope, tin_r, tout_r, temp_r, mdot_r])[None, :], CpR_min, CpR_max)
    Aux_in = normalize_tensor(tf.stack([v_tgt, ubat, slope, soc, ags_open, p_total, p_f, p_r])[None, :], Aux_min, Aux_max)
    return [F_in, R_in, M_in, beta_in, CpF_in, CpR_in, Aux_in]


def build_model_inputs_np(row, norm_params):
    """Build the seven NumPy model inputs from one standardized row."""
    (
        F_min, F_max, R_min, R_max, M_min, M_max, beta_min, beta_max,
        CpF_min, CpF_max, CpR_min, CpR_max, Aux_min, Aux_max,
    ) = norm_params

    F_in = normalize_numpy(np.array([[row[1], row[2], row[5], row[10], row[7], row[6]]], np.float32), F_min, F_max)
    R_in = normalize_numpy(np.array([[row[1], row[2], row[5], row[15], row[12], row[11]]], np.float32), R_min, R_max)
    M_in = normalize_numpy(np.array([[row[1], row[2], row[5], row[7], row[6], row[12], row[11]]], np.float32), M_min, M_max)
    beta_in = normalize_numpy(np.array([[row[1], row[5], row[17], row[18], row[19], row[20], row[21]]], np.float32), beta_min, beta_max)
    CpF_in = normalize_numpy(np.array([[row[1], row[2], row[18], row[19], row[22], row[24]]], np.float32), CpF_min, CpF_max)
    CpR_in = normalize_numpy(np.array([[row[1], row[2], row[20], row[21], row[23], row[25]]], np.float32), CpR_min, CpR_max)
    Aux_in = normalize_numpy(np.array([[row[1], row[3], row[2], row[5], row[17], row[16], row[10], row[15]]], np.float32), Aux_min, Aux_max)
    return [F_in, R_in, M_in, beta_in, CpF_in, CpR_in, Aux_in]


def initial_sim_state(sequence):
    """Initialize the physical state from the first sequence sample."""
    row = sequence[0]
    return (
        row[3], row[1], row[2], row[18], row[20], row[24], row[25], row[17],
        row[16], row[10], row[15], row[19], row[21], row[6], row[7], row[11], row[12],
    )


def drivers_from_row(row, next_row):
    """Build the driver tuple consumed by ``powertrain_step``."""
    return (
        row[3], row[1], row[2], row[18], row[20], row[24], row[25],
        row[17], row[27], row[28], row[7], row[6], row[12], row[11], next_row[1],
    )


def train_or_eval_sequence_tf(model, sequence_tensor, norm_params, vehicle_params, optimizer=None):
    """Train or validate on one operating sequence.

    ``optimizer=None`` performs validation only; otherwise gradients update the model.
    """
    seq_len = tf.shape(sequence_tensor)[0]

    def forward_pass():
        sim_state = initial_sim_state(sequence_tensor)
        pred_total = tf.TensorArray(tf.float32, size=seq_len - 1)
        pred_f = tf.TensorArray(tf.float32, size=seq_len - 1)
        pred_r = tf.TensorArray(tf.float32, size=seq_len - 1)
        pred_tout_f = tf.TensorArray(tf.float32, size=seq_len - 1)
        pred_tout_r = tf.TensorArray(tf.float32, size=seq_len - 1)
        pred_v = tf.TensorArray(tf.float32, size=seq_len - 1)

        for t in tf.range(seq_len - 1):
            row = sequence_tensor[t]
            next_row = sequence_tensor[t + 1]
            params_correct = model(build_model_inputs_tf(row, norm_params), training=optimizer is not None)
            sim_state = powertrain_step_tf(sim_state, drivers_from_row(row, next_row), params_correct, vehicle_params)
            pred_total = pred_total.write(t, sim_state[8])
            pred_f = pred_f.write(t, sim_state[9])
            pred_r = pred_r.write(t, sim_state[10])
            pred_tout_f = pred_tout_f.write(t, sim_state[11])
            pred_tout_r = pred_tout_r.write(t, sim_state[12])
            pred_v = pred_v.write(t, sim_state[1])

        # Physical-model power is in W while labels are in kW.
        p_total = 0.001 * pred_total.stack()
        p_f = 0.001 * pred_f.stack()
        p_r = 0.001 * pred_r.stack()
        tout_f = pred_tout_f.stack()
        tout_r = pred_tout_r.stack()
        v_pred = pred_v.stack()

        true_total = sequence_tensor[1:, 16]
        true_f = sequence_tensor[1:, 10]
        true_r = sequence_tensor[1:, 15]
        true_tout_f = sequence_tensor[1:, 19]
        true_tout_r = sequence_tensor[1:, 21]
        true_v = sequence_tensor[1:, 1]

        loss_v = tf.sqrt(tf.reduce_mean(tf.square(v_pred - true_v)))
        loss_total = tf.sqrt(tf.reduce_mean(tf.square(p_total - true_total)))
        loss_f = tf.sqrt(tf.reduce_mean(tf.square(p_f - true_f)))
        loss_r = tf.sqrt(tf.reduce_mean(tf.square(p_r - true_r)))
        loss_tout_f = tf.sqrt(tf.reduce_mean(tf.square(tout_f - true_tout_f)))
        loss_tout_r = tf.sqrt(tf.reduce_mean(tf.square(tout_r - true_tout_r)))
        # Match DL_main_11.py: prioritize power and down-weight outlet temperature.
        loss = loss_total + loss_f + loss_r + 0.1 * loss_tout_f + 0.1 * loss_tout_r
        return loss, {
            "loss": loss,
            "loss_v": loss_v,
            "loss_p_total": loss_total,
            "loss_p_f": loss_f,
            "loss_p_r": loss_r,
            "loss_tout_f": loss_tout_f,
            "loss_tout_r": loss_tout_r,
        }

    if optimizer is None:
        _, metrics = forward_pass()
        return metrics

    with tf.GradientTape() as tape:
        loss, metrics = forward_pass()
    if not bool(tf.reduce_all(tf.math.is_finite(loss)).numpy()):
        metrics["skipped_update"] = tf.constant(1.0, dtype=tf.float32)
        return metrics
    gradients = tape.gradient(loss, model.trainable_variables)
    finite_gradients = []
    for grad in gradients:
        if grad is not None:
            finite_gradients.append(tf.reduce_all(tf.math.is_finite(grad)))
    if finite_gradients and not bool(tf.reduce_all(finite_gradients).numpy()):
        metrics["skipped_update"] = tf.constant(1.0, dtype=tf.float32)
        return metrics
    gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    metrics["skipped_update"] = tf.constant(0.0, dtype=tf.float32)
    return metrics


def simulate_sequence_np(model, sequence, norm_params, vehicle_params, params_correct_override=None):
    """Simulate a full sequence with the NumPy physical model.

    A non-None ``params_correct_override`` bypasses the neural network and is
    used to compute the physics-only baseline.
    """
    sim_state = initial_sim_state(sequence)
    rows = []
    for t in range(len(sequence) - 1):
        row = sequence[t]
        next_row = sequence[t + 1]
        if params_correct_override is None:
            inputs = [tf.convert_to_tensor(x, dtype=tf.float32) for x in build_model_inputs_np(row, norm_params)]
            params_correct = model(inputs, training=False).numpy().astype(np.float32)
            if not np.all(np.isfinite(params_correct)):
                # Tiny smoke-test samples can produce overly narrow normalization
                # ranges. Fall back to the physics-only parameters on NaN/Inf.
                params_correct = np.array([[1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 0.0]], dtype=np.float32)
        else:
            params_correct = np.asarray(params_correct_override, dtype=np.float32)
        sim_state = powertrain_step_np(sim_state, drivers_from_row(row, next_row), params_correct, vehicle_params)
        rows.append({
            "P_total": 0.001 * sim_state[8],
            "P_f": 0.001 * sim_state[9],
            "P_r": 0.001 * sim_state[10],
            "Tout_front": sim_state[11],
            "Tout_rear": sim_state[12],
            "VehSpeed": sim_state[1],
        })
    return rows


def rmse(pred, true):
    pred = np.asarray(pred, dtype=np.float32)
    true = np.asarray(true, dtype=np.float32)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def metrics_from_prediction(pred_rows, sequence):
    """Compute RMSE metrics for one operating sequence."""
    true = sequence[1:]
    return {
        "P_total_rmse": rmse([r["P_total"] for r in pred_rows], true[:, 16]),
        "P_f_rmse": rmse([r["P_f"] for r in pred_rows], true[:, 10]),
        "P_r_rmse": rmse([r["P_r"] for r in pred_rows], true[:, 15]),
        "Tout_f_rmse": rmse([r["Tout_front"] for r in pred_rows], true[:, 19]),
        "Tout_r_rmse": rmse([r["Tout_rear"] for r in pred_rows], true[:, 21]),
        "V_rmse": rmse([r["VehSpeed"] for r in pred_rows], true[:, 1]),
    }
