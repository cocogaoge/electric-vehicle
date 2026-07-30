"""Data loading and normalization utilities.

CSV/NPZ parsing, signal renaming, missing-value handling, and min/max
statistics are centralized here so training and evaluation use one schema.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import REQUIRED_COLUMNS, RENAME_MAPPING


def load_file_list(list_path: Path, root_dir: Path) -> List[Path]:
    """Resolve non-empty paths listed relative to a caller-provided directory."""
    files: List[Path] = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            rel = line.strip()
            if rel:
                files.append(root_dir / rel)
    return files


def read_powertrain_data(file_path: Path) -> pd.DataFrame:
    """Read one CSV or NPZ sequence into the standardized schema.

    The returned frame contains ``REQUIRED_COLUMNS`` and power in kW.
    """
    file_path = Path(file_path)
    ext = file_path.suffix.lower()

    if ext == ".npz":
        npz = np.load(file_path, allow_pickle=True)
        if "data" in npz.files and "columns" in npz.files:
            df = pd.DataFrame(npz["data"], columns=list(npz["columns"]))
        elif "arr_0" in npz.files and npz["arr_0"].dtype.names is not None:
            df = pd.DataFrame(npz["arr_0"])
        else:
            cols = {}
            for key in npz.files:
                value = npz[key]
                if value.ndim == 1:
                    cols[key] = value
                elif value.ndim == 2 and value.shape[1] == 1:
                    cols[key] = value[:, 0]
            df = pd.DataFrame(cols)
    else:
        df = pd.read_csv(file_path, encoding="utf-8", low_memory=False)

    df.rename(columns=RENAME_MAPPING, inplace=True)
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    df = df.apply(pd.to_numeric, errors="coerce")

    # Preserve the original correction for an occasional -0.1 A standstill signal.
    if {"Cur_Fmotor", "v_tgt"}.issubset(df.columns):
        df.loc[(df["Cur_Fmotor"] == -0.1) & (df["v_tgt"] == 0), "Cur_Fmotor"] = 0.0
    if {"Cur_Rmotor", "v_tgt"}.issubset(df.columns):
        df.loc[(df["Cur_Rmotor"] == -0.1) & (df["v_tgt"] == 0), "Cur_Rmotor"] = 0.0

    if "P_Fmotor" not in df.columns and {"Cur_Fmotor", "U_Fmotor"}.issubset(df.columns):
        df["P_Fmotor"] = 0.001 * df["Cur_Fmotor"] * df["U_Fmotor"]
    if "P_Rmotor" not in df.columns and {"Cur_Rmotor", "U_Rmotor"}.issubset(df.columns):
        df["P_Rmotor"] = 0.001 * df["Cur_Rmotor"] * df["U_Rmotor"]
    if "P_elec_tot" not in df.columns and {"P_Fmotor", "P_Rmotor"}.issubset(df.columns):
        df["P_elec_tot"] = df["P_Fmotor"] + df["P_Rmotor"]

    # Use the front-loop inlet temperature if no independent rear value exists.
    if "Tin_rear" not in df.columns and "Tin_front" in df.columns:
        df["Tin_rear"] = df["Tin_front"]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{file_path.name} is missing required columns: {missing}")

    return df[REQUIRED_COLUMNS].copy()


def prepare_sequence(file_path: Path) -> np.ndarray:
    """Read and clean one operating sequence as a float32 NumPy array."""
    df = read_powertrain_data(file_path)
    df = df.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    if df.isnull().values.any():
        raise ValueError(f"{file_path.name} still contains NaN after filling")
    if len(df) < 2:
        raise ValueError(f"{file_path.name} contains fewer than two samples")
    return df.to_numpy(dtype=np.float32)


def normalize_tensor(inputs, min_vals, max_vals):
    """Apply min-max normalization with TensorFlow operations."""
    import tensorflow as tf

    inputs = tf.cast(inputs, tf.float32)
    min_vals = tf.cast(min_vals, tf.float32)
    max_vals = tf.cast(max_vals, tf.float32)
    return (inputs - min_vals) / tf.maximum(max_vals - min_vals, 1e-8)


def normalize_numpy(inputs, min_vals, max_vals):
    """Apply min-max normalization with NumPy operations."""
    inputs = np.asarray(inputs, dtype=np.float32)
    min_vals = np.asarray(min_vals, dtype=np.float32)
    max_vals = np.asarray(max_vals, dtype=np.float32)
    return (inputs - min_vals) / np.maximum(max_vals - min_vals, 1e-8)


def collect_min_max(files: Sequence[Path]) -> Tuple[np.ndarray, ...]:
    """Collect min/max statistics for the seven model input heads.

    The return order is front, rear, machine, beta, front heat capacity,
    rear heat capacity, and auxiliary power.
    """
    feature_groups = [
        ["v_tgt", "Slope", "SOC", "P_Fmotor", "Trq_Fmotor", "Spd_Fmotor"],
        ["v_tgt", "Slope", "SOC", "P_Rmotor", "Trq_Rmotor", "Spd_Rmotor"],
        ["v_tgt", "Slope", "SOC", "Trq_Fmotor", "Spd_Fmotor", "Trq_Rmotor", "Spd_Rmotor"],
        ["v_tgt", "SOC", "ags_open", "Tin_front", "Tout_front", "Tin_rear", "Tout_rear"],
        ["v_tgt", "Slope", "Tin_front", "Tout_front", "T_Fmotor", "mdot_front"],
        ["v_tgt", "Slope", "Tin_rear", "Tout_rear", "T_Rmotor", "mdot_rear"],
        ["v_tgt", "Ubat", "Slope", "SOC", "ags_open", "P_elec_tot", "P_Fmotor", "P_Rmotor"],
    ]

    mins = [None for _ in feature_groups]
    maxs = [None for _ in feature_groups]

    valid_count = 0
    for file_path in files:
        try:
            df = read_powertrain_data(file_path).replace([np.inf, -np.inf], np.nan).ffill().bfill()
        except Exception as exc:
            print(f"[minmax] skipping {file_path.name}: {exc}")
            continue
        if df.isnull().values.any():
            print(f"[minmax] skipping {file_path.name}: NaN remains after filling")
            continue
        valid_count += 1
        for i, cols in enumerate(feature_groups):
            cur_min = df[cols].min(axis=0).to_numpy(np.float32)
            cur_max = df[cols].max(axis=0).to_numpy(np.float32)
            mins[i] = cur_min if mins[i] is None else np.minimum(mins[i], cur_min)
            maxs[i] = cur_max if maxs[i] is None else np.maximum(maxs[i], cur_max)

    if valid_count == 0:
        raise RuntimeError("No valid training sequence is available for min/max statistics")

    out = []
    for mn, mx in zip(mins, maxs):
        out.extend([mn.astype(np.float32), mx.astype(np.float32)])
    return tuple(out)


def save_norm_params(path: Path, norm_params: Tuple[np.ndarray, ...]) -> None:
    """Save normalization parameters."""
    keys = [
        "F_min", "F_max",
        "R_min", "R_max",
        "Machine_min", "Machine_max",
        "beta_min", "beta_max",
        "CpF_min", "CpF_max",
        "CpR_min", "CpR_max",
        "Aux_min", "Aux_max",
    ]
    np.savez(path, **{k: v for k, v in zip(keys, norm_params)})


def load_norm_params(path: Path) -> Tuple[np.ndarray, ...]:
    """Load normalization parameters in ``collect_min_max`` order."""
    keys = [
        "F_min", "F_max",
        "R_min", "R_max",
        "Machine_min", "Machine_max",
        "beta_min", "beta_max",
        "CpF_min", "CpF_max",
        "CpR_min", "CpR_max",
        "Aux_min", "Aux_max",
    ]
    data = np.load(path, allow_pickle=True)
    return tuple(data[k].astype(np.float32) for k in keys)
