"""Compare the new model, the existing baseline model, and the pure physics model."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

# Keep the Matplotlib cache in outputs to avoid writing to the user profile.
os.environ.setdefault("MPLCONFIGDIR", str(PACKAGE_ROOT / "outputs" / "matplotlib_cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

from src.config import DEFAULT_BASELINE_MODEL, MAP_DIR, OUTPUT_DIR, TEST_DATA_DIR, default_vehicle_params
from src.data_io import load_norm_params, prepare_sequence
from src.eta_map import load_default_maps
from src.penn_model import load_penn_model
from src.simulation import metrics_from_prediction, simulate_sequence_np


def parse_args():
    parser = argparse.ArgumentParser(description="Compare new/old PENN models and pure physics model")
    parser.add_argument(
        "--new-model",
        type=Path,
        default=OUTPUT_DIR / "models" / "reproduced_penn_best.keras",
        help="newly trained model path",
    )
    parser.add_argument(
        "--norm-params",
        type=Path,
        default=OUTPUT_DIR / "models" / "reproduced_penn_norm_params.npz",
        help="normalization params saved by train_penn.py",
    )
    parser.add_argument("--baseline-model", type=Path, default=DEFAULT_BASELINE_MODEL, help="existing baseline model path")
    parser.add_argument("--test-dir", type=Path, default=TEST_DATA_DIR, help="test data directory")
    parser.add_argument("--max-test-files", type=int, default=None, help="limit test files for quick checks")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "comparison", help="comparison output directory")
    return parser.parse_args()


def plot_case(file_stem, sequence, predictions, save_dir):
    """Plot model outputs for one operating sequence."""
    t = np.arange(len(sequence) - 1)
    true = {
        "P_total": sequence[1:, 16],
        "P_f": sequence[1:, 10],
        "P_r": sequence[1:, 15],
        "Tout_front": sequence[1:, 19],
        "Tout_rear": sequence[1:, 21],
        "VehSpeed": sequence[1:, 1],
    }

    fig, axes = plt.subplots(6, 1, figsize=(12, 14), sharex=True)
    items = [
        ("P_total", "P_total / kW"),
        ("P_f", "Front motor power / kW"),
        ("P_r", "Rear motor power / kW"),
        ("Tout_front", "Front coolant outlet / degC"),
        ("Tout_rear", "Rear coolant outlet / degC"),
        ("VehSpeed", "Vehicle speed / km/h"),
    ]
    for ax, (key, ylabel) in zip(axes, items):
        ax.plot(t, true[key], label="true", linewidth=1.2)
        for model_name, rows in predictions.items():
            ax.plot(t, [r[key] for r in rows], label=model_name, linewidth=1.0, linestyle="--")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("time step")
    fig.suptitle(file_stem)
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / f"{file_stem}_compare.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pic_dir = args.output_dir / "figures"
    pic_dir.mkdir(parents=True, exist_ok=True)

    if not args.new_model.exists():
        raise FileNotFoundError(f"Trained model not found: {args.new_model}\nRun scripts/train_penn.py first")
    if not args.norm_params.exists():
        raise FileNotFoundError(f"Normalization parameters not found: {args.norm_params}\nRun scripts/train_penn.py first")
    maps = load_default_maps(MAP_DIR)
    vehicle_params = default_vehicle_params(*maps)
    norm_params = load_norm_params(args.norm_params)

    print("Loading trained model:", args.new_model)
    new_model = load_penn_model(args.new_model)
    baseline_model = None
    if args.baseline_model.exists():
        print("Loading optional baseline model:", args.baseline_model)
        baseline_model = load_penn_model(args.baseline_model)
    else:
        print("Optional baseline model not found; comparing the new PENN with physics only.")

    test_files = sorted(Path(args.test_dir).glob("*.csv"))
    if args.max_test_files is not None:
        test_files = test_files[: args.max_test_files]
    if not test_files:
        raise RuntimeError(f"No test CSV files found in: {args.test_dir}")

    # Physics-only baseline: unit corrections, beta=0.8, and no auxiliary power.
    physics_params = np.array([[1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 0.0]], dtype=np.float32)

    summary_path = args.output_dir / "summary_rmse.csv"
    fieldnames = [
        "file",
        "model",
        "P_total_rmse",
        "P_f_rmse",
        "P_r_rmse",
        "Tout_f_rmse",
        "Tout_r_rmse",
        "V_rmse",
    ]
    all_rows = []

    for file_path in test_files:
        print("Evaluating:", file_path.name)
        try:
            sequence = prepare_sequence(file_path)
        except Exception as exc:
            print(f"[evaluation skipped] {file_path.name}: {exc}")
            continue

        pred_new = simulate_sequence_np(new_model, sequence, norm_params, vehicle_params)
        pred_phy = simulate_sequence_np(None, sequence, norm_params, vehicle_params, params_correct_override=physics_params)

        predictions = {
            "new_penn": pred_new,
            "physics": pred_phy,
        }
        if baseline_model is not None:
            predictions["old_penn"] = simulate_sequence_np(
                baseline_model, sequence, norm_params, vehicle_params
            )
        for model_name, pred in predictions.items():
            metrics = metrics_from_prediction(pred, sequence)
            all_rows.append({"file": file_path.name, "model": model_name, **metrics})

        plot_case(file_path.stem, sequence, predictions, pic_dir)

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    df = pd.DataFrame(all_rows)
    mean_df = df.groupby("model", as_index=False)[fieldnames[2:]].mean()
    mean_path = args.output_dir / "summary_rmse_mean.csv"
    mean_df.to_csv(mean_path, index=False, encoding="utf-8-sig")

    print("\nComparison complete.")
    print("Per-file RMSE:", summary_path)
    print("Mean RMSE:", mean_path)
    print("Figure directory:", pic_dir)
    print("\nMean RMSE preview:")
    print(mean_df.to_string(index=False))


if __name__ == "__main__":
    main()
