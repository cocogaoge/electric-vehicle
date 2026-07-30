from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from src.battery_constants import get_battery_constants
from src.config import BASELINE_MODEL_PATH, COMPARISON_OUTPUT_DIR, MODEL_OUTPUT_DIR, PARAMETER_COLUMNS, TEST_DATA_DIR, TEST_FINAL_DIR, TEST_FULL_DIR
from src.data_io import list_csv_files, read_sequence_tensor
from src.penn_model import load_battery_penn_model
from src.simulation import evaluate_sequence, mae, rmse


def parse_args():
    parser = argparse.ArgumentParser(description="Compare a trained battery PENN with an optional baseline")
    parser.add_argument("--new-model", type=Path, default=MODEL_OUTPUT_DIR / "reproduced_battery_penn_final.keras", help="trained model path")
    parser.add_argument("--old-model", type=Path, default=BASELINE_MODEL_PATH, help="baseline model path")
    parser.add_argument("--test-set", choices=["final", "full", "legacy"], default="final", help="test data split")
    parser.add_argument("--max-test-files", type=int, default=None, help="limit test CSV files")
    parser.add_argument("--max-steps-per-file", type=int, default=None, help="limit recurrence steps")
    return parser.parse_args()


def _test_dir(args):
    if args.test_set == "final":
        return TEST_FINAL_DIR
    if args.test_set == "full":
        return TEST_FULL_DIR
    return TEST_DATA_DIR


def _plot_one(file_stem, new_result, save_dir, old_result=None):
    time = range(len(new_result["true"]["PackVoltage"]))
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    items = [
        ("PackVoltage", "Battery voltage / V"),
        ("PackT", "Battery temperature / degC"),
        ("PackOutlet", "Outlet coolant temperature / degC"),
    ]
    for ax, (key, ylabel) in zip(axes, items):
        ax.plot(time, new_result["true"][key], label="Measured", color="black", linewidth=1.4)
        if old_result is not None:
            ax.plot(
                time,
                old_result["pred"][key],
                label="Optional baseline model",
                linestyle="--",
                linewidth=1.0,
            )
        ax.plot(time, new_result["pred"][key], label="New trained model", linestyle=":", linewidth=1.2)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(loc="best")
    axes[-1].set_xlabel("Time step / s")
    fig.suptitle(file_stem)
    fig.tight_layout()
    fig.savefig(save_dir / f"{file_stem}_comparison.png", dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    if not args.new_model.exists():
        raise FileNotFoundError(f"Trained model not found: {args.new_model}. Run scripts/train_penn.py first")
    COMPARISON_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_dir = COMPARISON_OUTPUT_DIR / "figures"
    detail_dir = COMPARISON_OUTPUT_DIR / "details"
    figure_dir.mkdir(parents=True, exist_ok=True)
    detail_dir.mkdir(parents=True, exist_ok=True)

    new_model = load_battery_penn_model(args.new_model)
    old_model = None
    if args.old_model.exists():
        old_model = load_battery_penn_model(args.old_model)
    else:
        print("Optional baseline model not found; evaluating the new model only.")
    constants = get_battery_constants()

    test_dir = _test_dir(args)
    test_files = list_csv_files(test_dir, args.max_test_files)
    if not test_files:
        raise FileNotFoundError(f"No test CSV files found in: {test_dir}")

    summary_rows = []
    for file_path in test_files:
        sequence = read_sequence_tensor(file_path)
        new_result = evaluate_sequence(new_model, sequence, constants, max_steps=args.max_steps_per_file)
        old_result = (
            evaluate_sequence(old_model, sequence, constants, max_steps=args.max_steps_per_file)
            if old_model is not None
            else None
        )

        results = [("new_reproduced_model", new_result)]
        if old_result is not None:
            results.insert(0, ("old_final_model", old_result))
        for model_name, result in results:
            summary_rows.append({
                "file": file_path.name,
                "model": model_name,
                "voltage_rmse": rmse(result["pred"]["PackVoltage"], result["true"]["PackVoltage"]),
                "temperature_rmse": rmse(result["pred"]["PackT"], result["true"]["PackT"]),
                "outlet_rmse": rmse(result["pred"]["PackOutlet"], result["true"]["PackOutlet"]),
                "soc_rmse": rmse(result["pred"]["PackSOC"], result["true"]["PackSOC"]),
                "voltage_mae": mae(result["pred"]["PackVoltage"], result["true"]["PackVoltage"]),
                "temperature_mae": mae(result["pred"]["PackT"], result["true"]["PackT"]),
                "outlet_mae": mae(result["pred"]["PackOutlet"], result["true"]["PackOutlet"]),
                "soc_mae": mae(result["pred"]["PackSOC"], result["true"]["PackSOC"]),
            })

        detail = pd.DataFrame({
            "true_voltage": new_result["true"]["PackVoltage"],
            "new_voltage": new_result["pred"]["PackVoltage"],
            "true_temperature": new_result["true"]["PackT"],
            "new_temperature": new_result["pred"]["PackT"],
            "true_outlet": new_result["true"]["PackOutlet"],
            "new_outlet": new_result["pred"]["PackOutlet"],
            "true_soc": new_result["true"]["PackSOC"],
            "new_soc": new_result["pred"]["PackSOC"],
        })
        if old_result is not None:
            detail["old_voltage"] = old_result["pred"]["PackVoltage"]
            detail["old_temperature"] = old_result["pred"]["PackT"]
            detail["old_outlet"] = old_result["pred"]["PackOutlet"]
            detail["old_soc"] = old_result["pred"]["PackSOC"]
        for i, name in enumerate(PARAMETER_COLUMNS):
            detail[f"new_param_{name}"] = new_result["params"][:, i]
            if old_result is not None:
                detail[f"old_param_{name}"] = old_result["params"][:, i]
        detail.to_csv(detail_dir / f"{file_path.stem}_detail.csv", index=False, encoding="utf-8-sig")
        _plot_one(file_path.stem, new_result, figure_dir, old_result=old_result)
        print(f"Evaluated: {file_path.name}")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(COMPARISON_OUTPUT_DIR / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    mean_summary = summary.groupby("model", as_index=False).mean(numeric_only=True)
    mean_summary.to_csv(COMPARISON_OUTPUT_DIR / "summary_metrics_mean.csv", index=False, encoding="utf-8-sig")
    print(f"Comparison complete. Results: {COMPARISON_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
