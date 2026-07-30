"""Validate bundled public data, original model inputs, and lightweight paths."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

BATTERY_COLUMNS = [
    "ts",
    "SubCANR_HvBattActCur",
    "TmRteIn_HvBattActPackU",
    "sTmSigIn_Te_HvBattCellTMax",
    "sTmSigIn_Te_HvBattCellTMin",
    "TmRteOut_HvBattInletCooltT",
    "TmRteOut_HvBattOutletCooltT",
    "hvbattcellmaxsoc",
    "hvbattcellminsoc",
    "Pump_Heat_ActFlow",
    "COMM_VehicleSpd",
    "TmRteOut_AmbTEstimd",
    "start_ts",
    "end_ts",
    "date",
]

POWERTRAIN_COLUMNS = [
    "ts",
    "date",
    "vehspd",
    "BrkSysAxRoadSlope",
    "prsntloaddata",
    "HvBattActBusU",
    "HvBattActCur",
    "BattSocRaw",
    "FrntMotActSpd",
    "FrntMotActTq",
    "FrntMotActCur",
    "FrntMotActU",
    "ReMotActSpd",
    "ReMotActTq",
    "ReMotActCur",
    "ReMotActU",
    "AgsaActPosn",
    "HvBattInletCooltT",
    "FrntMotCooltT",
    "ReMotCooltT",
    "ReMotMotT",
    "FrntMotCooltCircFlowEstimd",
    "ReMotCooltCircFlowEstimd",
    "hvbattoutletcooltt",
    "bcpmstcylp",
    "mstcylpcmp",
    "vcudrvmodrgnlvlsts",
    "yawrate",
    "pinionsteeragl",
    "vculgtslopfordisp",
    "row_num",
    "ReMotTCoolWtr",
    "FrntMotTCoolWtr",
    "FrntMotMotT",
    "FrntMotTCoolOil",
]

EXPECTED_ROWS = {
    ("battery", "train"): 1936,
    ("battery", "val"): 3607,
    ("battery", "test"): 1985,
    ("powertrain", "train"): 2300,
    ("powertrain", "val"): 949,
    ("powertrain", "test"): 1000,
}

EXPECTED_MODEL_INPUT_SHA256 = {
    "powertrain_motor_maps/Fmotor_Drveff.csv": "5427cb52d8f5b69374fc3aa538e7140247ce429160c9a30cb142b93fabc9a2e6",
    "powertrain_motor_maps/Fmotor_Brkeff.csv": "7a66937a26b7f0901b5a2e5a5720faf183869fb948deca3adc91948a95cd9236",
    "powertrain_motor_maps/Rmotor_Drveff.csv": "7b6d969cf13209aeee2d3ba805947c78060e926b1cf7abd72fbc992f54785370",
    "powertrain_motor_maps/Rmotor_Brkeff.csv": "246160c83b292d633e0d7d59759dc0e71a30f3ab798ac726a9a2dee60c26dc69",
    "reinforcement_learning/CLTC_WLTC.csv": "5143879634cf42f917e32b9b48eb8f1721041c0756d3929273afae89b1d420e5",
    "reinforcement_learning/Fmotor_Drveff.csv": "5427cb52d8f5b69374fc3aa538e7140247ce429160c9a30cb142b93fabc9a2e6",
    "reinforcement_learning/Fmotor_Brkeff.csv": "7a66937a26b7f0901b5a2e5a5720faf183869fb948deca3adc91948a95cd9236",
    "reinforcement_learning/Rmotor_Drveff.csv": "7b6d969cf13209aeee2d3ba805947c78060e926b1cf7abd72fbc992f54785370",
    "reinforcement_learning/Rmotor_Brkeff.csv": "71d6c845b64fab16fa6be0cc53ba066dbac6da428c743478a3aa0c1fb2b57fdf",
}

ALLOWED_MISSING_COLUMNS = {
    "battery": {
        "TmRteOut_HvBattInletCooltT",
        "TmRteOut_HvBattOutletCooltT",
        "Pump_Heat_ActFlow",
    },
    "powertrain": set(),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the repository data and core models")
    parser.add_argument(
        "--skip-model-input-checks",
        action="store_true",
        help="validate the public dataset without the motor maps and drive cycle",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_csv_splits(public_root: Path) -> None:
    schemas = {"battery": BATTERY_COLUMNS, "powertrain": POWERTRAIN_COLUMNS}
    for domain, expected_columns in schemas.items():
        for split in ("train", "val", "test"):
            files = sorted((public_root / domain / split).glob("*.csv"))
            if not files:
                raise FileNotFoundError(f"No {domain}/{split} CSV files found")
            row_count = 0
            for path in files:
                frame = pd.read_csv(path, encoding="utf-8-sig")
                if frame.columns.tolist() != expected_columns:
                    raise ValueError(f"Unexpected schema in {path}")
                numeric = frame.apply(pd.to_numeric, errors="coerce")
                values = numeric.to_numpy(float)
                if np.isinf(values).any():
                    raise ValueError(f"Infinite value in {path}")
                missing_columns = set(numeric.columns[numeric.isna().any()])
                unexpected_missing = missing_columns - ALLOWED_MISSING_COLUMNS[domain]
                if unexpected_missing:
                    raise ValueError(
                        f"Unexpected missing values in {path}: {sorted(unexpected_missing)}"
                    )
                row_count += len(frame)
            expected = EXPECTED_ROWS[(domain, split)]
            if row_count != expected:
                raise ValueError(
                    f"Unexpected row count for {domain}/{split}: {row_count} != {expected}"
                )
            print(f"[ok] {domain}/{split}: {len(files)} files, {row_count} rows")


def validate_cop(public_root: Path) -> None:
    from heat_pump import HeatPumpCopMaps

    maps = HeatPumpCopMaps.from_files(
        public_root / "COP_agent_heating.xlsx",
        public_root / "COP_agent_cooling.xlsx",
    )
    heating = maps.evaluate(-10.0, 800.0)
    cooling = maps.evaluate(35.0, -5000.0)
    for result in (heating, cooling):
        if not (np.isfinite(result.cop) and result.cop > 0.0):
            raise ValueError("Invalid COP lookup result")
        if not (np.isfinite(result.electrical_power_w) and result.electrical_power_w > 0.0):
            raise ValueError("Invalid compressor-power result")
    print(f"[ok] COP maps: heating={heating.cop:.4f}, cooling={cooling.cop:.4f}")


def validate_model_inputs(model_input_root: Path) -> None:
    from reinforcement_learning.components import DriveCycle, EfficiencyMap

    cycle = DriveCycle.from_csv(
        model_input_root / "reinforcement_learning" / "CLTC_WLTC.csv"
    )
    if cycle.end_time_s <= 0.0:
        raise ValueError("The original RL drive cycle has no positive duration")

    for relative_path, expected_hash in EXPECTED_MODEL_INPUT_SHA256.items():
        path = model_input_root / relative_path
        if not path.exists():
            raise FileNotFoundError(f"Required original model input is missing: {path}")
        if sha256(path) != expected_hash:
            raise ValueError(f"Original model-input checksum mismatch: {path}")
        if path.name != "CLTC_WLTC.csv":
            efficiency_map = EfficiencyMap.from_csv(path)
            probe = efficiency_map.lookup(
                float(np.median(efficiency_map.torque_nm)),
                float(np.median(efficiency_map.speed_rpm)),
            )
            if not 0.0 < probe < 1.0:
                raise ValueError(f"Invalid efficiency value in {path}: {probe}")
    print(
        "[ok] original model inputs: "
        f"{len(EXPECTED_MODEL_INPUT_SHA256) - 1} maps, "
        f"drive-cycle duration={cycle.end_time_s:.0f} s"
    )


def validate_model_loaders(public_root: Path) -> None:
    from battery_penn.src.data_io import read_battery_csv
    from powertrain_penn.src.data_io import read_powertrain_data

    battery_path = next((public_root / "battery" / "train").glob("*.csv"))
    powertrain_path = next((public_root / "powertrain" / "train").glob("*.csv"))
    battery = read_battery_csv(battery_path)
    powertrain = read_powertrain_data(powertrain_path)
    if battery.shape[1] != 9 or powertrain.shape[1] != 29:
        raise ValueError("A model loader returned an unexpected feature count")
    print(f"[ok] model loaders: battery={battery.shape}, powertrain={powertrain.shape}")


def main() -> None:
    args = parse_args()
    public_root = REPOSITORY_ROOT / "data" / "public_dataset_10k"
    validate_csv_splits(public_root)
    validate_cop(public_root)
    validate_model_loaders(public_root)
    if not args.skip_model_input_checks:
        validate_model_inputs(REPOSITORY_ROOT / "data" / "model_inputs")
    print("Repository validation passed.")


if __name__ == "__main__":
    main()
