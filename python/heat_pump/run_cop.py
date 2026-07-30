"""Command-line interface for the table-based heat-pump model."""

from __future__ import annotations

import argparse
from pathlib import Path

from cop_model import HeatPumpCopMaps


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DATA_DIR = REPOSITORY_ROOT / "data" / "public_dataset_10k"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the heat-pump COP table")
    parser.add_argument(
        "--heating-map",
        type=Path,
        default=PUBLIC_DATA_DIR / "COP_agent_heating.xlsx",
        help="heating COP table in CSV or Excel wide-matrix format",
    )
    parser.add_argument(
        "--cooling-map",
        type=Path,
        default=PUBLIC_DATA_DIR / "COP_agent_cooling.xlsx",
        help="cooling COP table in CSV or Excel wide-matrix format",
    )
    parser.add_argument("--ambient", type=float, required=True, help="ambient temperature, degC")
    parser.add_argument(
        "--thermal-power",
        type=float,
        required=True,
        help="signed thermal power, W; positive heating and negative cooling",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    maps = HeatPumpCopMaps.from_files(args.heating_map, args.cooling_map)
    result = maps.evaluate(args.ambient, args.thermal_power)
    print(f"ambient_degC={result.ambient_deg_c:.3f}")
    print(f"thermal_power_W={result.thermal_power_w:.3f}")
    print(f"COP={result.cop:.6f}")
    print(f"electrical_power_W={result.electrical_power_w:.3f}")


if __name__ == "__main__":
    main()
