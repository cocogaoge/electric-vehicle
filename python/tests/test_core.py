"""Lightweight tests for public data and non-training model paths."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))


class CoreRepositoryTests(unittest.TestCase):
    def test_battery_loader(self) -> None:
        from battery_penn.src.data_io import read_battery_csv

        path = next(
            (REPOSITORY_ROOT / "data" / "public_dataset_10k" / "battery" / "train").glob(
                "*.csv"
            )
        )
        frame = read_battery_csv(path)
        self.assertEqual(frame.shape, (1936, 9))
        self.assertTrue(np.all(np.isfinite(frame.to_numpy(float))))

    def test_powertrain_loader(self) -> None:
        from powertrain_penn.src.data_io import read_powertrain_data

        path = next(
            (
                REPOSITORY_ROOT
                / "data"
                / "public_dataset_10k"
                / "powertrain"
                / "train"
            ).glob("*.csv")
        )
        frame = read_powertrain_data(path)
        self.assertEqual(frame.shape[1], 29)
        self.assertTrue(np.all(np.isfinite(frame.to_numpy(float))))

    def test_heating_and_cooling_maps(self) -> None:
        from heat_pump import HeatPumpCopMaps

        public_root = REPOSITORY_ROOT / "data" / "public_dataset_10k"
        maps = HeatPumpCopMaps.from_files(
            public_root / "COP_agent_heating.xlsx",
            public_root / "COP_agent_cooling.xlsx",
        )
        heating = maps.evaluate(-10.0, 800.0)
        cooling = maps.evaluate(35.0, -5000.0)
        self.assertGreater(heating.cop, 0.0)
        self.assertGreater(cooling.cop, 0.0)
        self.assertGreater(heating.electrical_power_w, 0.0)
        self.assertGreater(cooling.electrical_power_w, 0.0)

    def test_original_drive_cycle_and_maps(self) -> None:
        from reinforcement_learning.components import DriveCycle, EfficiencyMap

        model_inputs = REPOSITORY_ROOT / "data" / "model_inputs"
        cycle = DriveCycle.from_csv(
            model_inputs / "reinforcement_learning" / "CLTC_WLTC.csv"
        )
        self.assertGreater(cycle.end_time_s, 0.0)
        for folder in ("powertrain_motor_maps", "reinforcement_learning"):
            for path in sorted((model_inputs / folder).glob("*motor_*eff.csv")):
                efficiency_map = EfficiencyMap.from_csv(path)
                probe = efficiency_map.lookup(
                    float(np.median(efficiency_map.torque_nm)),
                    float(np.median(efficiency_map.speed_rpm)),
                )
                self.assertGreater(probe, 0.0)
                self.assertLess(probe, 1.0)


if __name__ == "__main__":
    unittest.main()
