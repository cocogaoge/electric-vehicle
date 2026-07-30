"""Table-based heat-pump coefficient-of-performance models.

Positive thermal power denotes heating, negative thermal power denotes
cooling, and electrical consumption is always non-negative.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator


@dataclass(frozen=True)
class HeatPumpResult:
    """Result of one COP lookup and electrical-power calculation."""

    ambient_deg_c: float
    thermal_power_w: float
    cop: float
    electrical_power_w: float


class CopMap:
    """Two-dimensional COP map indexed by ambient temperature and heat flow."""

    def __init__(
        self,
        ambient_axis: np.ndarray,
        thermal_power_axis: np.ndarray,
        cop_values: np.ndarray,
        minimum_cop: float = 0.1,
        maximum_cop: float = 50.0,
    ) -> None:
        ambient = np.asarray(ambient_axis, dtype=float)
        thermal = np.asarray(thermal_power_axis, dtype=float)
        values = np.asarray(cop_values, dtype=float)
        if ambient.ndim != 1 or thermal.ndim != 1:
            raise ValueError("COP axes must be one-dimensional")
        if values.shape != (ambient.size, thermal.size):
            raise ValueError(
                f"COP matrix shape {values.shape} does not match "
                f"axes {(ambient.size, thermal.size)}"
            )
        if ambient.size < 2 or thermal.size < 2:
            raise ValueError("Each COP axis requires at least two calibration points")
        if not np.all(np.isfinite(values)):
            raise ValueError("COP matrix contains non-finite values")

        ambient_order = np.argsort(ambient)
        thermal_order = np.argsort(thermal)
        ambient = ambient[ambient_order]
        thermal = thermal[thermal_order]
        values = values[np.ix_(ambient_order, thermal_order)]
        if np.any(np.diff(ambient) <= 0) or np.any(np.diff(thermal) <= 0):
            raise ValueError("COP axes must be strictly increasing and unique")

        self.ambient_axis = ambient
        self.thermal_power_axis = thermal
        self.minimum_cop = float(minimum_cop)
        self.maximum_cop = float(maximum_cop)
        self.cop_values = np.clip(values, self.minimum_cop, self.maximum_cop)
        self._interpolator = RegularGridInterpolator(
            (self.ambient_axis, self.thermal_power_axis),
            self.cop_values,
            bounds_error=False,
            fill_value=None,
        )

    @classmethod
    def from_file(cls, path: str | Path, sheet_name: int | str = 0) -> "CopMap":
        """Load the wide matrix format documented in the repository README.

        Cell A1 contains ``ambient_degC`` (or may be blank), row 1 from column B
        contains signed thermal power in W, column A from row 2 contains ambient
        temperature in degC, and the remaining cells contain COP.
        """
        path = Path(path)
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"COP table is missing or empty: {path}. "
                "Populate it according to the README schema."
            )
        suffix = path.suffix.lower()
        if suffix == ".csv":
            frame = pd.read_csv(path, header=None)
        elif suffix in {".xlsx", ".xls"}:
            frame = pd.read_excel(path, sheet_name=sheet_name, header=None)
        else:
            raise ValueError(f"Unsupported COP table format: {path.suffix}")

        thermal = pd.to_numeric(frame.iloc[0, 1:], errors="coerce").to_numpy(float)
        ambient = pd.to_numeric(frame.iloc[1:, 0], errors="coerce").to_numpy(float)
        values = frame.iloc[1:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        row_mask = np.isfinite(ambient)
        col_mask = np.isfinite(thermal)
        ambient = ambient[row_mask]
        thermal = thermal[col_mask]
        values = values[np.ix_(row_mask, col_mask)]
        return cls(ambient, thermal, values)

    def lookup(self, ambient_deg_c: float, thermal_power_w: float) -> float:
        """Return COP after clipping the query to the calibrated domain."""
        ambient = float(np.clip(ambient_deg_c, self.ambient_axis[0], self.ambient_axis[-1]))
        thermal = float(
            np.clip(thermal_power_w, self.thermal_power_axis[0], self.thermal_power_axis[-1])
        )
        cop = float(self._interpolator([[ambient, thermal]])[0])
        return float(np.clip(cop, self.minimum_cop, self.maximum_cop))

    def evaluate(self, ambient_deg_c: float, thermal_power_w: float) -> HeatPumpResult:
        """Compute COP and non-negative compressor electrical consumption."""
        thermal_power_w = float(thermal_power_w)
        if abs(thermal_power_w) <= 1e-12:
            return HeatPumpResult(float(ambient_deg_c), 0.0, 0.0, 0.0)
        cop = self.lookup(ambient_deg_c, thermal_power_w)
        return HeatPumpResult(
            ambient_deg_c=float(ambient_deg_c),
            thermal_power_w=thermal_power_w,
            cop=cop,
            electrical_power_w=abs(thermal_power_w) / cop,
        )


class HeatPumpCopMaps:
    """Select separate heating and cooling maps from the heat-flow sign."""

    def __init__(self, heating: CopMap, cooling: CopMap) -> None:
        self.heating = heating
        self.cooling = cooling

    @classmethod
    def from_files(
        cls,
        heating_path: str | Path,
        cooling_path: str | Path,
    ) -> "HeatPumpCopMaps":
        """Load the public Simulink-derived heating and cooling workbooks."""
        return cls(
            heating=CopMap.from_file(heating_path),
            cooling=CopMap.from_file(cooling_path),
        )

    def evaluate(self, ambient_deg_c: float, thermal_power_w: float) -> HeatPumpResult:
        """Evaluate the map selected by the signed thermal-power request."""
        thermal_power_w = float(thermal_power_w)
        if abs(thermal_power_w) <= 1e-12:
            return HeatPumpResult(float(ambient_deg_c), 0.0, 0.0, 0.0)
        selected = self.heating if thermal_power_w > 0.0 else self.cooling
        return selected.evaluate(ambient_deg_c, thermal_power_w)
