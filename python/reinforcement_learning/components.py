"""Reduced-order electro-thermal components used by the TD3 environment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator


def _clip(value: float, lower: float, upper: float) -> float:
    return float(np.clip(value, lower, upper))


@dataclass(frozen=True)
class DriveCycle:
    """Time-indexed reference vehicle speed."""

    time_s: np.ndarray
    speed_kmh: np.ndarray

    @classmethod
    def from_csv(cls, path: str | Path) -> "DriveCycle":
        path = Path(path)
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Drive-cycle file is missing or empty: {path}. "
                "Populate it according to the README schema."
            )
        frame = pd.read_csv(path)
        required = {"time_s", "speed_kmh"}
        if required.issubset(frame.columns):
            frame = frame[["time_s", "speed_kmh"]]
        elif {"time", "speed"}.issubset(frame.columns):
            frame = frame[["time", "speed"]].rename(
                columns={"time": "time_s", "speed": "speed_kmh"}
            )
        else:
            # The original CLTC_WLTC.csv has no header. Read its first two
            # columns as time and speed without rewriting the source file.
            frame = pd.read_csv(
                path,
                header=None,
                usecols=[0, 1],
                names=["time_s", "speed_kmh"],
            )
        frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
        frame = frame.sort_values("time_s")
        time = frame["time_s"].to_numpy(float)
        speed = frame["speed_kmh"].to_numpy(float)
        if time.size < 2 or np.any(np.diff(time) <= 0):
            raise ValueError("Drive-cycle time must be strictly increasing")
        return cls(time, speed)

    def target_speed(self, time_s: float) -> float:
        return float(np.interp(time_s, self.time_s, self.speed_kmh))

    @property
    def end_time_s(self) -> float:
        return float(self.time_s[-1])


class EfficiencyMap:
    """Motor efficiency map with torque rows and speed columns."""

    def __init__(self, torque_nm: np.ndarray, speed_rpm: np.ndarray, efficiency: np.ndarray):
        torque = np.asarray(torque_nm, float)
        speed = np.asarray(speed_rpm, float)
        values = np.asarray(efficiency, float)
        if values.shape != (torque.size, speed.size):
            raise ValueError("Efficiency-map matrix does not match its axes")
        torque_order = np.argsort(torque)
        speed_order = np.argsort(speed)
        self.torque_nm = torque[torque_order]
        self.speed_rpm = speed[speed_order]
        self.efficiency_values = np.clip(
            values[np.ix_(torque_order, speed_order)], 0.01, 0.99
        )
        self._interpolator = RegularGridInterpolator(
            (self.torque_nm, self.speed_rpm),
            self.efficiency_values,
            bounds_error=False,
            fill_value=None,
        )

    @classmethod
    def from_csv(cls, path: str | Path) -> "EfficiencyMap":
        """Read the legacy matrix format: row 1 speeds, column A torques."""
        path = Path(path)
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Efficiency map is missing or empty: {path}. "
                "Populate it according to the README schema."
            )
        frame = pd.read_csv(path, header=None)
        speed = pd.to_numeric(frame.iloc[0, 1:], errors="coerce").to_numpy(float)
        torque = pd.to_numeric(frame.iloc[1:, 0], errors="coerce").to_numpy(float)
        values = frame.iloc[1:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if np.nanmax(values) > 1.5:
            values = values / 100.0
        # Original maps leave cells outside the calibrated motor envelope blank.
        # Match the source RL implementation's neutral fallback efficiency.
        values = np.where(np.isfinite(values), values, 0.7)
        return cls(torque, speed, values)

    def lookup(self, torque_nm: float, speed_rpm: float) -> float:
        torque = _clip(torque_nm, self.torque_nm[0], self.torque_nm[-1])
        speed = _clip(speed_rpm, self.speed_rpm[0], self.speed_rpm[-1])
        return _clip(float(self._interpolator([[torque, speed]])[0]), 0.01, 0.99)

    def clamp_torque(self, torque_nm: float) -> float:
        return _clip(torque_nm, self.torque_nm[0], self.torque_nm[-1])


@dataclass(frozen=True)
class MotorMaps:
    traction: EfficiencyMap
    regeneration: EfficiencyMap

    def efficiency(self, torque_nm: float, speed_rpm: float) -> float:
        table = self.traction if torque_nm >= 0.0 else self.regeneration
        return table.lookup(torque_nm, speed_rpm)

    def clamp_torque(self, torque_nm: float) -> float:
        table = self.traction if torque_nm >= 0.0 else self.regeneration
        return table.clamp_torque(torque_nm)


class DualMotorVehicle:
    """Discrete longitudinal model with front and rear efficiency maps."""

    def __init__(
        self,
        front_maps: MotorMaps,
        rear_maps: MotorMaps,
        dt_s: float = 1.0,
        mass_kg: float = 1800.0,
        wheel_radius_m: float = 0.31,
        rolling_resistance: float = 0.012,
        air_density_kgpm3: float = 1.225,
        frontal_area_m2: float = 2.2,
        drag_coefficient: float = 0.29,
        front_ratio: float = 9.9,
        rear_ratio: float = 11.0,
        rotational_mass_factor: float = 0.05,
    ) -> None:
        self.front_maps = front_maps
        self.rear_maps = rear_maps
        self.dt_s = float(dt_s)
        self.mass_kg = float(mass_kg)
        self.wheel_radius_m = float(wheel_radius_m)
        self.rolling_resistance = float(rolling_resistance)
        self.air_density = float(air_density_kgpm3)
        self.frontal_area = float(frontal_area_m2)
        self.drag_coefficient = float(drag_coefficient)
        self.front_ratio = float(front_ratio)
        self.rear_ratio = float(rear_ratio)
        self.rotational_mass_factor = float(rotational_mass_factor)
        self.speed_mps = 0.0

    def reset(self, speed_kmh: float = 0.0) -> None:
        self.speed_mps = max(0.0, float(speed_kmh) / 3.6)

    @staticmethod
    def _electrical_power(mechanical_power_w: float, efficiency: float) -> float:
        if mechanical_power_w >= 0.0:
            return mechanical_power_w / max(efficiency, 1e-4)
        return mechanical_power_w * efficiency

    def step(self, target_speed_kmh: float, front_share: float, speed_gain: float = 800.0) -> dict:
        speed_error_mps = float(target_speed_kmh) / 3.6 - self.speed_mps
        total_wheel_torque = speed_gain * speed_error_mps
        front_share = _clip(front_share, 0.0, 1.0)
        front_torque = self.front_maps.clamp_torque(
            front_share * total_wheel_torque / self.front_ratio
        )
        rear_torque = self.rear_maps.clamp_torque(
            (1.0 - front_share) * total_wheel_torque / self.rear_ratio
        )

        wheel_speed_radps = self.speed_mps / max(self.wheel_radius_m, 1e-6)
        front_rpm = self.front_ratio * wheel_speed_radps * 60.0 / (2.0 * np.pi)
        rear_rpm = self.rear_ratio * wheel_speed_radps * 60.0 / (2.0 * np.pi)
        front_eff = self.front_maps.efficiency(front_torque, front_rpm)
        rear_eff = self.rear_maps.efficiency(rear_torque, rear_rpm)
        front_mech = front_torque * front_rpm * 2.0 * np.pi / 60.0
        rear_mech = rear_torque * rear_rpm * 2.0 * np.pi / 60.0
        front_elec = self._electrical_power(front_mech, front_eff)
        rear_elec = self._electrical_power(rear_mech, rear_eff)

        drive_force = (
            front_torque * self.front_ratio + rear_torque * self.rear_ratio
        ) / self.wheel_radius_m
        rolling = self.mass_kg * 9.81 * self.rolling_resistance
        aerodynamic = (
            0.5
            * self.air_density
            * self.frontal_area
            * self.drag_coefficient
            * self.speed_mps**2
        )
        acceleration = (drive_force - rolling - aerodynamic) / (
            self.mass_kg * (1.0 + self.rotational_mass_factor)
        )
        self.speed_mps = max(0.0, self.speed_mps + acceleration * self.dt_s)
        return {
            "speed_kmh": self.speed_mps * 3.6,
            "front_torque_nm": float(front_torque),
            "rear_torque_nm": float(rear_torque),
            "front_power_w": float(front_elec),
            "rear_power_w": float(rear_elec),
            "front_loss_w": float(max(0.0, front_elec - front_mech)),
            "rear_loss_w": float(max(0.0, rear_elec - rear_mech)),
            "front_share": front_share,
        }


class MotorThermalModel:
    """Two-state motor-metal and coolant thermal model."""

    def __init__(self, dt_s: float = 1.0) -> None:
        self.dt_s = float(dt_s)
        self.motor_capacity_jpk = 300.0 * 450.0
        self.coolant_capacity_jpk = 1.06 * 3600.0
        self.coolant_cp_jpkgk = 3600.0
        self.motor_to_coolant_wpk = 1.0 / 0.05
        self.motor_deg_c = 25.0
        self.coolant_deg_c = 25.0

    def reset(self, motor_deg_c: float, coolant_deg_c: float) -> None:
        self.motor_deg_c = float(motor_deg_c)
        self.coolant_deg_c = float(coolant_deg_c)

    def step(self, loss_w: float, flow_kgps: float, inlet_deg_c: float) -> dict:
        heat_to_coolant = self.motor_to_coolant_wpk * (
            self.motor_deg_c - self.coolant_deg_c
        )
        flow_heat = max(0.0, flow_kgps) * self.coolant_cp_jpkgk * (
            inlet_deg_c - self.coolant_deg_c
        )
        self.motor_deg_c += self.dt_s * (loss_w - heat_to_coolant) / self.motor_capacity_jpk
        self.coolant_deg_c += self.dt_s * (
            heat_to_coolant + flow_heat
        ) / self.coolant_capacity_jpk
        self.motor_deg_c = _clip(self.motor_deg_c, -40.0, 250.0)
        self.coolant_deg_c = _clip(self.coolant_deg_c, -40.0, 120.0)
        return {"motor_deg_c": self.motor_deg_c, "outlet_deg_c": self.coolant_deg_c}


class BatteryPackModel:
    """First-order equivalent-circuit and lumped thermal battery model."""

    def __init__(self, dt_s: float = 1.0, ambient_deg_c: float = 25.0) -> None:
        self.dt_s = float(dt_s)
        self.ambient_deg_c = float(ambient_deg_c)
        self.capacity_ah = 97.5
        self.series_cells = 204
        self.mass_kg = 500.0
        self.specific_heat_jpkgk = 1100.0
        self.coolant_capacity_jpk = 0.002 * 1050.0 * 3400.0
        self.coolant_cp_jpkgk = 3400.0
        self.resistance_kpw = 0.05
        self.soc = 0.6
        self.temperature_deg_c = 25.0
        self.polarization_v = 0.0
        self.coolant_deg_c = 25.0

    def reset(
        self,
        soc: float,
        temperature_deg_c: float,
        coolant_deg_c: float,
        ambient_deg_c: float,
    ) -> None:
        self.soc = _clip(soc, 0.0, 1.0)
        self.temperature_deg_c = float(temperature_deg_c)
        self.polarization_v = 0.0
        self.coolant_deg_c = float(coolant_deg_c)
        self.ambient_deg_c = float(ambient_deg_c)

    def _ocv(self) -> float:
        return self.series_cells * (3.23 + 1.13 * self.soc)

    def voltage(self, current_a: float = 0.0) -> float:
        return self._ocv() + self.polarization_v + float(current_a) * 0.0008 * self.series_cells

    def step(self, current_a: float, inlet_deg_c: float, flow_kgps: float) -> dict:
        current = float(current_a)
        rom = 0.0008 * self.series_cells
        rp = 0.0007 * self.series_cells
        cp = 12000.0 / self.series_cells
        self.soc = _clip(
            self.soc + current * self.dt_s / (3600.0 * self.capacity_ah), 0.0, 1.0
        )
        self.polarization_v += self.dt_s * (
            current / cp - self.polarization_v / (rp * cp)
        )
        terminal_v = self._ocv() + self.polarization_v + current * rom
        irreversible_heat = abs(current * (self._ocv() - terminal_v))
        battery_to_coolant = (
            self.temperature_deg_c - self.coolant_deg_c
        ) / self.resistance_kpw
        ambient_loss = 2.0 * (self.temperature_deg_c - self.ambient_deg_c)
        self.temperature_deg_c += self.dt_s * (
            irreversible_heat - battery_to_coolant - ambient_loss
        ) / (self.mass_kg * self.specific_heat_jpkgk)
        flow_heat = max(0.0, flow_kgps) * self.coolant_cp_jpkgk * (
            inlet_deg_c - self.coolant_deg_c
        )
        self.coolant_deg_c += self.dt_s * (
            flow_heat + battery_to_coolant
        ) / self.coolant_capacity_jpk
        return {
            "voltage_v": float(terminal_v),
            "soc": self.soc,
            "temperature_deg_c": self.temperature_deg_c,
            "outlet_deg_c": self.coolant_deg_c,
        }


class CoolantConditioner:
    """Well-mixed 2 L coolant volume coupled to heat pump and PTC."""

    def __init__(self, cop_map, dt_s: float = 1.0) -> None:
        self.cop_map = cop_map
        self.dt_s = float(dt_s)
        self.cp_jpkgk = 3600.0
        self.capacity_jpk = 2.0e-3 * 1060.0 * self.cp_jpkgk
        self.temperature_deg_c = 25.0

    def reset(self, temperature_deg_c: float) -> None:
        self.temperature_deg_c = float(temperature_deg_c)

    def step(
        self,
        return_deg_c: float,
        flow_kgps: float,
        ambient_deg_c: float,
        heat_pump_thermal_w: float,
        ptc_electrical_w: float,
    ) -> dict:
        hp = self.cop_map.evaluate(ambient_deg_c, heat_pump_thermal_w)
        ptc_w = max(0.0, float(ptc_electrical_w))
        flow_heat = max(0.0, flow_kgps) * self.cp_jpkgk * (
            float(return_deg_c) - self.temperature_deg_c
        )
        self.temperature_deg_c += self.dt_s * (
            flow_heat + float(heat_pump_thermal_w) + ptc_w
        ) / self.capacity_jpk
        self.temperature_deg_c = _clip(self.temperature_deg_c, -40.0, 100.0)
        return {
            "outlet_deg_c": self.temperature_deg_c,
            "heat_pump_electrical_w": hp.electrical_power_w,
            "ptc_electrical_w": ptc_w,
            "cop": hp.cop,
        }


def route_coolant(
    mode: int,
    total_flow_kgps: float,
    battery_outlet_deg_c: float,
    front_outlet_deg_c: float,
    rear_outlet_deg_c: float,
    front_parallel_fraction: float = 0.5,
) -> dict:
    """Return motor inlets, branch flows, and mixed return temperature."""
    total = max(0.0, float(total_flow_kgps))
    fraction = _clip(front_parallel_fraction, 0.0, 1.0)
    if mode == 1:
        front_flow, rear_flow = 0.0, 0.0
        return_temp = battery_outlet_deg_c
    elif mode == 2:
        front_flow, rear_flow = total, 0.0
        return_temp = front_outlet_deg_c
    elif mode == 3:
        front_flow, rear_flow = 0.0, total
        return_temp = rear_outlet_deg_c
    elif mode == 4:
        front_flow, rear_flow = fraction * total, (1.0 - fraction) * total
        return_temp = (
            battery_outlet_deg_c
            if total <= 1e-12
            else (front_flow * front_outlet_deg_c + rear_flow * rear_outlet_deg_c) / total
        )
    else:
        raise ValueError("Coolant mode must be 1, 2, 3, or 4")
    return {
        "battery_flow_kgps": total,
        "front_flow_kgps": front_flow,
        "rear_flow_kgps": rear_flow,
        "front_inlet_deg_c": float(battery_outlet_deg_c),
        "rear_inlet_deg_c": float(battery_outlet_deg_c),
        "return_deg_c": float(return_temp),
    }
