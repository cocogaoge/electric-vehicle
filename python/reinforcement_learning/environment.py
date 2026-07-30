"""Gymnasium environment for coupled drive and thermal-energy management."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from components import (
    BatteryPackModel,
    CoolantConditioner,
    DriveCycle,
    DualMotorVehicle,
    MotorThermalModel,
    route_coolant,
)


class ThermoDriveEnv(gym.Env):
    """TD3 environment with 19 observations and 5 normalized actions.

    Action order is front torque fraction, coolant topology, coolant flow,
    signed heat-pump thermal power, and PTC electrical power. All actions are
    supplied in [-1, 1] and decoded to physical actuator ranges.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        drive_cycle: DriveCycle,
        vehicle: DualMotorVehicle,
        battery: BatteryPackModel,
        front_thermal: MotorThermalModel,
        rear_thermal: MotorThermalModel,
        conditioner: CoolantConditioner,
        ambient_deg_c: float,
        dt_s: float = 1.0,
        energy_weight: float = 0.02,
        mode_switch_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.drive_cycle = drive_cycle
        self.vehicle = vehicle
        self.battery = battery
        self.front_thermal = front_thermal
        self.rear_thermal = rear_thermal
        self.conditioner = conditioner
        self.ambient_deg_c = float(ambient_deg_c)
        self.dt_s = float(dt_s)
        self.energy_weight = float(energy_weight)
        self.mode_switch_weight = float(mode_switch_weight)

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32
        )
        self.time_s = 0.0
        self.mode = 1
        self.flow_kgps = 0.0

    @staticmethod
    def _scale(value: float, lower: float, upper: float) -> float:
        return lower + (float(value) + 1.0) * 0.5 * (upper - lower)

    def _decode_action(self, action: np.ndarray) -> dict:
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        topology_coordinate = self._scale(action[1], 0.0, 4.0)
        mode = 1 + min(3, int(np.floor(topology_coordinate)))
        flow_lpm = self._scale(action[2], 0.0, 12.0)
        return {
            "front_share": self._scale(action[0], 0.0, 1.0),
            "mode": mode,
            "flow_lpm": flow_lpm,
            "flow_kgps": 1060.0 * flow_lpm * 1e-3 / 60.0,
            "heat_pump_thermal_w": self._scale(action[3], -8000.0, 1000.0),
            "ptc_electrical_w": self._scale(action[4], 0.0, 5000.0),
        }

    def _observation(self) -> np.ndarray:
        target_speed = self.drive_cycle.target_speed(self.time_s)
        speed = self.vehicle.speed_mps * 3.6
        return np.asarray(
            [
                speed,
                target_speed,
                target_speed - speed,
                self.battery.soc,
                self.battery.temperature_deg_c,
                self.battery_inlet_deg_c,
                self.battery.coolant_deg_c,
                self.front_thermal.motor_deg_c,
                self.front_inlet_deg_c,
                self.front_thermal.coolant_deg_c,
                self.rear_inlet_deg_c,
                self.rear_thermal.coolant_deg_c,
                self.rear_thermal.motor_deg_c,
                float(self.mode),
                self.flow_lpm,
                self.front_power_w,
                self.rear_power_w,
                self.front_torque_nm,
                self.rear_torque_nm,
            ],
            dtype=np.float32,
        )

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        low_temperature_case = self.ambient_deg_c < 20.0
        if low_temperature_case:
            default_low = min(self.ambient_deg_c, 5.0)
            default_high = max(default_low + 1.0, min(20.0, self.ambient_deg_c + 15.0))
        else:
            default_low, default_high = 35.0, 45.0

        battery_temp = float(options.get("battery_temp_deg_c", rng.uniform(default_low, default_high)))
        coolant_temp = float(options.get("coolant_temp_deg_c", rng.uniform(default_low, default_high)))
        motor_temp = float(options.get("motor_temp_deg_c", rng.uniform(default_low, default_high)))
        soc = float(options.get("soc", rng.uniform(0.6, 0.9)))
        self.time_s = 0.0
        self.mode = 1
        self.previous_mode = 1
        self.flow_lpm = 0.0
        self.flow_kgps = 0.0
        self.vehicle.reset(self.drive_cycle.target_speed(0.0))
        self.battery.reset(soc, battery_temp, coolant_temp, self.ambient_deg_c)
        self.front_thermal.reset(motor_temp, coolant_temp)
        self.rear_thermal.reset(motor_temp, coolant_temp)
        self.conditioner.reset(coolant_temp)
        self.battery_inlet_deg_c = coolant_temp
        self.front_inlet_deg_c = coolant_temp
        self.rear_inlet_deg_c = coolant_temp
        self.front_power_w = 0.0
        self.rear_power_w = 0.0
        self.front_torque_nm = 0.0
        self.rear_torque_nm = 0.0
        self.previous_voltage_v = self.battery.voltage()
        self.episode_energy_j = 0.0
        return self._observation(), {}

    def _temperature_penalty(self) -> float:
        if self.ambient_deg_c < 20.0:
            return max(0.0, 5.0 - self.battery.temperature_deg_c) ** 2
        battery_error = self.battery.temperature_deg_c - 35.0
        motor_overheat = max(0.0, self.front_thermal.motor_deg_c - 80.0) ** 2
        motor_overheat += max(0.0, self.rear_thermal.motor_deg_c - 80.0) ** 2
        return battery_error**2 + motor_overheat

    def step(self, action: np.ndarray):
        decoded = self._decode_action(action)
        self.previous_mode = self.mode
        self.mode = decoded["mode"]
        self.flow_lpm = decoded["flow_lpm"]
        self.flow_kgps = decoded["flow_kgps"]

        target_speed = self.drive_cycle.target_speed(self.time_s)
        drive = self.vehicle.step(target_speed, decoded["front_share"])
        self.front_power_w = drive["front_power_w"]
        self.rear_power_w = drive["rear_power_w"]
        self.front_torque_nm = drive["front_torque_nm"]
        self.rear_torque_nm = drive["rear_torque_nm"]

        route = route_coolant(
            self.mode,
            self.flow_kgps,
            self.battery.coolant_deg_c,
            self.front_thermal.coolant_deg_c,
            self.rear_thermal.coolant_deg_c,
        )
        self.front_inlet_deg_c = route["front_inlet_deg_c"]
        self.rear_inlet_deg_c = route["rear_inlet_deg_c"]
        conditioned = self.conditioner.step(
            route["return_deg_c"],
            route["battery_flow_kgps"],
            self.ambient_deg_c,
            decoded["heat_pump_thermal_w"],
            decoded["ptc_electrical_w"],
        )
        self.battery_inlet_deg_c = conditioned["outlet_deg_c"]

        auxiliary_power_w = (
            conditioned["heat_pump_electrical_w"]
            + conditioned["ptc_electrical_w"]
        )
        total_electrical_power_w = (
            self.front_power_w + self.rear_power_w + auxiliary_power_w
        )
        voltage = max(1.0, self.previous_voltage_v)
        battery_current_a = -total_electrical_power_w / voltage
        battery_result = self.battery.step(
            battery_current_a,
            self.battery_inlet_deg_c,
            route["battery_flow_kgps"],
        )
        self.previous_voltage_v = battery_result["voltage_v"]
        self.front_thermal.step(
            drive["front_loss_w"], route["front_flow_kgps"], self.front_inlet_deg_c
        )
        self.rear_thermal.step(
            drive["rear_loss_w"], route["rear_flow_kgps"], self.rear_inlet_deg_c
        )

        temperature_penalty = self._temperature_penalty()
        energy_penalty = self.energy_weight * max(0.0, total_electrical_power_w) / 1000.0
        switch_penalty = self.mode_switch_weight * float(self.mode != self.previous_mode)
        reward = -(temperature_penalty + energy_penalty + switch_penalty)
        self.episode_energy_j += max(0.0, total_electrical_power_w) * self.dt_s

        self.time_s += self.dt_s
        terminated = self.time_s >= self.drive_cycle.end_time_s
        truncated = False
        info = {
            "time_s": self.time_s,
            "target_speed_kmh": target_speed,
            "vehicle_speed_kmh": drive["speed_kmh"],
            "total_electrical_power_w": total_electrical_power_w,
            "drive_electrical_power_w": self.front_power_w + self.rear_power_w,
            "thermal_management_power_w": auxiliary_power_w,
            "battery_current_a": battery_current_a,
            "battery_voltage_v": self.previous_voltage_v,
            "battery_soc": self.battery.soc,
            "battery_temperature_deg_c": self.battery.temperature_deg_c,
            "front_motor_temperature_deg_c": self.front_thermal.motor_deg_c,
            "rear_motor_temperature_deg_c": self.rear_thermal.motor_deg_c,
            "mode": self.mode,
            "coolant_flow_lpm": self.flow_lpm,
            "cop": conditioned["cop"],
            "episode_energy_kwh": self.episode_energy_j / 3.6e6,
        }
        return self._observation(), float(reward), terminated, truncated, info
