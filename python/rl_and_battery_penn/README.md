# Battery PENN and RL Thermal Control

This module contains battery physics-enhanced neural-network models, a vehicle thermal-management reinforcement-learning environment, TD3 training scripts, and rule-based baselines.

## Overview

The module has two main tracks:

- Battery PENN: differentiable battery modeling based on ECM and thermal dynamics.
- RL thermal control: a Gymnasium-compatible environment for controlling PTC power, heat-pump command, coolant-loop mode, coolant flow, and front/rear torque split.

Only source code, compact maps/tables, and one default battery model artifact are committed. Bulk datasets, TD3 checkpoints, replay buffers, TensorBoard logs, evaluation figures, generated spreadsheets, and duplicate model artifacts are excluded.

## Directory Layout

```text
.
├── battery.py
├── tf_battery.py
├── pytorch_battery.py
├── build_nn4.py
├── train_build_nn.py
├── test.py
├── test2.py
├── test_nn.py
├── read_battery_data.py
├── all_physics_informed_battery_model_sequential12.keras
└── RL/
    ├── env.py
    ├── thermalvehicle.py
    ├── train.py
    ├── test.py
    ├── rule_based.py
    ├── rule_based_test.py
    ├── CLTC_WLTC.csv
    ├── COP*.xlsx
    └── *motor_*eff.csv
```

## Requirements

Install dependencies from the repository root:

```bash
cd /path/to/vehicle_power_control
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-python.txt
```

GPU acceleration is optional. If CUDA is unavailable, update training scripts to use CPU.

## Battery PENN

The battery model follows an ECM plus thermal model structure:

- Electrical states: SOC, OCV, ohmic resistance, polarization voltage.
- Thermal states: cell temperature and coolant inlet/outlet temperature.
- Neural corrections: `Rom`, `Rp`, `Cp`, OCV bias, and heat-transfer parameters.
- Physical constraints: SOC integration, voltage equation, RC polarization, heat generation, heat dissipation, and coolant energy balance.

Default retained model artifact:

```text
all_physics_informed_battery_model_sequential12.keras
```

Train:

```bash
cd python/rl_and_battery_penn
python train_build_nn.py
```

Evaluate:

```bash
python test2.py
```

## RL Thermal Control

The RL environment is implemented in `RL/env.py` as `ThermoDriveEnv`. Vehicle and thermal-system dynamics are implemented in `RL/thermalvehicle.py`.

### Action Space

The action space is five-dimensional:

1. PTC power command.
2. Heat-pump command.
3. Coolant-loop mode, mapped to modes 1 through 4.
4. Total coolant flow rate.
5. Front/rear torque split.

### Observation Space

Observations include speed error, actual/reference speed, SOC, battery temperature, battery inlet/outlet temperature, front/rear motor temperature, coolant-loop mode, coolant flow rate, motor torque, and motor electrical power.

### Reward

The reward function primarily combines:

- Battery temperature tracking penalty.
- Total electrical power penalty.
- Mode-switching penalty.

Train TD3:

```bash
cd python/rl_and_battery_penn/RL
python train.py
```

Evaluate a trained policy:

```bash
python test.py
```

Run the rule-based baseline:

```bash
python rule_based_test.py
```

## Runtime Notes

- `RL/train.py` defaults to high-parallelism training. Reduce `n_envs` and `total_timesteps` for local smoke tests.
- Some research scripts may still contain hard-coded paths or assumptions about the current working directory.
- TD3 training creates `runs_td3/`, which is ignored and should not be committed.
- External datasets are required for full training reproduction.

## Data and Model Artifacts

Committed artifacts:

- `RL/CLTC_WLTC.csv`: driving-cycle data.
- `RL/COP*.xlsx`: heat-pump and COP lookup tables.
- `RL/*motor_*eff.csv`: front/rear motor efficiency maps.
- `all_physics_informed_battery_model_sequential12.keras`: retained default battery model.

Excluded artifacts:

- `taotrain/`: bulk battery train/test samples.
- `RL/runs_td3/`: TD3 checkpoints, replay buffers, TensorBoard logs, metrics, and evaluation logs.
- `results*`, `resultsNNandPENN/`, and `plot_results/`: generated evaluation outputs.
- `expert_*_results*.png`, `xm*_results*.png`, and `test_xm*.xlsx`: generated policy-evaluation artifacts.
- Early model-building scripts and early RL train/env variants replaced by current retained entry points.
- Historical `.keras`, `.pth`, and `.pkl` model artifacts.

## Known Limitations

- The environment and vehicle model are research implementations and are not validated for production vehicle control.
- Default TD3 settings may be too expensive for local machines.
- Battery and powertrain surrogate models are not yet exposed through a unified package API.

## Copyright and License

Unless otherwise noted, source code and documentation in this module are Copyright (c) 2026 Xiaomi Corporation and licensed under the MIT License.

Driving-cycle files, COP tables, motor efficiency maps, and model artifacts are Copyright (c) 2026 Xiaomi Corporation and licensed under CC BY-NC 4.0 for non-commercial research use.

