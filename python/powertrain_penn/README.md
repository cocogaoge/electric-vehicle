# Powertrain PENN

Powertrain PENN is a physics-enhanced neural-network module for electric-vehicle powertrain modeling. It combines vehicle longitudinal dynamics, motor efficiency maps, resistance modeling, and coolant energy balance with neural-network correction terms.

## Overview

The module supports:

- Training a powertrain PENN/PINN model.
- Evaluating motor efficiency, electrical/mechanical power, power loss, and coolant outlet temperature.
- Providing a lightweight surrogate model for upper-layer thermal-control environments.

Only source code, efficiency maps, file lists, and one default model artifact are committed. Large training samples, historical experiment outputs, loss curves, generated figures, and duplicate checkpoints are excluded.

## Directory Layout

```text
.
├── powertrain.py
├── DL_main_11.py
├── Test_powertrain.py
├── Test_powertrain_all.py
├── read_data.py
├── read_eta_map_rpm.py
├── requirements.txt
├── MAP/
├── NNmodel/
├── Train_data/
└── Train_NN_model/
```

## Requirements

Use the root dependency file when possible:

```bash
cd /path/to/vehicle_power_control
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-python.txt
```

For module-specific dependency references, see `requirements.txt`.

## Key Files

| File | Description |
| --- | --- |
| `powertrain.py` | Core one-step state update with TensorFlow and NumPy implementations |
| `DL_main_11.py` | Retained default PENN training entry point |
| `Test_powertrain.py` | Default model evaluation entry point |
| `Test_powertrain_all.py` | Multi-model comparison script |
| `read_data.py` | Training/validation data loading and windowing utilities |
| `read_eta_map_rpm.py` | Motor efficiency-map reader |
| `MAP/` | Front/rear motor drive and brake efficiency maps |
| `NNmodel/physics_informed_powertrain_model_6.keras` | Retained default model artifact |
| `Train_NN_model/` | Baseline MLP, LSTM, GRU, Transformer, and PINN experiment scripts |
| `Train_data/*.txt` | Train/validation file lists; bulk data must be supplied externally |

## Model Interface

`powertrain.py` provides:

- `powertrain_step`: TensorFlow implementation for training and differentiable computation.
- `powertrain_step_np`: NumPy implementation for quick validation and non-training workflows.

Primary inputs include battery voltage, vehicle speed, road grade, front/rear motor inlet temperatures, coolant flow rate, AGS opening, target speed, brake pressure, motor torque, motor speed, and neural-network correction parameters.

Primary outputs include updated vehicle speed, front/rear motor electrical power, pack power, front/rear motor coolant outlet temperature, motor torque states, and motor speed states.

## Quick Start

Evaluate the retained default model:

```bash
cd python/powertrain_penn
python Test_powertrain.py
```

Train the retained default script:

```bash
python DL_main_11.py
```

Run multi-model comparison after adding additional compatible model artifacts:

```bash
python Test_powertrain_all.py
```

## Data and Model Artifacts

Committed artifacts:

- Motor efficiency maps under `MAP/`.
- File lists under `Train_data/`.
- Default model artifact `NNmodel/physics_informed_powertrain_model_6.keras`.

Excluded artifacts:

- Windowed training data under `Train_data/*_win_*`.
- Test datasets such as `Test_data/` and `Test_data_best_perfomence/`.
- Loss-history files and generated figures.
- Historical `physics_informed_powertrain_model*.keras` checkpoints.
- Early training-script variants `DL_main_1.py` through `DL_main_10.py`.

To reproduce training, restore external datasets and update the paths referenced by `Train_data/*.txt`.

## Known Limitations

- Some research scripts may still assume a specific working directory or use hard-coded paths.
- `Train_NN_model/` is an experiment-script collection and has not yet been converted to a unified command-line interface.
- The module is not yet integrated as a stable package-level API with `rl_and_battery_penn/RL/thermalvehicle.py`.

## Copyright and License

Unless otherwise noted, source code and documentation in this module are Copyright (c) 2026 Xiaomi Corporation and licensed under the MIT License.

Efficiency maps, model artifacts, and data file lists are Copyright (c) 2026 Xiaomi Corporation and licensed under CC BY-NC 4.0 for non-commercial research use.

