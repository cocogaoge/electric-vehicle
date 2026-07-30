# Vehicle Power Control

[中文版本](README_zh-CN.md)

Vehicle Power Control is a research codebase for electric-vehicle thermal management, powertrain physics-enhanced neural networks (PENN), battery PENN models, and reinforcement-learning-based thermal/energy control.

The repository consolidates three internal prototypes into a cleaner open-source structure. It keeps source code, required maps/configuration files, compact validation assets, and selected default model artifacts. Large training datasets, generated logs, historical experiment outputs, and obsolete checkpoints are intentionally excluded from Git.

## Project Status

This repository is intended for research, reproducibility, and secondary development. It is not production vehicle-control software.

Current engineering status:

- MATLAB/Simulink thermal-management models are provided as high-fidelity reference models.
- Python PENN modules provide fast surrogate modeling for powertrain and battery behavior.
- The RL environment provides a TD3-based experimental control loop for vehicle thermal and energy management.
- Several scripts still originate from research workflows and may require path/configuration cleanup before large-scale training.

## Features

- High-fidelity vehicle thermal-management models for cooling and heating scenarios.
- Powertrain PENN model with physical constraints, motor efficiency maps, loss estimation, and coolant outlet temperature prediction.
- Battery PENN model based on ECM and thermal dynamics.
- Gymnasium-compatible thermal-control environment for TD3 training.
- Rule-based baseline controller for comparison.
- Clear code/data/model artifact retention policy for open-source release.

## Repository Layout

```text
.
├── LICENSE
├── DATA_LICENSE.md
├── README.md
├── requirements-python.txt
├── matlab/
│   └── vehicle_thermal_management/
│       ├── README.md
│       ├── *.slx
│       ├── *.m
│       └── results/
└── python/
    ├── powertrain_penn/
    │   ├── README.md
    │   ├── powertrain.py
    │   ├── DL_main_11.py
    │   ├── MAP/
    │   └── NNmodel/
    └── rl_and_battery_penn/
        ├── README.md
        ├── tf_battery.py
        ├── train_build_nn.py
        └── RL/
```

Module-level documentation:

- `matlab/vehicle_thermal_management/README.md`
- `python/powertrain_penn/README.md`
- `python/rl_and_battery_penn/README.md`

## Source Components

| Module | Path | Description |
| --- | --- | --- |
| Vehicle thermal management | `matlab/vehicle_thermal_management` | MATLAB/Simulink cooling and heating models, parameter scripts, scenario data, and validation summary |
| Powertrain PENN | `python/powertrain_penn` | Physics-enhanced powertrain neural network for motor efficiency, power, loss, and coolant outlet temperature prediction |
| Battery PENN and RL control | `python/rl_and_battery_penn` | Battery PENN models, vehicle thermal-control Gym environment, TD3 training scripts, and rule-based baseline |

## Architecture

```text
Driving cycle / ambient conditions / actuator commands
        │
        ├── MATLAB/Simulink thermal reference models
        │     ├── Cooling model
        │     ├── Heating model
        │     └── Compressor, heat exchanger, cabin, chiller, and battery thermal outputs
        │
        └── Python surrogate models and control environment
              ├── powertrain_penn
              │     ├── Motor efficiency correction
              │     ├── Electrical/mechanical power and losses
              │     ├── AGS-to-Cd impact
              │     └── Motor coolant outlet temperature
              │
              └── rl_and_battery_penn
                    ├── Battery ECM and thermal PENN
                    ├── Vehicle longitudinal and motor thermal model
                    ├── Heat pump, PTC, and coolant-loop network
                    └── TD3 agent for thermal and energy control
```

## Requirements

### MATLAB

- MATLAB R2024b Update 6 or compatible version
- Simulink
- Simscape
- Simscape Fluids

### Python

Python 3.9 or 3.10 is recommended because TensorFlow version compatibility is relatively strict.

Install dependencies from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-python.txt
```

## Quick Start

### Validate Simulink Models

```matlab
cd matlab/vehicle_thermal_management
evtm_setup
verify_models(1)
```

Run short simulations:

```matlab
outCooling = run_cooling(10);
outHeating = run_heating(10);
```

### Run Powertrain PENN Evaluation

```bash
cd python/powertrain_penn
python Test_powertrain.py
```

Train the retained default training script:

```bash
python DL_main_11.py
```

### Run Battery PENN Training or Evaluation

```bash
cd python/rl_and_battery_penn
python train_build_nn.py
python test2.py
```

### Run TD3 Thermal-Control Training

```bash
cd python/rl_and_battery_penn/RL
python train.py
```

For local smoke tests, reduce `n_envs`, `total_timesteps`, and switch the device from CUDA to CPU if no GPU is available.

## Data and Model Artifacts

This repository keeps only compact and necessary artifacts:

- Motor efficiency maps: `python/**/MAP/*.csv` and `python/rl_and_battery_penn/RL/*motor_*eff.csv`
- Driving-cycle and COP tables: `python/rl_and_battery_penn/RL/CLTC_WLTC.csv`, `COP*.xlsx`
- Selected default model artifacts:
  - `python/powertrain_penn/NNmodel/physics_informed_powertrain_model_6.keras`
  - `python/rl_and_battery_penn/all_physics_informed_battery_model_sequential12.keras`
- MATLAB validation workbook: `matlab/vehicle_thermal_management/results/热管理模型验证_中文表头.xlsx`

The following artifacts are intentionally excluded:

- Large training/test datasets such as `Train_data/*_win_*`, `Test_data/`, and `taotrain/`
- Training logs, TensorBoard runs, replay buffers, generated figures, and evaluation spreadsheets
- Historical or duplicate model checkpoints
- MATLAB generated caches such as `slprj/`, `.slxc`, and autosave files

## Reproducibility Notes

- Some historical scripts may still contain hard-coded paths or assumptions about the current working directory.
- Training scripts may require external datasets that are not included in Git.
- RL training defaults were designed for high-parallelism experiments and should be reduced for local validation.
- MATLAB model use requires a valid MathWorks license for the required products.

## Roadmap

Planned cleanup for a production-quality open-source research project:

- Introduce a unified Python package layout.
- Move training/evaluation settings to YAML or JSON configuration files.
- Add smoke tests for PENN inference and RL environment reset/step behavior.
- Replace hard-coded paths with explicit CLI arguments.
- Add dataset download/checksum scripts when public datasets are available.
- Provide benchmark scripts and documented expected metrics.

## Contributing

Contributions are welcome through issues and merge requests. Please keep changes scoped and include:

- A clear description of the problem and solution.
- Reproducible commands for training, evaluation, or validation.
- Updated documentation when public APIs, data paths, or artifact policies change.

Generated datasets, training logs, checkpoints, and local experiment outputs should not be committed.

## Copyright and License

Unless otherwise noted:

- Software source code is Copyright (c) 2026 Xiaomi Corporation and licensed under the MIT License. See `LICENSE`.
- Data files, model weights, maps, and validation workbooks are Copyright (c) 2026 Xiaomi Corporation and released for non-commercial research use under Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). See `DATA_LICENSE.md`.
- MathWorks-origin or MathWorks-derived Simulink assets retain their original third-party licensing constraints and are not relicensed by this repository. See `matlab/vehicle_thermal_management/NOTICE.md`.

The license summary above is provided for convenience. The actual license files and third-party notices control.

## Citation

If this repository is used in academic or technical work, please cite it as:

```text
Xiaomi Corporation. Vehicle Power Control: Vehicle Thermal Management,
Powertrain/Battery PENN Models, and RL Thermal Control. 2026.
```
