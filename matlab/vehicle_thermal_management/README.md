# Vehicle Thermal Management Simulink Models

This module contains MATLAB/Simulink reference models for electric-vehicle thermal management. The models are intended to support high-fidelity cooling/heating simulation, Python surrogate-model validation, and thermal-control research.

## Overview

The module provides two system-level thermal-management models:

- `ElectricVehicleThermalManagement_XM_cooling.slx`: cooling scenario model.
- `ElectricVehicleThermalManagement_XM_heating.slx`: heating scenario model.

The models cover compressor behavior, heat exchangers, chiller, cabin thermal load, battery thermal management, and vehicle-speed scenario inputs.

## Directory Layout

```text
.
├── ElectricVehicleThermalManagement_XM_cooling.slx
├── ElectricVehicleThermalManagement_XM_heating.slx
├── ElectricVehicleThermalManagementParameters.m
├── ElectricVehicleThermalManagementScenario.m
├── ElectricVehicleThermalManagementVehicleSpeed.mat
├── evtm_setup.m
├── run_cooling.m
├── run_heating.m
├── verify_models.m
├── DATA_AND_RESULTS.md
├── VALIDATION.md
├── NOTICE.md
└── results/
```

## Requirements

- MATLAB R2024b Update 6 or compatible version
- Simulink
- Simscape
- Simscape Fluids

Using the Simulink models requires valid licenses for the required MathWorks products.

## Key Files

| File | Description |
| --- | --- |
| `evtm_setup.m` | Checks dependencies, validates required files, and configures the MATLAB path |
| `run_cooling.m` | Recommended cooling-model simulation entry point |
| `run_heating.m` | Recommended heating-model simulation entry point |
| `verify_models.m` | Short smoke-test validation for both models |
| `ElectricVehicleThermalManagementParameters.m` | Shared component parameters and initial conditions |
| `ElectricVehicleThermalManagementScenario.m` | Optional scenario switcher that may overwrite model scenario settings |
| `ElectricVehicleThermalManagementVehicleSpeed.mat` | Signal Editor vehicle-speed scenario data |
| `DATA_AND_RESULTS.md` | Data lineage, field definitions, and output description |
| `VALIDATION.md` | Validation records and known warnings |
| `results/热管理模型验证_中文表头.xlsx` | Experiment/simulation comparison data and heating COP summary |

## Quick Start

Open MATLAB, switch to this directory, and run:

```matlab
evtm_setup
verify_models(1)
```

Run the saved full-duration scenarios:

```matlab
outCooling = run_cooling();
outHeating = run_heating();
```

Run short simulations:

```matlab
outCooling = run_cooling(10);
outHeating = run_heating(10);
```

Open the models:

```matlab
open_system('ElectricVehicleThermalManagement_XM_cooling')
open_system('ElectricVehicleThermalManagement_XM_heating')
```

## Outputs

`run_cooling` and `run_heating` return `Simulink.SimulationOutput` objects. Example inspection:

```matlab
outCooling.who
outCooling.Q_OHX.Time
outCooling.Q_OHX.Data
outHeating.Power_comp.Data
```

To save simulation outputs explicitly:

```matlab
projectDir = evtm_setup();
resultsDir = fullfile(projectDir, 'results');
if ~isfolder(resultsDir), mkdir(resultsDir); end

outCooling = run_cooling();
outHeating = run_heating();
save(fullfile(resultsDir, 'cooling_result.mat'), 'outCooling', '-v7.3');
save(fullfile(resultsDir, 'heating_result.mat'), 'outHeating', '-v7.3');
```

Generated `.mat` simulation outputs are not committed by default.

## Validated Scenarios

- Cooling: ambient temperature 55 degC, AC on, saved stop time 3600 s.
- Heating: ambient temperature -10 degC, AC off, saved stop time 1800 s.
- Both models currently use the `ZeroSpeed` scenario from `ElectricVehicleThermalManagementVehicleSpeed.mat`; the active signal is `speed` in km/h.

## Data and Artifact Policy

Committed artifacts:

- Source Simulink models and MATLAB scripts required for execution.
- Shared vehicle-speed scenario `.mat` file.
- Compact validation workbook under `results/`.
- Documentation and validation notes.

Excluded artifacts:

- `slprj/`, `.slxc`, `.slx.autosave`, and generated code directories.
- Large raw `Simulink.SimulationOutput` `.mat` files.
- Local MATLAB caches and temporary files.

## Known Limitations

- The models may emit unmatched Goto/From tag warnings. Current validation indicates that these warnings do not block short simulation runs.
- Scenario changes through `ElectricVehicleThermalManagementScenario.m` can overwrite saved model scenario settings.
- The models are reference research assets and are not production vehicle-control software.

## Copyright and License

Unless otherwise noted, Xiaomi-authored MATLAB scripts and documentation are Copyright (c) 2026 Xiaomi Corporation and licensed under the MIT License.

Data artifacts in this module are Copyright (c) 2026 Xiaomi Corporation and licensed under CC BY-NC 4.0 for non-commercial research use.

The Simulink models include MathWorks-origin or MathWorks-derived content. Those assets retain their original third-party licensing constraints and are not relicensed by this repository. Use and redistribution require compliance with applicable MathWorks terms. See `NOTICE.md`.

