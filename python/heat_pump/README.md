# Heat-pump COP model

## Purpose

This module evaluates separate heating and cooling coefficient-of-performance
maps generated from a MATLAB/Simulink vehicle thermal-management reference
model.

Thermal-power sign convention:

- positive: heat delivered to the coolant;
- negative: heat removed from the coolant; and
- zero: compressor off.

Compressor electrical consumption is:

```text
abs(thermal_power) / COP
```

## Inputs

- `data/public_dataset_10k/COP_agent_heating.xlsx`
- `data/public_dataset_10k/COP_agent_cooling.xlsx`

Each workbook contains ambient temperature on the first column, thermal power
on the first row, and COP in the matrix body. Queries are clipped to calibrated
axis limits before bilinear interpolation.

## Run

From the repository root:

```bash
python heat_pump/run_cop.py --ambient -10 --thermal-power 800
python heat_pump/run_cop.py --ambient 35 --thermal-power -5000
```

Override either workbook with `--heating-map` or `--cooling-map`.

The original third-party Simulink model is not included. See `NOTICE.md`.
