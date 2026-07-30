# Notices and provenance

## Public vehicle data

The battery and powertrain CSVs are sampled continuous time-series segments
derived from vehicle measurements. Direct vehicle identifiers and selected
configuration fields were removed before release. Dates and timestamps were
transformed to relative or anonymized forms. See `data/README.md`.

## Heat-pump COP maps

`data/public_dataset_10k/COP_agent_heating.xlsx` and
`data/public_dataset_10k/COP_agent_cooling.xlsx` are result maps generated
from a MATLAB/Simulink electric-vehicle thermal-management reference model.

The underlying MATLAB/Simulink source model is intentionally not included.
MATLAB, Simulink, Simscape, and Simscape Fluids are MathWorks products and
remain subject to MathWorks license terms. This repository does not grant a
license to any excluded MathWorks-origin model or asset.

## Motor maps and drive cycle

The four maps below `data/model_inputs/powertrain_motor_maps/` are copied
byte-for-byte from the `powertrain_model` source project.

`data/model_inputs/reinforcement_learning/CLTC_WLTC.csv` and the four adjacent
motor maps are copied byte-for-byte from the `rl_and_battery_penn` source
project. The source projects contain different rear-motor braking maps, so both
module-specific versions are retained.

These files are not generated from `public_dataset_10k`. See
`data/model_inputs/README.md` for checksums and format notes.
