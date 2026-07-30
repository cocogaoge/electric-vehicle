# Dataset card

## Overview

`public_dataset_10k` version 1.0.0 is a compact public release of anonymized,
continuous electric-vehicle time-series segments. It supports reproducible
examples for the battery and powertrain PENNs in this repository.

The repository also contains two heat-pump COP workbooks and original
module-specific model inputs copied from the source research projects.

## Contents and scale

| Domain | Split | Files | Rows | Columns |
| --- | --- | ---: | ---: | ---: |
| Battery | train | 1 | 1,936 | 15 |
| Battery | val | 1 | 3,607 | 15 |
| Battery | test | 1 | 1,985 | 15 |
| Powertrain | train | 9 | 2,300 | 35 |
| Powertrain | val | 4 | 949 | 35 |
| Powertrain | test | 4 | 1,000 | 35 |
| **Total** |  | **20** | **11,777** |  |

Each CSV is one continuous segment. Files use UTF-8 with a byte-order mark and
comma delimiters. Splits operate at the complete-segment level to avoid
within-segment leakage.

## Directory layout

```text
data/
|-- README.md
|-- public_dataset_10k/
|   |-- VERSION
|   |-- battery/{train,val,test}/*.csv
|   |-- powertrain/{train,val,test}/*.csv
|   |-- COP_agent_heating.xlsx
|   |-- COP_agent_cooling.xlsx
|   `-- reports/
`-- model_inputs/
    |-- powertrain_motor_maps/*.csv
    `-- reinforcement_learning/
        |-- CLTC_WLTC.csv
        `-- *motor_*eff.csv
```

## Battery schema

| Column | Interpretation | Unit |
| --- | --- | --- |
| `ts` | Relative time within the segment | s |
| `SubCANR_HvBattActCur` | Measured high-voltage pack current | A |
| `TmRteIn_HvBattActPackU` | Measured high-voltage pack voltage | V |
| `sTmSigIn_Te_HvBattCellTMax` | Maximum cell temperature | degC |
| `sTmSigIn_Te_HvBattCellTMin` | Minimum cell temperature | degC |
| `TmRteOut_HvBattInletCooltT` | Battery coolant inlet temperature | degC |
| `TmRteOut_HvBattOutletCooltT` | Battery coolant outlet temperature | degC |
| `hvbattcellmaxsoc` | Maximum cell SOC | percent |
| `hvbattcellminsoc` | Minimum cell SOC | percent |
| `Pump_Heat_ActFlow` | Thermal-loop pump flow estimate | L/min |
| `COMM_VehicleSpd` | Vehicle speed | km/h |
| `TmRteOut_AmbTEstimd` | Estimated ambient temperature | degC |
| `start_ts` | Relative segment-start marker | s |
| `end_ts` | Relative segment-end marker | s |
| `date` | Anonymized date-shaped marker; not a real collection date | none |

The coolant inlet, coolant outlet, and pump-flow columns contain limited
missing runs. Battery loaders fill within each segment using forward fill and
then backward fill. They do not interpolate across files or splits.

The battery PENN constructs:

- `PackT` as the mean of maximum and minimum cell temperature;
- `PackSOC` as the mean of maximum and minimum cell SOC; and
- a sign-adjusted current for which positive current denotes charging.

## Powertrain schema

| Column | Interpretation | Unit |
| --- | --- | --- |
| `ts` | Relative time within the segment | s |
| `date` | Anonymized date-shaped marker | none |
| `vehspd` | Vehicle speed | km/h |
| `BrkSysAxRoadSlope` | Brake-system road-slope estimate | percent |
| `prsntloaddata` | Present load signal | source-defined |
| `HvBattActBusU` | High-voltage bus voltage | V |
| `HvBattActCur` | High-voltage battery current | A |
| `BattSocRaw` | Battery SOC | percent |
| `FrntMotActSpd` | Front motor speed | rpm |
| `FrntMotActTq` | Front motor torque | N m |
| `FrntMotActCur` | Front motor current | A |
| `FrntMotActU` | Front motor voltage | V |
| `ReMotActSpd` | Rear motor speed | rpm |
| `ReMotActTq` | Rear motor torque | N m |
| `ReMotActCur` | Rear motor current | A |
| `ReMotActU` | Rear motor voltage | V |
| `AgsaActPosn` | Active grille shutter position | percent or source-defined |
| `HvBattInletCooltT` | Battery coolant inlet temperature | degC |
| `FrntMotCooltT` | Front motor coolant temperature | degC |
| `ReMotCooltT` | Rear motor coolant temperature | degC |
| `ReMotMotT` | Rear motor temperature | degC |
| `FrntMotCooltCircFlowEstimd` | Front motor coolant-flow estimate | L/min |
| `ReMotCooltCircFlowEstimd` | Rear motor coolant-flow estimate | L/min |
| `hvbattoutletcooltt` | Battery coolant outlet temperature | degC |
| `bcpmstcylp` | Brake master-cylinder pressure | source-defined pressure |
| `mstcylpcmp` | Master-cylinder comparison/compensation signal | source-defined |
| `vcudrvmodrgnlvlsts` | VCU drive/regeneration level state | enumeration |
| `yawrate` | Vehicle yaw rate | source-defined angular rate |
| `pinionsteeragl` | Pinion steering angle | deg |
| `vculgtslopfordisp` | VCU longitudinal slope signal | percent |
| `row_num` | Original row reference | none |
| `ReMotTCoolWtr` | Rear motor cooling-water temperature | degC |
| `FrntMotTCoolWtr` | Front motor cooling-water temperature | degC |
| `FrntMotMotT` | Front motor temperature | degC |
| `FrntMotTCoolOil` | Front motor cooling-oil temperature | degC |

Some units are interpretations based on signal names and data distributions.
They must be checked against the originating signal catalog before
safety-critical or production use.

## COP maps

Both workbooks use a wide matrix:

- row 1, columns B onward: signed thermal power in W;
- column A, row 2 onward: ambient temperature in degC; and
- remaining cells: dimensionless COP.

`COP_agent_heating.xlsx` covers positive heat flow and
`COP_agent_cooling.xlsx` covers negative heat flow. Queries outside a map are
clipped to its calibrated axes.

## Original model inputs

`model_inputs/powertrain_motor_maps/` contains the four efficiency maps used by
the powertrain model and copied byte-for-byte from `powertrain_model`.

`model_inputs/reinforcement_learning/` contains the original headerless
`CLTC_WLTC.csv` drive cycle and four efficiency maps copied byte-for-byte from
`rl_and_battery_penn`.

The front traction, front braking, and rear traction maps are identical across
the two source projects. The rear braking maps differ, so separate
module-specific copies are retained. This repository does not estimate,
interpolate, smooth, or regenerate these source files. See
`model_inputs/README.md` for checksums.

## Privacy and anonymization

Vehicle identifiers, VIN/VID fields, selected configuration fields, project
identifiers, platform identifiers, and similar sensitive text fields were
removed or replaced before release. Time is relative within a segment. The
`date` field is anonymized and must not be used to infer real collection dates
or cross-file chronology.

## Quality evidence

`public_dataset_10k/reports/` contains:

- a public file manifest;
- split and row-count summaries;
- per-column and aggregate statistical consistency results;
- public-only validation pair lists;
- model-effect comparison summaries; and
- the anonymization/generation configuration.

Run `python scripts/validate_repository.py` from the repository root to verify
the checked-in release.

## Limitations

- The release is small and has limited operating-condition diversity.
- Battery splits contain one file each.
- Some source signal units require domain-owner confirmation.
- Anonymized dates cannot support calendar-based analyses.
- Source motor-map and drive-cycle applicability has not been independently
  validated by this repository.

## License and citation

Data artifacts are licensed under CC BY-NC 4.0. See `DATA_LICENSE.md` at the
repository root. Recommended attribution:

```text
Xiaomi Corporation. Vehicle Energy Management data artifacts, version 1.0.0,
2026. Licensed under CC BY-NC 4.0.
```
