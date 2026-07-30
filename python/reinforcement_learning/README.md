# Reinforcement-learning controller

## Purpose

This module provides a Gymnasium environment and TD3 training entry point for
joint vehicle energy and thermal management.

The reduced-order plant includes:

- a dual-motor longitudinal model;
- front and rear motor thermal states;
- a battery ECM and lumped thermal model;
- four coolant-routing topologies;
- variable coolant flow;
- separate heating/cooling COP maps; and
- a PTC heater.

## Observations and actions

The environment emits 19 observations:

| Indices | Observation |
| --- | --- |
| 0-2 | actual speed, target speed, speed error |
| 3 | battery SOC |
| 4-6 | battery and coolant temperatures |
| 7-12 | front/rear motor and coolant temperatures |
| 13-14 | coolant topology and total flow |
| 15-16 | front/rear electrical power |
| 17-18 | front/rear motor torque |

The five normalized actions decode to:

| Index | Actuator range |
| ---: | --- |
| 0 | front-axle torque fraction, 0-1 |
| 1 | coolant topology, integer 1-4 |
| 2 | coolant flow, 0-12 L/min |
| 3 | heat-pump thermal power, -8000 to 1000 W |
| 4 | PTC electrical power, 0-5000 W |

The reward combines battery/motor temperature error, electrical consumption,
and a coolant-topology switching penalty.

## Inputs

- `data/model_inputs/reinforcement_learning/CLTC_WLTC.csv`
- `data/model_inputs/reinforcement_learning/*motor_*eff.csv`
- `data/public_dataset_10k/COP_agent_heating.xlsx`
- `data/public_dataset_10k/COP_agent_cooling.xlsx`

These files are retained unchanged from the `rl_and_battery_penn` source
project. The drive-cycle loader directly supports the original headerless
two-column format.

## Validate and train

From the repository root:

```bash
python reinforcement_learning/train_td3.py --check-only --ambient -10
```

Short integration run:

```bash
python reinforcement_learning/train_td3.py --ambient -10 --total-timesteps 10000
```

Research-scale low-temperature run:

```bash
python reinforcement_learning/train_td3.py \
  --ambient -10 \
  --total-timesteps 2000000 \
  --output-dir reinforcement_learning/outputs/low_temperature
```

Outputs include checkpoints, evaluation logs, the final TD3 model, and
`VecNormalize` statistics.

## Limitations

The environment is intended for algorithm research and integration testing.
It is not a validated digital twin. The source motor maps and drive cycle have
not been independently validated for production use by this repository.
