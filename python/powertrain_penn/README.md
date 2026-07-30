# Powertrain PENN

## Purpose

This module trains a physics-enhanced neural network that corrects a
longitudinal dual-motor vehicle model. It predicts total electrical power,
front/rear motor electrical power, and front/rear coolant outlet temperature.

Seven neural-network heads estimate:

```text
Eff_Correct_F, Eff_Correct_R, Machine_EFF, beta,
Cp_Correct_F, Cp_Correct_R, Aux_Pack_extra_kW
```

The loss combines power and coolant-temperature RMSE:

```text
RMSE(P_total) + RMSE(P_front) + RMSE(P_rear)
+ 0.1 * RMSE(Tout_front) + 0.1 * RMSE(Tout_rear)
```

## Inputs

- Training: `data/public_dataset_10k/powertrain/train/*.csv`
- Validation: `data/public_dataset_10k/powertrain/val/*.csv`
- Test: `data/public_dataset_10k/powertrain/test/*.csv`
- Efficiency maps: `data/model_inputs/powertrain_motor_maps/*.csv`

Raw signal names are normalized by `src/data_io.py`. Missing motor electrical
power columns are computed as current times voltage. Power uses kW, motor speed
uses rpm, torque uses N m, and temperature uses degC.

## Run

From this module directory:

```bash
python scripts/train_penn.py --epochs 1 --max-train-files 1 --max-val-files 1
```

Full public-data training:

```bash
python scripts/train_penn.py --epochs 10 --seed 40
```

Outputs:

```text
outputs/models/*_best.keras
outputs/models/*_final.keras
outputs/models/*_norm_params.npz
outputs/logs/*_history.csv
```

`scripts/compare_models.py` supports comparison with an optional legacy
baseline when that separately licensed model is placed in `data/models/`.

## Implementation notes

- Model correction heads are constrained to physically meaningful ranges.
- Efficiency interpolation enters TensorFlow through a NumPy boundary, so
  eager execution is enabled.
- Sequences are trained one at a time to preserve recurrent thermal state.
- Efficiency maps are retained unchanged from the `powertrain_model` source
  project; this repository does not regenerate or independently validate them.
