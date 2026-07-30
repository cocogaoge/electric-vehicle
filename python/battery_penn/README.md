# Battery PENN

## Purpose

This module combines a first-order equivalent-circuit model and a lumped
thermal model with learned physical parameters. It recursively predicts pack
terminal voltage, pack temperature, coolant outlet temperature, and SOC.

Four neural-network branches produce seven parameters:

```text
Rom, Rp, Cp, ocv_bias, h, hca, Rc
```

The optimization objective is:

```text
0.1 * MSE(voltage)
+ 2.0 * MSE(pack_temperature)
+ 3.0 * MSE(coolant_outlet_temperature)
```

SOC error is reported but is not part of the training objective.

## Inputs

- Training: `data/public_dataset_10k/battery/train/*.csv`
- Test: `data/public_dataset_10k/battery/test/*.csv`

The loader produces nine features:

```text
PackCurrent, PackVoltage, PackT, PackSOC, PackInlet,
PackOutlet, PumpFlow, VehicleSpeed, Tamb
```

It averages minimum/maximum cell SOC and temperature, reverses the original
current sign so positive means charging, and fills short missing runs within
each continuous file.

## Run

From this module directory:

```bash
python scripts/train_penn.py \
  --stage short \
  --epochs 1 \
  --max-train-files 1 \
  --max-steps-per-file 20
```

Two-stage public-data training:

```bash
python scripts/train_penn.py \
  --stage short_then_long \
  --short-epochs 10 \
  --long-epochs 50 \
  --seed 40
```

Outputs are written to `outputs/models/` and `outputs/logs/`.

## Implementation notes

- Battery PENN SOC is represented as percent (`0` to `100`).
- The recurrent simulation preserves electrical and thermal state across a file.
- The bundled training sample is suitable for reproducibility, not final
  calibration or broad generalization.
