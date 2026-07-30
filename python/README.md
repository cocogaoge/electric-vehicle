# Vehicle Energy Management

[Chinese](README_zh-CN.md)

Vehicle Energy Management is a reproducible research repository for electric-vehicle
powertrain modeling, battery electro-thermal modeling, heat-pump performance lookup,
and reinforcement-learning-based thermal and energy control. The repository bundles
a compact, anonymized public dataset so every module can be inspected and smoke-tested
without private file paths or external calibration files.

> This is research software. It is not production vehicle-control software and must
> not be deployed on a vehicle or used for safety-critical decisions.

## Project status

- Powertrain and battery physics-enhanced neural networks (PENNs) have runnable
  TensorFlow training entry points.
- Heating and cooling COP lookups use the bundled Simulink-derived workbooks.
- The TD3 environment couples longitudinal motion, two motor thermal models, a
  battery pack, coolant routing, a heat pump, and a PTC heater.
- Lightweight repository validation is automated by
  `scripts/validate_repository.py`.
- The included dataset is intentionally small. It supports reproducibility and
  smoke tests, not final model accuracy claims.

## Highlights

- One centralized `data/` tree shared by powertrain, battery, heat-pump, and RL code.
- No hard-coded user paths.
- Deterministic train/validation/test splits.
- Original motor-efficiency maps and the original CLTC/WLTC drive cycle retained
  from the source research projects.
- Explicit command-line entry points, deterministic seed defaults, and isolated
  output directories.
- Separate software and data licenses.
- English source, comments, and documentation, plus this additional Chinese README.

## Architecture

```text
public_dataset_10k
    |
    +-- powertrain CSVs ------> Powertrain PENN
    |          |
    |          +-------------> original powertrain motor maps
    |                                      |
    +-- battery CSVs --------> Battery PENN |
                                           v
Original CLTC/WLTC cycle + RL motor maps
                                   |
COP heating/cooling maps ----------> TD3 electro-thermal environment
                                     |
                                     +-- dual-motor vehicle
                                     +-- battery ECM + thermal model
                                     +-- front/rear motor thermal models
                                     +-- coolant topology controller
                                     +-- heat pump + PTC
```

The heat-pump workbooks are output maps generated from a MATLAB/Simulink
vehicle thermal-management reference model. The Simulink model itself is not
redistributed here because it is subject to separate third-party licensing.

## Repository layout

```text
.
|-- README.md
|-- README_zh-CN.md
|-- LICENSE
|-- DATA_LICENSE.md
|-- NOTICE.md
|-- CITATION.cff
|-- CONTRIBUTING.md
|-- requirements.txt
|-- data/
|   |-- README.md
|   |-- public_dataset_10k/
|   |   |-- battery/{train,val,test}/
|   |   |-- powertrain/{train,val,test}/
|   |   |-- COP_agent_heating.xlsx
|   |   |-- COP_agent_cooling.xlsx
|   |   `-- reports/
|   `-- model_inputs/
|       |-- powertrain_motor_maps/
|       `-- reinforcement_learning/
|-- powertrain_penn/
|-- battery_penn/
|-- heat_pump/
|-- reinforcement_learning/
|-- scripts/
|   `-- validate_repository.py
`-- tests/
```

## Components

| Component | Path | Purpose | Main entry point |
| --- | --- | --- | --- |
| Powertrain PENN | `powertrain_penn/` | Predict motor electrical power, total power, and coolant outlet temperatures with physics-enhanced correction heads | `powertrain_penn/scripts/train_penn.py` |
| Battery PENN | `battery_penn/` | Recursively predict pack voltage, temperature, coolant outlet temperature, and SOC | `battery_penn/scripts/train_penn.py` |
| Heat-pump map | `heat_pump/` | Bilinear heating/cooling COP lookup and compressor-power calculation | `heat_pump/run_cop.py` |
| RL controller | `reinforcement_learning/` | Train a TD3 controller for torque split, coolant routing/flow, heat-pump power, and PTC power | `reinforcement_learning/train_td3.py` |

Module-specific details are in:

- [Powertrain PENN](powertrain_penn/README.md)
- [Battery PENN](battery_penn/README.md)
- [Heat-pump COP model](heat_pump/README.md)
- [RL controller](reinforcement_learning/README.md)
- [Dataset card](data/README.md)

## Requirements

The PENN reproduction environment is pinned to Python 3.9 and TensorFlow 2.10.
The RL environment can use Python 3.9 or 3.10. A CPU is sufficient for validation
and smoke tests; full training is substantially faster with supported acceleration.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

## Quick start

Run commands from the repository root unless a section explicitly changes directory.

### 1. Validate the release

```bash
python scripts/validate_repository.py
```

Expected final line:

```text
Repository validation passed.
```

This checks all 20 public CSVs, schemas, row counts, allowed missing values,
COP queries, model data loaders, the original motor maps, the original drive
cycle, and source-file checksums.

### 2. Inspect the original model inputs

The motor maps and drive cycle are copied byte-for-byte from the two source
research projects; this repository does not regenerate them:

- `data/model_inputs/powertrain_motor_maps/`: four maps from `powertrain_model`.
- `data/model_inputs/reinforcement_learning/`: `CLTC_WLTC.csv` and four maps
  from `rl_and_battery_penn`.

See [model-input provenance](data/model_inputs/README.md) for checksums and the
one intentional difference between the two map sets.

### 3. Query heat-pump performance

Heating:

```bash
python heat_pump/run_cop.py --ambient -10 --thermal-power 800
```

Cooling:

```bash
python heat_pump/run_cop.py --ambient 35 --thermal-power -5000
```

Positive thermal power means heating; negative thermal power means cooling.
Electrical power is always reported as a non-negative consumption.

### 4. Smoke-train the powertrain PENN

```bash
cd powertrain_penn
python scripts/train_penn.py --epochs 1 --max-train-files 1 --max-val-files 1 --save-prefix smoke_powertrain
```

Full public-data training:

```bash
python scripts/train_penn.py --epochs 10 --seed 40
```

Models, normalization values, and history are written below
`powertrain_penn/outputs/`.

### 5. Smoke-train the battery PENN

From the repository root:

```bash
cd battery_penn
python scripts/train_penn.py --stage short --epochs 1 --max-train-files 1 --max-steps-per-file 20 --save-prefix smoke_battery
```

Full public-data training:

```bash
python scripts/train_penn.py --stage short_then_long --short-epochs 10 --long-epochs 50 --seed 40
```

Models and histories are written below `battery_penn/outputs/`.

### 6. Validate and train the RL environment

From the repository root:

```bash
python reinforcement_learning/train_td3.py --check-only --ambient -10
```

Short integration run:

```bash
python reinforcement_learning/train_td3.py --ambient -10 --total-timesteps 10000
```

Research-scale training:

```bash
python reinforcement_learning/train_td3.py \
  --ambient -10 \
  --total-timesteps 2000000 \
  --output-dir reinforcement_learning/outputs/low_temperature
```

The default TD3 configuration uses MLP layers `[512, 512, 256]`, learning rate
`1e-4`, replay buffer size `600000`, batch size `256`, discount factor `0.99`,
soft-update factor `0.005`, and random seed `40`.

## Public dataset

The bundled `public_dataset_10k` v1.0.0 contains anonymized continuous
time-series segments:

| Domain | Train | Validation | Test | Columns |
| --- | ---: | ---: | ---: | ---: |
| Battery | 1,936 rows | 3,607 rows | 1,985 rows | 15 |
| Powertrain | 2,300 rows | 949 rows | 1,000 rows | 35 |
| Total | 4,236 rows | 4,556 rows | 2,985 rows | — |

The battery coolant inlet, coolant outlet, and pump-flow signals contain limited
missing runs. Loaders apply forward fill followed by backward fill within each
continuous segment. See [data/README.md](data/README.md) for the schema, provenance,
privacy treatment, split policy, quality evidence, and limitations.

## Reproducibility

- Input filenames are sorted before use.
- The default random seed is `40`.
- Public train/validation/test directories are addressed relative to the repository,
  never relative to a user profile.
- Generated outputs are excluded by `.gitignore`.
- Powertrain physics uses TensorFlow eager execution because efficiency lookup
  crosses a NumPy interpolation boundary.
- Battery PENN SOC uses percent (`0` to `100`), while the RL battery model uses a
  fraction (`0` to `1`).

## Known limitations

- The public sample is too small for production-quality model training or broad
  generalization claims.
- Signal semantics and units follow the best available domain interpretation and
  should be confirmed against the originating signal catalog for safety-critical use.
- Motor maps and the CLTC/WLTC cycle retain the source-project contents. Their
  calibration coverage and applicability have not been independently validated
  by this repository.
- No trained weights are shipped. Training creates new weights locally.
- The reduced-order RL plant is an experimental control environment, not a validated
  digital twin.
- The Simulink source model used to generate COP maps is not redistributed.

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a
pull request. Please include a reproducible command, validation evidence, and updated
documentation when changing schemas or public behavior.

## Citation

Citation metadata is provided in [CITATION.cff](CITATION.cff). A plain-text form is:

```text
Xiaomi Corporation. Vehicle Energy Management: Powertrain and Battery PENN,
Heat-Pump Maps, and Reinforcement-Learning Control. Version 1.0.0, 2026.
```

## License

- Source code and documentation are licensed under the MIT License. See
  [LICENSE](LICENSE).
- Public CSVs, COP workbooks, reports, motor maps, and the drive cycle are licensed under
  CC BY-NC 4.0. See [DATA_LICENSE.md](DATA_LICENSE.md).
- Third-party and provenance information is recorded in [NOTICE.md](NOTICE.md).

The license files and notices control over this summary.
