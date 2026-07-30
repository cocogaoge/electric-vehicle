# Original model inputs

The files in this directory are copied byte-for-byte from the two source
research projects. They are not generated from `public_dataset_10k` and are not
rewritten by repository scripts.

## Powertrain motor maps

Source project: `powertrain_model`

Source location: `MAP/`

| File | SHA-256 |
| --- | --- |
| `powertrain_motor_maps/Fmotor_Drveff.csv` | `5427cb52d8f5b69374fc3aa538e7140247ce429160c9a30cb142b93fabc9a2e6` |
| `powertrain_motor_maps/Fmotor_Brkeff.csv` | `7a66937a26b7f0901b5a2e5a5720faf183869fb948deca3adc91948a95cd9236` |
| `powertrain_motor_maps/Rmotor_Drveff.csv` | `7b6d969cf13209aeee2d3ba805947c78060e926b1cf7abd72fbc992f54785370` |
| `powertrain_motor_maps/Rmotor_Brkeff.csv` | `246160c83b292d633e0d7d59759dc0e71a30f3ab798ac726a9a2dee60c26dc69` |

## Reinforcement-learning inputs

Source project: `rl_and_battery_penn`

Source location: `UploadCode/UploadCode/RL/`

| File | SHA-256 |
| --- | --- |
| `reinforcement_learning/CLTC_WLTC.csv` | `5143879634cf42f917e32b9b48eb8f1721041c0756d3929273afae89b1d420e5` |
| `reinforcement_learning/Fmotor_Drveff.csv` | `5427cb52d8f5b69374fc3aa538e7140247ce429160c9a30cb142b93fabc9a2e6` |
| `reinforcement_learning/Fmotor_Brkeff.csv` | `7a66937a26b7f0901b5a2e5a5720faf183869fb948deca3adc91948a95cd9236` |
| `reinforcement_learning/Rmotor_Drveff.csv` | `7b6d969cf13209aeee2d3ba805947c78060e926b1cf7abd72fbc992f54785370` |
| `reinforcement_learning/Rmotor_Brkeff.csv` | `71d6c845b64fab16fa6be0cc53ba066dbac6da428c743478a3aa0c1fb2b57fdf` |

## Formats

Each motor map is a wide CSV matrix:

- row 1 from column B: motor speed in rpm;
- column A from row 2: motor torque in N m; and
- matrix body: dimensionless efficiency.

Blank cells lie outside the available motor envelope. The powertrain and RL
loaders retain their source implementations' fallback handling for those
cells.

`CLTC_WLTC.csv` is the original headerless two-column file:

- column 1: time in seconds; and
- column 2: reference speed in km/h.

The loader recognizes the headerless format directly. It does not create or
modify a replacement file.

## Intentional module-specific difference

The two source projects contain byte-identical front traction, front braking,
and rear traction maps. Their rear braking maps differ. The repository
therefore keeps two complete map sets and points each module to its own source
version.
