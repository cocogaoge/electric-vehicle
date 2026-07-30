# Codebase Restructure and README Rewrite Design

**Date:** 2026-07-30  
**Status:** Approved  
**Goal:** Deep analysis of new codebase structure, comprehensive README rewrite in academic style, and complete code replacement with git branch management

## Overview

This specification outlines a systematic approach to:
1. Deeply analyze the improved vehicle power control codebase from the ZIP archive
2. Completely rewrite README documentation in academic research style
3. Replace current repository code with the new structure
4. Create a dated git branch and commit all changes

## Background

### Current State
- Repository structure: modules at root level (`powertrain_penn/`, `battery_penn/`, `reinforcement_learning/`)
- Documentation: engineering-focused, basic structure
- Code organization: original prototype structure

### Target State (from ZIP archive)
- Improved structure: unified `python/` directory with organized submodules
- New features: public dataset (10k rows), validation scripts, heat pump module
- Better documentation: module-level READMEs with detailed explanations
- Enhanced reproducibility: explicit CLI entry points, deterministic splits

## Requirements

### 1. Comprehensive Code Analysis

#### 1.1 Powertrain PENN Module Analysis
**Files to analyze:**
- `python/powertrain_penn/src/penn_model.py` - Neural network architecture
- `python/powertrain_penn/src/physics.py` - Physical constraint implementation
- `python/powertrain_penn/src/eta_map.py` - Motor efficiency map interpolation
- `python/powertrain_penn/src/data_io.py` - Data preprocessing pipeline
- `python/powertrain_penn/scripts/train_penn.py` - Training workflow

**Extract:**
- **Physical equations:**
  - Energy conservation equations
  - Motor efficiency correction formulas
  - Thermal heat transfer equations (convection model)
  - Power loss calculation methods
- **Neural network architecture:**
  - 7 prediction heads: `Eff_Correct_F`, `Eff_Correct_R`, `Machine_EFF`, `beta`, `Cp_Correct_F`, `Cp_Correct_R`, `Aux_Pack_extra_kW`
  - Layer configuration (hidden layers, activation functions)
  - Input/output dimensions and normalization strategy
- **Loss function design:**
  - Multi-task loss: `RMSE(P_total) + RMSE(P_front) + RMSE(P_rear) + 0.1 * RMSE(Tout_front) + 0.1 * RMSE(Tout_rear)`
  - Weighting rationale for power vs temperature
- **Physical constraints:**
  - Efficiency bounds (0 < η < 1)
  - Temperature rise constraints
  - Power consistency checks

#### 1.2 Battery PENN Module Analysis
**Files to analyze:**
- `python/battery_penn/src/penn_model.py` - Recurrent network architecture
- `python/battery_penn/src/battery_physics.py` - ECM and thermal model
- `python/battery_penn/src/battery_constants.py` - Physical constants
- `python/battery_penn/scripts/train_penn.py` - Two-stage training strategy

**Extract:**
- **ECM model equations:**
  - First-order equivalent circuit: `V = OCV - I*Rom - I*Rp` (with RC dynamics)
  - SOC estimation: Coulomb counting with efficiency correction
  - Parameter learning: `Rom`, `Rp`, `Cp`, `ocv_bias`
- **Thermal model equations:**
  - Lumped thermal model: `C_th * dT/dt = Q_gen - Q_conv`
  - Heat generation: `Q_gen = I²*(Rom + Rp)`
  - Convection: `Q_conv = h*A*(T_pack - T_coolant)`
  - Learned parameters: `h`, `hca`, `Rc`
- **Neural network branches:**
  - 4 branches producing 7 parameters
  - Recurrent structure for temporal consistency
- **Multi-objective loss:**
  - `0.1 * MSE(voltage) + 2.0 * MSE(T_pack) + 3.0 * MSE(T_coolant_out)`
  - Rationale: prioritize thermal accuracy over voltage
- **Two-stage training:**
  - Short-horizon stage: quick convergence
  - Long-horizon stage: temporal consistency

#### 1.3 Heat Pump Module Analysis
**Files to analyze:**
- `python/heat_pump/cop_model.py` - COP lookup implementation
- `python/heat_pump/run_cop.py` - Query interface

**Extract:**
- **COP calculation:**
  - Bilinear interpolation on (T_ambient, P_thermal) grid
  - Separate maps for heating and cooling modes
  - Compressor power calculation: `P_elec = P_thermal / COP`
- **Data source:**
  - Maps derived from MATLAB/Simulink thermal management models
  - Validation against physical measurements

#### 1.4 Reinforcement Learning Environment Analysis
**Files to analyze:**
- `python/reinforcement_learning/environment.py` - Gymnasium environment
- `python/reinforcement_learning/components.py` - Physical component models
- `python/reinforcement_learning/train_td3.py` - TD3 training configuration

**Extract:**
- **Observation space (19 dimensions):**
  ```
  [0-2]:   v_actual, v_target, v_error (m/s)
  [3]:     SOC (0-1 fraction)
  [4-6]:   T_battery, T_coolant_battery_in, T_coolant_battery_out (°C)
  [7-12]:  T_motor_front, T_coolant_front_in, T_coolant_front_out,
           T_motor_rear, T_coolant_rear_in, T_coolant_rear_out (°C)
  [13-14]: coolant_topology (1-4 integer), flow_rate (L/min)
  [15-16]: P_elec_front, P_elec_rear (kW)
  [17-18]: T_front, T_rear (N·m)
  ```
- **Action space (5 dimensions, normalized -1 to 1):**
  ```
  [0]: Front axle torque fraction (decoded to 0-1)
  [1]: Coolant topology selector (decoded to 1-4 integer)
  [2]: Coolant flow rate (decoded to 0-12 L/min)
  [3]: Heat pump thermal power (decoded to -8000 to 1000 W)
  [4]: PTC heater power (decoded to 0-5000 W)
  ```
- **Reward function:**
  ```
  R = w_temp * R_temperature + w_energy * R_energy + w_switch * R_switching
  
  R_temperature = -|T_battery - T_target| - |T_motor_front - T_target| - |T_motor_rear - T_target|
  R_energy = -P_battery_consumption
  R_switching = -penalty if topology changed from previous step
  ```
- **Physical models in environment:**
  - Dual-motor longitudinal dynamics
  - Motor thermal models (front + rear)
  - Battery ECM + thermal model
  - Four coolant routing topologies
  - Heat pump and PTC heater
- **TD3 hyperparameters:**
  - Actor/Critic networks: MLP `[512, 512, 256]`
  - Learning rate: `1e-4`
  - Replay buffer: `600000`
  - Batch size: `256`
  - Discount factor: `0.99`
  - Soft update: `τ = 0.005`

#### 1.5 Dataset Analysis
**Files to analyze:**
- `python/data/README.md` - Dataset documentation
- `python/data/public_dataset_10k/` - Data files
- `python/scripts/validate_repository.py` - Validation logic

**Extract:**
- **Dataset statistics:**
  - Battery: 1,936 train + 3,607 val + 1,985 test rows, 15 columns
  - Powertrain: 2,300 train + 949 val + 1,000 test rows, 35 columns
- **Signal semantics:**
  - Power units: kW
  - Temperature units: °C
  - Speed units: rpm (motor), km/h (vehicle)
  - Torque units: N·m
- **Data quality:**
  - Missing value handling: forward fill + backward fill
  - Anonymization method
  - Split policy: temporal continuity preserved
- **Validation checks:**
  - Schema validation
  - Range checks
  - Checksums for motor maps and drive cycle

### 2. README Rewrite (Academic Style)

#### 2.1 Structure

Both `README.md` and `README_zh-CN.md` will follow this structure:

```markdown
# Vehicle Power Control

## 1. Overview
- Research motivation
- Core contributions (PENN, multi-objective thermal control)
- Application scope and limitations

## 2. Theoretical Foundation
### 2.1 Physics-Enhanced Neural Networks (PENN)
- Concept: hybrid model = data-driven NN + physics-based constraints
- Advantages: data efficiency, physical consistency, interpretability

### 2.2 Powertrain Energy Flow Model
- Motor efficiency: η = f(T, ω, mechanical_context)
- Power losses: copper loss, iron loss, mechanical friction
- Thermal dynamics: Q_gen - Q_conv = m*c*dT/dt

### 2.3 Battery Electro-Thermal Coupling
- ECM: voltage prediction with learned R, C parameters
- Thermal: heat generation from I²R losses, convection cooling
- SOC: Coulomb counting with temperature-dependent efficiency

### 2.4 Multi-Objective Thermal Management
- Control objectives: temperature regulation, energy minimization, actuator smoothness
- RL formulation: MDP with continuous state/action spaces
- TD3 algorithm: off-policy actor-critic with twin Q-networks

## 3. System Architecture
- Module diagram (textual description)
- MATLAB reference models ↔ Python surrogate models
- Data flow: raw signals → preprocessing → training → inference

## 4. Core Modules

### 4.1 Powertrain PENN
**Mathematical Model:**
[Include extracted equations with LaTeX]

**Neural Network Architecture:**
- Input: [list features]
- Hidden layers: [configuration]
- Output heads: 7 branches with physical meaning
- Constraints: [how they're implemented]

**Loss Function:**
[Display multi-task loss formula and explain weights]

**Training:**
- Data: 4,249 rows from public_dataset_10k
- Hyperparameters: [list from train_penn.py]
- Convergence: [expected metrics if available]

### 4.2 Battery PENN
[Similar detailed structure]

### 4.3 Heat Pump COP Model
[Similar structure]

### 4.4 Reinforcement Learning Controller
**State Space Design:**
[Table with 19 observations and physical interpretation]

**Action Space Design:**
[Table with 5 actions, ranges, and control purpose]

**Reward Function:**
[Mathematical formula and design rationale]

**Environment Dynamics:**
[Describe the reduced-order plant model]

## 5. Public Dataset
- Dataset card: size, splits, schema
- Data collection methodology (anonymized)
- Quality assurance: validation checks
- Known limitations: small size, domain coverage

## 6. Experiments and Validation

### 6.1 Requirements
- MATLAB: R2024b Update 6, Simulink, Simscape, Simscape Fluids
- Python: 3.9 (PENN) or 3.9-3.10 (RL), TensorFlow 2.10

### 6.2 Installation
[Step-by-step with virtual environment]

### 6.3 Quick Start
- Repository validation: `python scripts/validate_repository.py`
- Heat pump query examples
- PENN smoke training commands
- RL environment check

### 6.4 Full Training
- Powertrain PENN: command + expected results
- Battery PENN: two-stage training command
- RL TD3: research-scale training command

## 7. Reproducibility
- Random seed: default 40
- File ordering: alphabetical sort
- Deterministic operations: where applicable
- Known non-determinism: TensorFlow GPU operations

## 8. Known Limitations
- Dataset size: 10k rows insufficient for production models
- Reduced-order RL plant: experimental, not validated digital twin
- Motor maps: retained from source projects, not independently validated
- Generalization: limited to similar vehicle configurations

## 9. Citation
[Academic citation format from CITATION.cff]

## 10. License
- Code: MIT License
- Data: CC BY-NC 4.0
- Third-party: see NOTICE files
```

#### 2.2 Writing Principles
- Use LaTeX for all mathematical equations
- Provide detailed architecture descriptions (since no diagrams)
- Cite related work if mentioned in code comments
- Maintain consistency between English and Chinese versions
- Use precise technical terminology
- Include physical units in all equations
- Explain the "why" behind design choices

#### 2.3 Target Files
- `/tmp/vehicle_power_control_extracted/【改】vehicle_power_control-main/README.md`
- `/tmp/vehicle_power_control_extracted/【改】vehicle_power_control-main/README_zh-CN.md`

### 3. Code Replacement Strategy

#### 3.1 Preparation
1. Ensure clean working directory in current repo
2. Verify ZIP extraction is complete and correct
3. Backup current .git directory (implicit via branch)

#### 3.2 Execution Steps
```bash
# Step 1: Navigate to current repository
cd /Users/wuzhangxiang/Desktop/vehicle_power_control

# Step 2: Create new branch
git checkout -b update/2026-07-30

# Step 3: Remove all files except .git and .claude
find . -maxdepth 1 ! -name '.' ! -name '..' ! -name '.git' ! -name '.claude' -exec rm -rf {} +

# Step 4: Copy new codebase (exclude macOS metadata)
rsync -av --exclude='__MACOSX' /tmp/vehicle_power_control_extracted/【改】vehicle_power_control-main/ .

# Step 5: Stage all changes
git add -A

# Step 6: Commit with detailed message
git commit -m "Refactor: Restructure codebase with academic documentation

Major changes:
- Reorganize Python modules under unified python/ directory
- Add public dataset v1.0.0 (10k rows) for reproducibility
- Introduce heat_pump module with COP lookup
- Add validation scripts (scripts/validate_repository.py)
- Rewrite README with comprehensive technical documentation:
  * Theoretical foundations (PENN, ECM, thermal models)
  * Mathematical formulations with LaTeX
  * Detailed module descriptions
  * Academic-style presentation
- Update all module READMEs with detailed explanations
- Add CITATION.cff and CONTRIBUTING.md
- Include model input provenance documentation

This represents a complete restructure from the prototype-style
codebase to a production-ready open-source research repository."
```

#### 3.3 Verification
```bash
# Check branch
git branch

# Check git status
git status

# Verify file structure
tree -L 2 -I '.git'

# Verify README rendering (preview)
head -50 README.md
```

### 4. Technical Details and Edge Cases

#### 4.1 Code Analysis Challenges
- **Chinese comments:** May exist in legacy code; use context to understand
- **Complex physics:** Represent equations clearly with LaTeX
- **Implicit assumptions:** Document when found (e.g., units, coordinate systems)
- **Version-specific code:** Note TensorFlow 2.10 dependencies

#### 4.2 README Writing Challenges
- **No diagrams:** Compensate with detailed textual descriptions
- **Mathematical notation:** Use standard conventions (consistent with papers)
- **Terminology translation:** Ensure accurate Chinese ↔ English mapping
  - 物理增强神经网络 ↔ Physics-Enhanced Neural Network (PENN)
  - 等效电路模型 ↔ Equivalent Circuit Model (ECM)
  - 集总热模型 ↔ Lumped Thermal Model
  - 双延迟确定性策略梯度 ↔ Twin Delayed Deep Deterministic Policy Gradient (TD3)

#### 4.3 Git Operation Edge Cases
- **Large files:** Dataset files should be included (part of release)
- **File permissions:** Preserve executable bits on scripts
- **Line endings:** Respect .gitattributes if present
- **Ignored files:** .gitignore should exclude outputs/, logs/, etc.

### 5. Quality Assurance

#### 5.1 README Completeness Checklist
- [ ] All mathematical equations are in LaTeX
- [ ] All code commands have been path-verified
- [ ] Physical units are specified for all quantities
- [ ] Chinese and English versions are semantically equivalent
- [ ] Academic references are properly formatted
- [ ] Design rationale is explained (not just "what" but "why")
- [ ] Known limitations are clearly stated

#### 5.2 Code Replacement Checklist
- [ ] .git directory is preserved
- [ ] .claude directory is preserved
- [ ] All ZIP contents copied (except __MACOSX)
- [ ] Branch name is exactly `update/2026-07-30`
- [ ] Commit message is descriptive and well-formatted
- [ ] No merge conflicts (N/A for complete replacement)

#### 5.3 Acceptance Criteria
- README contains at least 5 LaTeX equations explaining core physics
- README is 300-500 lines (excluding code blocks)
- All module paths are updated and correct
- Git commit shows clean replacement (large diff expected)
- Repository validation script passes after replacement

## Implementation Plan

1. **Code Analysis Phase** (bulk of effort)
   - Read 15-20 core Python files
   - Extract equations, architectures, algorithms
   - Document findings in structured notes

2. **README Writing Phase**
   - Draft English README with academic focus
   - Draft Chinese README (parallel structure)
   - Include LaTeX equations and detailed explanations
   - Cross-check technical accuracy

3. **Code Replacement Phase**
   - Execute git operations carefully
   - Verify file structure
   - Confirm clean state

4. **Validation Phase**
   - Check README rendering
   - Verify git history
   - Test a quick command (e.g., `python scripts/validate_repository.py`)

## Timeline Estimate

- Code analysis: 10-12 minutes
- README writing: 5-6 minutes
- Code replacement + verification: 2-3 minutes
- **Total: 17-21 minutes**

## Success Metrics

- README provides sufficient technical detail for a researcher to understand the methodology
- All commands in README are executable
- Git history is clean with meaningful commit
- Code structure matches academic open-source best practices
