# Vehicle Thermal Management, PENN Models, and RL Control

本目录是三个内部仓库的整合版，用于统一管理车辆热管理系统建模、动力总成/电池 PENN 模型，以及基于这些模型的强化学习能耗与热管理控制。

## 目录结构

```text
.
├── matlab/
│   └── vehicle_thermal_management/   # MATLAB/Simulink 整车热管理模型
└── python/
    ├── powertrain_penn/              # 动力总成物理增强神经网络模型
    └── rl_and_battery_penn/          # 电池 PENN + RL 热管理/能耗控制
```

各模块的运行入口、数据边界和资产保留策略见：

- `matlab/vehicle_thermal_management/README.md`
- `python/powertrain_penn/README.md`
- `python/rl_and_battery_penn/README.md`

## 三个源仓库的对应关系

| 源仓库 | 合并后位置 | 主要内容 |
| --- | --- | --- |
| `zhanglianjie3/zhanglianjie3` | `matlab/vehicle_thermal_management` | Simulink 制冷/制热整车热管理模型、参数脚本、验证数据 |
| `liuhuimin5/powertrain_penn` | `python/powertrain_penn` | 动力总成 PENN/PINN，电机效率、功率、发热、冷却出口温度修正 |
| `taozhenyi/rl_and_battery_penn` | `python/rl_and_battery_penn` | 电池 PENN、整车热管理 Gym 环境、TD3 强化学习训练与测试 |

合并时保留原始代码相对目录，排除了 `.git`、IDE 配置、Python 缓存文件，以及批量训练数据、训练日志、评估图片、历史模型 checkpoint 等运行产物。没有改写核心算法和内部 import，因此原脚本仍应在各自子目录下运行。

## 总体架构

```text
车辆工况 / 环境温度 / 执行器命令
        │
        ├── MATLAB/Simulink 热管理模型
        │     ├── 制冷模型 ElectricVehicleThermalManagement_XM_cooling.slx
        │     ├── 制热模型 ElectricVehicleThermalManagement_XM_heating.slx
        │     └── 输出 OHX / Evap / Chiller / Compressor / Battery 等热量、温度和功率时序
        │
        └── Python 可训练代理模型与控制环境
              ├── powertrain_penn
              │     ├── 前/后电机效率修正
              │     ├── 机械/电功率和损耗计算
              │     ├── AGS → Cd 影响
              │     └── 前/后电机冷却液出口温度估计
              │
              └── rl_and_battery_penn
                    ├── Battery PENN / ECM + 热模型
                    ├── 双电机纵向动力学和电机热模型
                    ├── 热泵 + PTC + 冷却液网络
                    └── TD3 Agent 控制热泵、回路模式、流量和扭矩分配
```

## 模块说明

### 1. MATLAB 整车热管理模型

位置：`matlab/vehicle_thermal_management`

这是车辆热管理系统的高保真 Simulink 模型，包含制冷和制热两个 SLX：

- `ElectricVehicleThermalManagement_XM_cooling.slx`
- `ElectricVehicleThermalManagement_XM_heating.slx`

关键入口：

- `evtm_setup.m`：检查 Simulink、Simscape、Simscape Fluids 依赖，并加入 MATLAB 路径。
- `run_cooling.m`：运行制冷模型。
- `run_heating.m`：运行制热模型。
- `verify_models.m`：短时验证模型是否能正常仿真。
- `DATA_AND_RESULTS.md`：字段、数据来源、结果含义说明。

典型运行方式：

```matlab
cd matlab/vehicle_thermal_management
evtm_setup
verify_models(1)

outCooling = run_cooling(10);
outHeating = run_heating(10);
```

该模块适合作为热管理系统机理模型基准，用于校验 Python 代理模型或生成训练/验证数据。

### 2. 动力总成 PENN

位置：`python/powertrain_penn`

该模块围绕 `powertrain.py` 建立动力总成物理增强神经网络。核心思想是：保留车辆纵向动力学、电机效率 map、阻力模型、冷却液能量守恒等物理结构，同时由神经网络输出若干修正参数。

核心文件：

- `powertrain.py`：动力总成一步状态更新，包含 TensorFlow 版 `powertrain_step` 和 NumPy 版 `powertrain_step_np`。
- `DL_main_11.py`：当前保留的动力总成 PENN 训练脚本版本。
- `Test_powertrain.py`：单个 PENN 模型测试。
- `Test_powertrain_all.py`：多个 PENN 模型批量测试。
- `read_data.py`、`read_eta_map_rpm.py`：训练数据与效率 map 读取。
- `Train_NN_model/`：MLP、LSTM、GRU、Transformer、PINN 等纯 NN/PINN 对比实验脚本；历史训练输出目录已移出 Git。

`powertrain_step` 的主要输入包括：

- 当前状态：电池电压、车速、坡度、前/后电机入口温度、冷却液流量、AGS 开度等。
- 驱动量：目标车速、制动压力、前/后电机扭矩和转速。
- NN 修正参数：前/后电机效率修正、机械效率修正、发热比例、冷却液比热修正、额外附件功率等。

主要输出包括：

- 更新后的车速。
- 前/后电机电功率。
- Pack 总功率。
- 前/后电机冷却液出口温度。
- 前/后电机扭矩与转速状态。

### 3. 电池 PENN

位置：`python/rl_and_battery_penn`

电池部分包含两类实现：

- `battery.py`：基于 pandas 表格的电池一步更新函数，适合早期验证。
- `tf_battery.py`：TensorFlow 可微电池模型，用于 PENN 训练。
- `pytorch_battery.py`：PyTorch 版本电池模型。
- `build_nn*.py`、`train_build_nn.py`：电池 PENN 训练脚本。
- `read_battery_data.py`：电池数据读取。

模型结构是 ECM + 热模型：

- 电状态：SOC、OCV、欧姆内阻、极化电压。
- 热状态：电芯温度、冷却液出口温度。
- 神经网络预测/修正：`Rom`、`Rp`、`Cp`、OCV bias、换热参数等。
- 物理约束：SOC 积分、电压方程、RC 极化、产热/散热、冷却液能量平衡。

### 4. 强化学习热管理控制

位置：`python/rl_and_battery_penn/RL`

该模块使用 `gymnasium` + `stable-baselines3`，核心算法为 TD3。

核心文件：

- `env.py`：`ThermoDriveEnv`，强化学习环境。
- `thermalvehicle.py`：车速工况、双电机纵向动力学、电机热模型、电池模型、热泵/PTC、冷却液网络。
- `train.py`：TD3 训练主入口。
- `test.py`：训练后模型测试。
- `rule_based.py`、`rule_based_test.py`：规则控制基线。
- `训练说明.txt`：训练记录说明。

RL 环境的动作空间为 5 维连续动作：

1. PTC 功率命令。
2. 热泵换热命令。
3. 冷却液回路模式，离散映射为 1~4。
4. 冷却液总流量。
5. 前后扭矩分配比例。

观测量包括：

- 车速误差、实际车速、参考车速。
- SOC、电池温度、电池入口/出口温度。
- 前/后电机温度、入口/出口温度。
- 当前回路模式、流量。
- 前/后电机扭矩和电功率。

奖励函数主要由三部分组成：

- 电池温度目标偏差惩罚。
- 总电功率能耗惩罚。
- 模式切换惩罚。

## 推荐运行顺序

### MATLAB 模型验证

```matlab
cd matlab/vehicle_thermal_management
evtm_setup
verify_models(1)
```

### Python 环境准备

建议使用独立虚拟环境。TensorFlow 2.10 对 Python 版本较敏感，优先使用 Python 3.9 或 3.10。

```bash
cd /Users/xionganbin/output/xiaomi-penn-code-merge/merged
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-python.txt
```

### 动力总成 PENN 测试

```bash
cd python/powertrain_penn
python Test_powertrain.py
```

如果要批量比较多个模型：

```bash
python Test_powertrain_all.py
```

### 电池 PENN 训练/测试

```bash
cd python/rl_and_battery_penn
python train_build_nn.py
```

或运行已有测试脚本：

```bash
python test2.py
```

注意：部分历史脚本中存在硬编码绝对路径。迁移到本地或服务器运行前，需要将这些路径改为当前合并目录下的相对路径或配置项。

### TD3 强化学习训练

```bash
cd python/rl_and_battery_penn/RL
python train.py
```

默认配置中：

- 并行环境数 `n_envs = 100`，本地调试建议先改为 1~4。
- 训练步数 `total_timesteps = 6000000`，快速冒烟测试建议先改为几千步。
- 默认设备为 `cuda`，无 GPU 环境需要改为 `cpu`。

## 三套代码之间的工程关系

当前代码不是一个已经打通的单一 Python package，而是三类模型资产：

1. Simulink 高保真热管理模型：适合作为系统级基准模型和数据源。
2. Python PENN 模型：把动力总成和电池机理压缩成可训练、可快速推理的代理模型。
3. RL 控制环境：在代理模型之上训练热管理/能耗控制策略。

建议后续集成方向：

- 用 Simulink 模型导出统一时序数据，作为 PENN 训练和校验集。
- 将 `powertrain_penn/powertrain.py` 的功率与电机出口温度能力，替换或增强 `RL/thermalvehicle.py` 中的简化双电机模型。
- 将电池 PENN 的训练后模型封装为统一推理类，替换 `RL/thermalvehicle.py` 中内置的 `BatteryPackModel`。
- 把 RL 环境的动作、观测、奖励配置抽到 YAML/JSON，避免在脚本中硬编码。
- 新增统一入口，例如 `experiments/run_td3.py`、`experiments/evaluate_policy.py`，把训练参数、数据路径和模型路径显式化。

## 当前合并版注意事项

- 合并版没有改写核心算法，只做目录整合与文档化。
- 原仓库中部分训练脚本依赖绝对路径，直接运行前需要改路径。
- `powertrain_penn` 与 `rl_and_battery_penn` 都有动力学/电机/热模型实现，目前存在功能重叠，尚未做 API 级去重。
- `rl_and_battery_penn/RL/train.py` 默认使用高并发和 CUDA，普通本地机器需要降低并行数并改为 CPU。
- MATLAB 模型需要 MATLAB R2024b、Simulink、Simscape、Simscape Fluids。

## 仓库清理与资产保留策略

本仓库当前只保留“代码 + 必要 map/配置 + 默认可用模型”。被删除的内容主要是可再生成或不适合进入代码仓库的运行资产：

- 批量训练/测试样本：`Train_data/*_win_*`、`Test_data/`、`taotrain/`。理由是体积大、与脚本解耦，建议放对象存储或数据集管理系统。
- 历史实验输出：`results*`、`plot_results/`、`figs/`、`NN_Result*`、`Model_loss/`、RL 评估图片和测试 Excel。理由是由训练/测试脚本生成，不应作为源代码长期维护。
- 旧版训练入口：`DL_main_1.py` 到 `DL_main_10.py`、`build_nn.py` 到 `build_nn3.py`、若干早期 RL train/env 变体。理由是与当前主入口重复，容易造成入口混乱。
- 多版本模型 checkpoint：仅保留 `python/powertrain_penn/NNmodel/physics_informed_powertrain_model_6.keras` 和 `python/rl_and_battery_penn/all_physics_informed_battery_model_sequential12.keras` 作为默认模型，其余历史 `.keras`、`.pth`、`.pkl` 不进入 Git。

## 后续重构建议

如果要把这套代码变成可长期维护的统一工程，建议下一步按以下边界重构：

```text
vehicle_models/
  thermal_simulink/       # Simulink 模型调用、数据导出
  powertrain_penn/        # 动力总成代理模型
  battery_penn/           # 电池代理模型
  rl_control/             # Gym 环境、训练、评估
  common/                 # 工况、单位转换、map 读取、日志、配置
configs/
experiments/
tests/
```

这样可以把“模型训练”“模型推理”“RL 控制”“数据转换”拆开，避免现在多个脚本之间通过工作目录和硬编码路径隐式耦合。
