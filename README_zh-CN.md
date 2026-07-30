# Vehicle Power Control

[English](README.md)

Vehicle Power Control 是一个面向电动汽车热管理、动力总成物理增强神经网络（PENN）、电池 PENN 模型，以及基于强化学习的热管理/能耗控制研究代码库。

本仓库将三个内部原型项目整理为更适合开源发布的工程结构。仓库保留源代码、必要 map/配置文件、轻量验证资产和少量默认模型文件；大体积训练数据、生成日志、历史实验输出和废弃 checkpoint 不纳入 Git。

## 项目状态

本仓库用于研究复现、二次开发和方法验证，不是量产车辆控制软件。

当前工程状态：

- MATLAB/Simulink 热管理模型作为高保真参考模型提供。
- Python PENN 模块为动力总成和电池行为提供快速代理模型。
- RL 环境提供基于 TD3 的热管理与能耗控制实验闭环。
- 部分脚本仍保留研究原型特征，大规模训练前可能需要路径和配置整理。

## 功能特性

- 面向制冷和制热工况的高保真整车热管理模型。
- 带物理约束的动力总成 PENN 模型，支持电机效率、损耗和冷却液出口温度预测。
- 基于 ECM 和热动力学的电池 PENN 模型。
- 兼容 Gymnasium 的 TD3 热管理控制环境。
- 用于对照评估的规则控制基线。
- 面向开源发布的代码、数据和模型资产保留策略。

## 仓库结构

```text
.
├── LICENSE
├── DATA_LICENSE.md
├── README.md
├── README_zh-CN.md
├── requirements-python.txt
├── matlab/
│   └── vehicle_thermal_management/
│       ├── README.md
│       ├── *.slx
│       ├── *.m
│       └── results/
└── python/
    ├── powertrain_penn/
    │   ├── README.md
    │   ├── powertrain.py
    │   ├── DL_main_11.py
    │   ├── MAP/
    │   └── NNmodel/
    └── rl_and_battery_penn/
        ├── README.md
        ├── tf_battery.py
        ├── train_build_nn.py
        └── RL/
```

模块级文档：

- `matlab/vehicle_thermal_management/README.md`
- `python/powertrain_penn/README.md`
- `python/rl_and_battery_penn/README.md`

## 源码模块

| 模块 | 路径 | 说明 |
| --- | --- | --- |
| 整车热管理 | `matlab/vehicle_thermal_management` | MATLAB/Simulink 制冷与制热模型、参数脚本、场景数据和验证摘要 |
| 动力总成 PENN | `python/powertrain_penn` | 面向电机效率、功率、损耗和冷却液出口温度预测的物理增强神经网络 |
| 电池 PENN 与 RL 控制 | `python/rl_and_battery_penn` | 电池 PENN、整车热管理 Gym 环境、TD3 训练脚本和规则控制基线 |

## 总体架构

```text
驾驶工况 / 环境条件 / 执行器命令
        │
        ├── MATLAB/Simulink 热管理参考模型
        │     ├── 制冷模型
        │     ├── 制热模型
        │     └── 压缩机、换热器、乘员舱、Chiller 和电池热管理输出
        │
        └── Python 代理模型与控制环境
              ├── powertrain_penn
              │     ├── 电机效率修正
              │     ├── 机械/电功率与损耗
              │     ├── AGS 对 Cd 的影响
              │     └── 电机冷却液出口温度
              │
              └── rl_and_battery_penn
                    ├── 电池 ECM 与热模型 PENN
                    ├── 整车纵向动力学与电机热模型
                    ├── 热泵、PTC 与冷却液回路网络
                    └── 用于热管理和能耗控制的 TD3 Agent
```

## 环境要求

### MATLAB

- MATLAB R2024b Update 6 或兼容版本
- Simulink
- Simscape
- Simscape Fluids

### Python

建议使用 Python 3.9 或 3.10，因为 TensorFlow 的版本兼容性相对严格。

在仓库根目录安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-python.txt
```

## 快速开始

### 验证 Simulink 模型

```matlab
cd matlab/vehicle_thermal_management
evtm_setup
verify_models(1)
```

运行短时仿真：

```matlab
outCooling = run_cooling(10);
outHeating = run_heating(10);
```

### 运行动力总成 PENN 评估

```bash
cd python/powertrain_penn
python Test_powertrain.py
```

训练当前保留的默认训练脚本：

```bash
python DL_main_11.py
```

### 运行电池 PENN 训练或评估

```bash
cd python/rl_and_battery_penn
python train_build_nn.py
python test2.py
```

### 运行 TD3 热管理控制训练

```bash
cd python/rl_and_battery_penn/RL
python train.py
```

本地冒烟测试时，建议降低 `n_envs`、`total_timesteps`，并在没有 GPU 时将设备从 CUDA 改为 CPU。

## 数据与模型资产

本仓库仅保留轻量且必要的资产：

- 电机效率 map：`python/**/MAP/*.csv` 和 `python/rl_and_battery_penn/RL/*motor_*eff.csv`
- 工况和 COP 表：`python/rl_and_battery_penn/RL/CLTC_WLTC.csv`、`COP*.xlsx`
- 默认模型文件：
  - `python/powertrain_penn/NNmodel/physics_informed_powertrain_model_6.keras`
  - `python/rl_and_battery_penn/all_physics_informed_battery_model_sequential12.keras`
- MATLAB 验证工作簿：`matlab/vehicle_thermal_management/results/热管理模型验证_中文表头.xlsx`

以下资产有意排除：

- 大体积训练/测试数据，例如 `Train_data/*_win_*`、`Test_data/` 和 `taotrain/`
- 训练日志、TensorBoard 输出、replay buffer、生成图片和评估表格
- 历史或重复模型 checkpoint
- MATLAB 生成缓存，例如 `slprj/`、`.slxc` 和 autosave 文件

## 可复现性说明

- 部分历史脚本可能仍包含硬编码路径或依赖当前工作目录。
- 训练脚本可能需要 Git 仓库未包含的外部数据集。
- RL 训练默认配置面向高并发实验，本地验证时应降低规模。
- 使用 MATLAB 模型需要具备相应 MathWorks 产品的有效许可证。

## 后续计划

面向更标准的开源研究项目，后续计划包括：

- 引入统一的 Python package 结构。
- 将训练和评估参数迁移到 YAML 或 JSON 配置文件。
- 增加 PENN 推理和 RL 环境 reset/step 的冒烟测试。
- 用显式 CLI 参数替代硬编码路径。
- 在公开数据集可用时提供下载和 checksum 脚本。
- 提供 benchmark 脚本和预期指标说明。

## 贡献

欢迎通过 issue 和 merge request 贡献改进。提交内容建议包括：

- 清晰的问题描述和解决方案。
- 可复现的训练、评估或验证命令。
- 当公开 API、数据路径或资产策略变化时同步更新文档。

请不要提交生成数据、训练日志、checkpoint 或本地实验输出。

## 版权与许可证

除非另有说明：

- 软件源代码 Copyright (c) 2026 Xiaomi Corporation，使用 MIT License。见 `LICENSE`。
- 数据文件、模型权重、map 和验证工作簿 Copyright (c) 2026 Xiaomi Corporation，按 Creative Commons Attribution-NonCommercial 4.0 International（CC BY-NC 4.0）授权用于非商业研究。见 `DATA_LICENSE.md`。
- MathWorks 来源或派生的 Simulink 资产保留其原始第三方许可约束，不由本仓库重新授权。见 `matlab/vehicle_thermal_management/NOTICE.md`。

以上许可证摘要仅为便于理解；实际授权以许可证文件和第三方 notice 为准。

## 引用

如果在学术或技术工作中使用本仓库，请按如下方式引用：

```text
Xiaomi Corporation. Vehicle Power Control: Vehicle Thermal Management,
Powertrain/Battery PENN Models, and RL Thermal Control. 2026.
```
