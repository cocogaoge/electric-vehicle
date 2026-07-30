# Powertrain PENN Module

本模块实现动力总成物理增强神经网络，用于在保留车辆纵向动力学、电机效率 map、阻力模型和冷却液能量守恒的基础上，通过神经网络修正效率、发热和冷却出口温度等关键量。

## Scope

模块主要面向三个任务：

- 训练动力总成 PENN/PINN 模型。
- 使用已训练模型评估电机效率、功率、发热和冷却液出口温度。
- 为上层热管理控制环境提供轻量级动力总成代理模型。

当前仓库只保留代码、效率 map、文件清单和一个默认模型。批量训练样本、历史训练结果、loss 曲线、评估图片和多版本 checkpoint 已从 Git 中移除。

## Key Files

| File | Purpose |
| --- | --- |
| `powertrain.py` | 核心一步状态更新，包含 TensorFlow 和 NumPy 两套实现 |
| `DL_main_11.py` | 当前保留的 PENN 训练入口 |
| `Test_powertrain.py` | 默认模型单次评估入口 |
| `Test_powertrain_all.py` | 多模型对比评估入口，适合扩展实验 |
| `read_data.py` | 训练/验证数据读取与窗口化处理 |
| `read_eta_map_rpm.py` | 电机效率 map 读取 |
| `MAP/` | 前后电机驱动/制动效率 map |
| `NNmodel/physics_informed_powertrain_model_6.keras` | 当前默认保留模型 |
| `Train_NN_model/` | MLP、LSTM、GRU、Transformer、PINN 等对比实验脚本 |
| `Train_data/*.txt` | 训练/验证文件清单；实际批量数据需从外部数据源补齐 |

## Model Interface

`powertrain.py` 提供两类接口：

- `powertrain_step`：TensorFlow 版本，适合训练和可微计算。
- `powertrain_step_np`：NumPy 版本，适合快速验证和非训练环境调用。

核心输入包括电池电压、车速、坡度、前后电机入口温度、冷却液流量、AGS 开度、目标车速、制动压力、前后电机扭矩和转速，以及神经网络输出的物理修正参数。

核心输出包括车速、前后电机电功率、Pack 总功率、前后电机冷却液出口温度，以及前后电机扭矩和转速状态。

## Quick Start

建议在仓库根目录创建虚拟环境并安装统一依赖：

```bash
cd /Users/xionganbin/output/xiaomi-penn-code-merge/merged
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-python.txt
```

运行默认模型测试：

```bash
cd python/powertrain_penn
python Test_powertrain.py
```

训练当前保留版本：

```bash
python DL_main_11.py
```

## Data and Artifact Policy

已从 Git 移除的内容包括：

- `Train_data/*_win_*`：窗口化训练样本。
- `Test_data/`、`Test_data_best_perfomence/`：测试样本和历史最佳结果样本。
- `NNmodel/Model_loss/`：训练 loss 记录。
- 多版本 `physics_informed_powertrain_model*.keras`：历史模型 checkpoint。
- `DL_main_1.py` 到 `DL_main_10.py`：早期训练脚本变体。

如需复现实验，应从外部数据集管理系统或对象存储恢复训练/测试样本，再按 `Train_data/*.txt` 的文件清单修正路径。

## Known Gaps

- 部分脚本仍包含作者本机路径或依赖当前工作目录，正式工程化前应改为显式配置。
- `Train_NN_model/` 是对比实验脚本集合，尚未整理为统一 CLI。
- 当前模块尚未与 `rl_and_battery_penn/RL/thermalvehicle.py` 做 API 级整合。
