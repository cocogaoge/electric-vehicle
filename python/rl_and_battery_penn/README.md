# Battery PENN and RL Thermal Control Module

本模块包含电池物理增强神经网络、整车热管理强化学习环境，以及基于 TD3 的热管理/能耗控制训练脚本。它是当前仓库中连接代理模型和控制策略的 Python 侧核心模块。

## Scope

模块覆盖两条主线：

- Battery PENN：基于 ECM 和热模型的电池可微代理模型，用于预测 SOC、电压、电芯温度和冷却液出口温度。
- RL Control：基于 `gymnasium` 和 `stable-baselines3` 的热管理控制环境，训练 Agent 调节 PTC、热泵、回路模式、冷却液流量和前后扭矩分配。

当前仓库只保留代码、必要 map/COP 表和一个默认电池模型。批量训练数据、TD3 checkpoint、replay buffer、TensorBoard 日志、评估图片、测试 Excel 和历史模型已从 Git 中移除。

## Directory Layout

```text
.
├── battery.py                         # pandas/NumPy 电池一步更新实现
├── tf_battery.py                      # TensorFlow 可微电池模型
├── pytorch_battery.py                 # PyTorch 电池模型实验实现
├── build_nn4.py                       # 当前保留的电池模型构建脚本
├── train_build_nn.py                  # 电池 PENN 训练入口
├── test.py / test2.py / test_nn.py    # 电池模型测试脚本
├── all_physics_informed_battery_model_sequential12.keras
└── RL/
    ├── env.py                         # ThermoDriveEnv 强化学习环境
    ├── thermalvehicle.py              # 整车动力学、热泵、电机和电池热模型
    ├── train.py                       # TD3 训练入口
    ├── test.py                        # 策略评估入口
    ├── rule_based.py                  # 规则控制基线
    ├── rule_based_test.py             # 规则控制测试
    ├── CLTC_WLTC.csv                  # 工况数据
    ├── COP*.xlsx                      # 热泵/COP 表
    └── *motor_*eff.csv                # 前后电机效率 map
```

## Battery PENN

电池模型采用 ECM + 热模型结构：

- 电状态：SOC、OCV、欧姆内阻、极化电压。
- 热状态：电芯温度、冷却液入口/出口温度。
- 神经网络修正：`Rom`、`Rp`、`Cp`、OCV bias、换热参数等。
- 物理约束：SOC 积分、电压方程、RC 极化、产热和冷却液能量平衡。

默认保留模型：

```text
all_physics_informed_battery_model_sequential12.keras
```

训练入口：

```bash
cd python/rl_and_battery_penn
python train_build_nn.py
```

测试入口：

```bash
python test2.py
```

## RL Control

强化学习环境位于 `RL/env.py`，环境类为 `ThermoDriveEnv`。底层车辆和热系统计算集中在 `RL/thermalvehicle.py`。

动作空间为 5 维连续动作：

1. PTC 功率命令。
2. 热泵换热命令。
3. 冷却液回路模式，映射为 1 到 4。
4. 冷却液总流量。
5. 前后扭矩分配比例。

观测量包括车速误差、实际/参考车速、SOC、电池温度、电池入口/出口温度、前后电机温度、回路模式、流量、前后电机扭矩和功率。

奖励函数主要由电池温度偏差、总电功率能耗和模式切换惩罚组成。

训练入口：

```bash
cd python/rl_and_battery_penn/RL
python train.py
```

策略评估入口：

```bash
python test.py
```

规则基线：

```bash
python rule_based_test.py
```

## Runtime Notes

- `RL/train.py` 默认面向高并发训练，`n_envs` 和 `total_timesteps` 较大，本地调试建议先降到小规模。
- 默认设备可能使用 CUDA，无 GPU 环境需改为 CPU。
- 部分历史脚本仍可能包含硬编码路径或隐式依赖当前工作目录，正式运行前需要做路径配置化。
- TD3 训练会生成 `runs_td3/`，该目录已加入 `.gitignore`，不应提交。

## Data and Artifact Policy

已从 Git 移除的内容包括：

- `taotrain/`：电池训练/测试样本。
- `RL/runs_td3/`：TD3 checkpoint、replay buffer、TensorBoard 和评估日志。
- `results*`、`resultsNNandPENN/`、`plot_results/`：历史评估输出。
- `expert_*_results*.png`、`xm*_results*.png`、`test_xm*.xlsx`：策略测试图片和测试表。
- `build_nn.py` 到 `build_nn3.py`、若干早期 RL train/env 变体：已被当前入口替代。
- 历史 `.keras`、`.pth`、`.pkl` 模型文件：仅保留当前默认模型。

后续如需复现实验，建议将训练数据和模型 checkpoint 放入外部数据/模型资产系统，并通过配置文件显式引用。
