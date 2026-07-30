# 车辆能量管理

[English](README.md)

Vehicle Energy Management 是一个面向电动汽车研究的可复现开源仓库，包含动力总成
物理增强神经网络（PENN）、电池电热 PENN、热泵性能 Map 查询，以及基于强化学习的热管理
和能量控制。仓库同时提供一组少量、已脱敏的公开数据，因此代码不依赖私有路径或外部标定
文件即可完成验证与冒烟运行。

> 本项目仅用于研究，不是量产车辆控制软件，不得用于车辆实装或安全关键决策。

## 项目内容

| 模块 | 目录 | 功能 | 主要入口 |
| --- | --- | --- | --- |
| 动力总成 PENN | `powertrain_penn/` | 结合整车动力学、电机效率、损耗和冷却液能量平衡，预测前后电机功率、总功率和冷却液出口温度 | `powertrain_penn/scripts/train_penn.py` |
| 电池 PENN | `battery_penn/` | 结合一阶等效电路与集中参数热模型，递推预测电压、温度、冷却液出口温度和 SOC | `battery_penn/scripts/train_penn.py` |
| 热泵 Map | `heat_pump/` | 对制热和制冷 COP Map 进行双线性插值，并计算压缩机电功率 | `heat_pump/run_cop.py` |
| 强化学习 | `reinforcement_learning/` | 使用 TD3 联合控制前后轴扭矩分配、冷却拓扑、流量、热泵热功率和 PTC 功率 | `reinforcement_learning/train_td3.py` |

热泵 Excel Map 由 MATLAB/Simulink 整车热管理参考模型生成。由于 Simulink 模型受到独立
第三方许可约束，本仓库只发布生成后的 Map，不发布该模型本体。

## 目录结构

```text
.
|-- README.md / README_zh-CN.md
|-- LICENSE / DATA_LICENSE.md / NOTICE.md
|-- data/
|   |-- public_dataset_10k/
|   |   |-- battery/{train,val,test}/
|   |   |-- powertrain/{train,val,test}/
|   |   |-- COP_agent_heating.xlsx
|   |   `-- COP_agent_cooling.xlsx
|   `-- model_inputs/
|       |-- powertrain_motor_maps/
|       `-- reinforcement_learning/
|-- powertrain_penn/
|-- battery_penn/
|-- heat_pump/
|-- reinforcement_learning/
`-- scripts/
```

所有模块统一读取根目录下的 `data/`，不再在各模块中复制数据。
`data/model_inputs/powertrain_motor_maps/` 中的四张效率图逐字节复制自
`powertrain_model`；`data/model_inputs/reinforcement_learning/` 中的
`CLTC_WLTC.csv` 和四张效率图逐字节复制自 `rl_and_battery_penn`。仓库不再根据公开
powertrain 数据生成这些文件。来源和校验和见
[data/model_inputs/README.md](data/model_inputs/README.md)（英文）。

## 环境安装

PENN 推荐使用 Python 3.9 与 TensorFlow 2.10；RL 可使用 Python 3.9 或 3.10。

安装全部依赖：

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows PowerShell 激活命令：

```powershell
.venv\Scripts\Activate.ps1
```

## 快速开始

除非特别说明，下列命令都从仓库根目录运行。

### 1. 验证整个仓库

```bash
python scripts/validate_repository.py
```

该命令会检查 20 个公开 CSV 的 schema、行数、允许的缺失值、两张 COP Map、模型数据
loader、派生效率图、驾驶循环和校验和。成功时最后一行是：

```text
Repository validation passed.
```

### 2. 检查原始模型输入

仓库保留两套来源明确的原始效率图。前三张图在两个源项目中完全一致，但后电机制动效率图
不同，因此 powertrain 和 RL 分别读取各自源项目中的版本。RL 驾驶循环保留原始
`CLTC_WLTC.csv` 无表头格式，由 loader 直接兼容，不会重写文件。

### 3. 查询热泵性能

制热：

```bash
python heat_pump/run_cop.py --ambient -10 --thermal-power 800
```

制冷：

```bash
python heat_pump/run_cop.py --ambient 35 --thermal-power -5000
```

热功率为正表示制热，为负表示制冷；输出电功率始终为非负耗电功率。

### 4. 动力总成 PENN 冒烟训练

```bash
cd powertrain_penn
python scripts/train_penn.py --epochs 1 --max-train-files 1 --max-val-files 1 --save-prefix smoke_powertrain
```

完整公开数据训练：

```bash
python scripts/train_penn.py --epochs 10 --seed 40
```

### 5. 电池 PENN 冒烟训练

```bash
cd battery_penn
python scripts/train_penn.py --stage short --epochs 1 --max-train-files 1 --max-steps-per-file 20 --save-prefix smoke_battery
```

两阶段训练：

```bash
python scripts/train_penn.py --stage short_then_long --short-epochs 10 --long-epochs 50 --seed 40
```

### 6. RL 环境验证和训练

回到仓库根目录：

```bash
python reinforcement_learning/train_td3.py --check-only --ambient -10
```

短联调：

```bash
python reinforcement_learning/train_td3.py --ambient -10 --total-timesteps 10000
```

研究规模训练：

```bash
python reinforcement_learning/train_td3.py \
  --ambient -10 \
  --total-timesteps 2000000 \
  --output-dir reinforcement_learning/outputs/low_temperature
```

## 公开数据

`public_dataset_10k` v1.0.0 是少量脱敏连续时序片段：

| 数据域 | 训练集 | 验证集 | 测试集 | 列数 |
| --- | ---: | ---: | ---: | ---: |
| 电池 | 1,936 行 | 3,607 行 | 1,985 行 | 15 |
| 动力总成 | 2,300 行 | 949 行 | 1,000 行 | 35 |
| 合计 | 4,236 行 | 4,556 行 | 2,985 行 | — |

电池数据的冷却液入口温度、出口温度和泵流量存在少量连续缺失；loader 会在单个连续片段
内部先前向填充、再后向填充。完整数据说明、字段、脱敏方式和局限性见
[data/README.md](data/README.md)（英文）。

## 可复现性

- 所有输入文件按文件名排序。
- 默认随机种子为 `40`。
- 所有路径都相对仓库根目录解析。
- 训练模型、日志和图片不会进入 Git。
- 电池 PENN 中 SOC 使用 `0–100` 百分比，RL 电池模型中 SOC 使用 `0–1` 比例。
- 不发布预训练权重，运行训练脚本后会在对应模块的 `outputs/` 中生成。

## 已知限制

- 公开数据量较小，只适合复现、教学和冒烟测试，不能支撑量产模型精度或泛化结论。
- 部分信号单位依据现有领域信息解释；安全关键用途必须回到原始信号字典确认。
- 电机效率图和 CLTC/WLTC 循环保持源项目原始内容；本仓库未独立验证其标定覆盖范围和
  适用性。
- RL 中的降阶对象是实验环境，不是经过验证的数字孪生。
- 仓库不包含生成 COP Map 的第三方 Simulink 源模型。

## 贡献、引用与许可

贡献要求见 [CONTRIBUTING.md](CONTRIBUTING.md)，引用信息见
[CITATION.cff](CITATION.cff)。

- 代码和文档：MIT License，见 [LICENSE](LICENSE)。
- 公开 CSV、COP 工作簿、报告和派生 Map：CC BY-NC 4.0，见
  [DATA_LICENSE.md](DATA_LICENSE.md)。
- 第三方来源与说明：见 [NOTICE.md](NOTICE.md)。

许可证文件和声明正文优先于本页摘要。
