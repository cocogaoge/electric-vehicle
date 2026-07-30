# 数据来源、计算结果与字段字典

本文用于说明电动汽车热管理模型的数据从哪里来、如何进入模型、计算后结果在哪里，以及交接时需要关注的字段含义。

## 1. 数据血缘

```text
D:\Matlab\work 中的最终 SLX
        + 车速场景 MAT
        + 参数定义脚本
        + SLX 内 Scenario 工况常量
                    |
                    v
        run_cooling / run_heating
                    |
                    v
 Simulink.SimulationOutput（MATLAB 内存）
                    |
                    +-- Q_OHX / Q_Chiller / Q_Evap / Power_comp
                    |
                    +-- 用户显式 save 后生成 results/*.mat

 已完成的模型验证与 COP 汇总
                    |
                    +-- results/热管理模型验证_中文表头.xlsx
```

### 1.1 源模型

- 制冷最终源文件：`D:\Matlab\work\ElectricVehicleThermalManagement_XM_cooling.slx`。
- 制热最终源文件：`D:\Matlab\work\ElectricVehicleThermalManagement_XM_heating.slx`。
- 仓库中的同名 SLX 是上述文件的交付副本；完整性校验值见 `SOURCE_SHA256.txt`。
- 模型基于 MathWorks R2024b Electric Vehicle Thermal Management 示例改造，许可说明见 `NOTICE.md`。

### 1.2 输入数据

| 输入类别 | 仓库位置 | 模型加载位置 | 说明 |
| --- | --- | --- | --- |
| 车速时序 | `ElectricVehicleThermalManagementVehicleSpeed.mat` | `Scenario/Vehicle Speed [km/hr]` Signal Editor | Signal Editor MAT；场景为 `DriveCycle`、`ZeroSpeed`，活动信号为 `speed` |
| 初始状态 | `ElectricVehicleThermalManagementParameters.m` | Model Workspace | 驾驶舱、冷却液、制冷剂和电池初始状态 |
| 部件参数 | `ElectricVehicleThermalManagementParameters.m` | Model Workspace | 管路、泵、压缩机、换热器和电池参数及派生几何量 |
| 当前工况 | 两份 SLX 的 `Scenario` 子系统 | Constant 块和 Signal Editor | 环境压力/温度/湿度、CO2、设定温度、空调、内循环、乘员数和车速场景 |
| 可选预设工况 | `ElectricVehicleThermalManagementScenario.m` | 对已打开模型执行 | `drive cycle`、`cool down`、`cold weather`；执行后会覆盖部分 SLX 当前值和 Model Workspace 初始值 |
| 仿真时长 | `run_cooling(stopTime)`、`run_heating(stopTime)` | `Simulink.SimulationInput` | 不传参时使用模型保存值；传参时 `stopTime` 单位为秒 |

> `ElectricVehicleThermalManagementVehicleSpeed.mat` 是 MATLAB v5 MAT 文件，内部采用 Signal Editor/MCOS 数据结构，不应把它当作普通顶层数值变量表。业务字段是场景名称、时间轴以及 `speed` 信号。

## 2. 当前交付模型的工况

| 字段 | 制冷模型 | 制热模型 | 单位/取值 |
| --- | ---: | ---: | --- |
| `ActiveScenario` | `ZeroSpeed` | `ZeroSpeed` | Signal Editor 场景 |
| `speed` | 0 | 0 | km/h；随场景时间轴变化，当前为零车速场景 |
| `p_env` | 0.101325 | 0.101325 | MPa |
| `T_env` | 55 | -10 | °C |
| `RH_env` | 0.5 | 0.5 | 0–1，相对湿度 |
| `CO2_env` | 4e-4 | 4e-4 | 摩尔分数 |
| `T_setpoint` | 21 | 21 | °C |
| `ac_onoff` | 1 | 0 | 1=开，0=关 |
| `recirc_onoff` | 1 | 1 | 1=内循环，0=外循环 |
| `N_occupant` | 1 | 1 | 人 |
| 模型保存的停止时间 | 3600 | 1800 | s |

模型工作区默认从 `ElectricVehicleThermalManagementParameters.m` 重新初始化，所以未调用工况切换函数时，初始温度等 Model Workspace 字段以该脚本中的默认值为准；它们不一定等于 `T_env`。

## 3. 计算结果在哪里

### 3.1 默认位置：MATLAB 内存

```matlab
outCooling = run_cooling();
outHeating = run_heating();
```

`outCooling` 和 `outHeating` 是 `Simulink.SimulationOutput`。模型中的 To Workspace 块以 `timeseries` 格式把下列关键结果放入返回对象：

| 结果字段 | 制冷 | 制热 | 类型 | 单位 | 含义/计算口径 |
| --- | :---: | :---: | --- | --- | --- |
| `Q_OHX` | 是 | 否 | `timeseries` | W | 制冷模型外部换热器/冷凝器净换热率，模型口径为 `Phi_cond_in - Phi_cond_out` |
| `Q_Chiller` | 是 | 是 | `timeseries` | W | Chiller 净换热率，模型口径为 `Phi_chiller_out - Phi_chiller_in` |
| `Q_Evap` | 是 | 是 | `timeseries` | W | 蒸发器净换热率，模型口径为 `Phi_evap_out - Phi_evap_in` |
| `Power_comp` | 是 | 是 | `timeseries` | W | 压缩机输入功率；来自压缩机子系统效率换算后的功率信号 |

每个 `timeseries` 的主要字段如下：

| 子字段 | 含义 | 单位 |
| --- | --- | --- |
| `.Time` | 仿真时间轴 | s |
| `.Data` | 对应时刻的结果值 | 由父字段决定；上述四项均为 W |

查看返回对象实际包含的变量：

```matlab
outCooling.who
outHeating.who
```

### 3.2 已有验证数据与 COP 结果

仓库中的 `results/热管理模型验证_中文表头.xlsx` 是已完成的模型验证数据和 COP 汇总交付物。该文件由项目人员提供，不是 `run_cooling`、`run_heating` 或 `verify_models` 自动生成。

| 工作表 | 数据范围 | 内容 | 数据规模 |
| --- | --- | --- | --- |
| `OHX（Condenser)` | `A1:AA8` | OHX/冷凝器制冷剂侧、空气侧和换热量的实验值、模拟值及相对误差 | 4 个工况 |
| `Evap` | `A1:S10` | 蒸发器制冷剂侧、空气侧和换热量的实验值、模拟值及相对误差 | 6 个工况 |
| `Chiller` | `A1:P9` | Chiller 制冷剂侧、冷却液侧和换热量的实验值、模拟值及相对误差 | 5 个工况 |
| `Compressor` | `A1:F23` | 压缩机出口温度、功率的实验值、模拟值及相对误差 | 20 组验证数据，另含汇总行 |
| `COP-Heating` | `A1:V7` | 制热 COP 工况矩阵 | 6 个 `T` 工况 × 21 个 `Q` 工况，共 126 个 COP 值 |

`COP-Heating` 字段说明：

| 字段 | 含义 | 备注 |
| --- | --- | --- |
| `COP` | 行工况标识列 | 行值为 `温度_-20℃`、`温度_-15℃`、`温度_-10℃`、`温度_-5℃`、`温度_0℃`、`温度_5℃` |
| `热负荷_0`–`热负荷_-1000w` | 列工况标识 | 热负荷单位为 W，以 -50 W 为步长，从 0 W 到 -1000 W |
| 数据区 `B2:V7` | 制热 COP 结果 | COP 为无量纲 |

文件 SHA-256：`ed11e17cb2a9c64a9f26749950643ae3b5b160628d481aec761a4a5f68dfb3fd`。

### 3.3 原始仿真对象落盘位置：`results` 目录

模型默认关闭“记录到文件”，因此仿真结束后不会自动生成 `out.mat`。如需交付计算完成的数据，统一保存为：

- `results/cooling_result.mat`
- `results/heating_result.mat`

```matlab
projectDir = evtm_setup();
resultsDir = fullfile(projectDir, 'results');
if ~isfolder(resultsDir), mkdir(resultsDir); end

outCooling = run_cooling();
outHeating = run_heating();
save(fullfile(resultsDir, 'cooling_result.mat'), 'outCooling', '-v7.3');
save(fullfile(resultsDir, 'heating_result.mat'), 'outHeating', '-v7.3');
```

仓库已包含上述验证/COP Excel，但未包含完整 `Simulink.SimulationOutput` MAT 文件。

### 3.4 Scope 中可查看但默认未单独落盘的结果

根模型 Scope 的 `Measurements` 总线包含以下通道。它们用于交互查看；除 3.1 节列出的 To Workspace 字段外，不应假定所有通道都已进入返回对象或结果 MAT。

| 通道组 | 字段/显示名 | 单位 | 含义 |
| --- | --- | --- | --- |
| Vehicle Speed | `v_vehicle` / `Measurements/speed` | km/h | 车辆速度 |
| Cabin Temperature | `T_cabin_cold`（制冷）或 `T_cabin_hot`（制热） | °C | 驾驶舱空气温度 |
| Cabin Temperature | `T_env` | °C | 环境温度 |
| Cabin Temperature | `T_setpoint` | °C | 驾驶舱目标温度 |
| Valve Commands | `cmd_parallel_serial` | 0–1 | 冷却回路并联/串联模式命令 |
| Valve Commands | `cmd_chiller_bypass` | 0–1 | Chiller 旁通阀命令 |
| Valve Commands | `cmd_rad_bypass` | 0–1 | 散热器旁通阀命令 |
| Heat Flow Rates | Batteries | W | 电池回路净热流，`Phi_battery_out - Phi_battery_in` |
| Heat Flow Rates | Motor | W | 电机回路净热流，`Phi_motor_out - Phi_motor_in` |
| Heat Flow Rates | Condenser | W | 冷凝器净热流，`Phi_cond_in - Phi_cond_out` |
| Heat Flow Rates | Chiller | W | Chiller 净热流，`Phi_chiller_out - Phi_chiller_in` |
| Heat Flow Rates | Evaporator | W | 蒸发器净热流，`Phi_evap_out - Phi_evap_in` |
| Heat Flow Rates | Radiator | W | 散热器净热流，`Phi_rad_in - Phi_rad_out` |
| Component Temperatures | `T_battery1`–`T_battery4` 的最小值 | °C | Scope 中显示的电池温度 |
| Component Temperatures | `T_dcdc` | °C | DC/DC 变换器温度 |
| Component Temperatures | `T_charger` | °C | 充电机温度 |
| Component Temperatures | `T_motor` | °C | 电机温度 |
| Component Temperatures | `T_inverter` | °C | 逆变器温度 |
| Pump and Compressor Commands | `cmd_fan` | 0–1 | 散热器/冷凝器风扇命令 |
| Pump and Compressor Commands | `cmd_comp`（制冷模型） | 0–1 | 压缩机命令 |
| Pump and Compressor Commands | `cmd_motor_pump` | 0–1 | 电机回路泵命令 |
| Pump and Compressor Commands | `cmd_battery_pump` | 0–1 | 电池回路泵命令 |
| Pump and Compressor Commands | `cmd_blower` | 0–1 | 驾驶舱鼓风机命令 |

如需批量分析这些 Scope 通道，应在模型中明确启用信号日志并为信号命名，然后再更新本字段字典。

## 4. 输入与控制字段字典

| 字段 | 单位/取值 | 含义 | 来源 |
| --- | --- | --- | --- |
| `ActiveScenario` | `DriveCycle` / `ZeroSpeed` | Signal Editor 当前车速场景 | 车速 MAT，由 SLX 或工况函数选择 |
| `speed.Time` | s | 车速场景时间轴（Signal Editor 逻辑字段） | 车速 MAT |
| `speed.Data` | km/h | 车速值（Signal Editor 逻辑字段） | 车速 MAT |
| `p_env` | MPa | 环境绝对压力 | SLX `Scenario/Pressure [MPa]` |
| `T_env` | °C | 环境温度 | SLX `Scenario/Temperature [degC]` |
| `RH_env` | 0–1 | 环境相对湿度 | SLX `Scenario/Relative Humidity` |
| `CO2_env` | 摩尔分数 | 环境 CO2 摩尔分数 | SLX `Scenario/CO2 Fraction` |
| `T_setpoint` | °C | 驾驶舱空调目标温度 | SLX `Scenario/Temperature Setpoint [degC]` |
| `ac_onoff` | 0/1 | 空调关闭/开启 | SLX `Scenario/AC On/Off` |
| `recirc_onoff` | 0/1 | 外循环/内循环 | SLX `Scenario/Recirculation On/Off` |
| `N_occupant` | 人 | 驾驶舱乘员数 | SLX `Scenario/Number of Occupants` |
| `stopTime` | s | 仿真停止时间；可覆盖模型保存值 | `run_cooling`、`run_heating` 入参 |
| `I_battery` | A | Power Demand 子系统计算的电池电流负载 | 由车速和功率需求派生 |
| `Q_inverter` | W | 逆变器发热负载 | Power Demand 子系统派生 |
| `Q_motor` | W | 电机发热负载 | Power Demand 子系统派生 |
| `Q_charger` | W | 充电机发热负载 | Power Demand 子系统派生 |
| `Q_dcdc` | W | DC/DC 变换器发热负载 | Power Demand 子系统派生 |

## 5. 模型参数字段字典

本节所有字段均定义在 `ElectricVehicleThermalManagementParameters.m`，并由两份 SLX 的 Model Workspace 加载。“派生”表示值由同一脚本中的基础几何参数计算得到。

### 5.1 初始状态与驾驶舱

| 字段 | 单位 | 含义 |
| --- | --- | --- |
| `cabin_p_init` | MPa | 驾驶舱空气初始压力 |
| `cabin_T_init` | °C | 驾驶舱空气初始温度 |
| `cabin_RH_init` | 0–1 | 驾驶舱初始相对湿度 |
| `cabin_CO2_init` | 摩尔分数 | 驾驶舱初始 CO2 摩尔分数 |
| `coolant_p_init` | MPa | 冷却液初始压力 |
| `coolant_T_init` | °C | 冷却液初始温度 |
| `refrigerant_p_init` | MPa | 制冷剂初始压力 |
| `refrigerant_alpha_init` | 0–1 | 制冷剂初始汽相空隙率 |
| `battery_T_init` | °C | 电池初始温度 |
| `battery_Qe_init` | A·h | 电池初始电荷亏损量 |
| `cabin_duct_area` | m² | 驾驶舱风道横截面积 |

### 5.2 冷却液与制冷回路

| 字段 | 单位 | 含义 |
| --- | --- | --- |
| `coolant_pipe_D` | m | 冷却液管路直径 |
| `coolant_channel_D` | m | 冷却套流道直径 |
| `coolant_valve_displacement` | m | 冷却液阀最大阀芯位移 |
| `coolant_valve_S_max` | m | 阀完全关闭或打开时的阀芯位置 |
| `coolant_valve_D_ratio_max` | 无量纲 | 最大孔口直径/管径比 |
| `coolant_valve_D_ratio_min` | 无量纲 | 泄漏孔口直径/管径比 |
| `pump_displacement` | L/rev | 冷却液泵排量 |
| `pump_speed_max` | rpm | 冷却液泵最大转速 |
| `coolant_tank_volume` | L | 单个冷却液罐容积 |
| `coolant_tank_area` | m² | 冷却液罐单侧面积 |
| `refrigerant_pipe_D` | m | 制冷剂管路直径 |
| `compressor_displacement` | cm³/rev | 压缩机排量 |
| `compressor_speed_max` | rpm | 压缩机最大转速 |

### 5.3 散热器

| 字段 | 单位 | 含义 |
| --- | --- | --- |
| `radiator_L` | m | 散热器总长度 |
| `radiator_W` | m | 散热器总宽度 |
| `radiator_H` | m | 散热器总高度 |
| `radiator_N_tubes` | 个 | 冷却液管数量 |
| `radiator_tube_H` | m | 单根冷却液管高度 |
| `radiator_fin_spacing` | m | 翅片间距 |
| `radiator_wall_thickness` | m | 材料壁厚 |
| `radiator_wall_conductivity` | W/(m·K) | 材料导热系数 |
| `radiator_gap_H` | m | 冷却液管之间的高度，派生 |
| `radiator_air_area_flow` | m² | 空气流通横截面积，派生 |
| `radiator_air_area_primary` | m² | 一次空气侧换热面积，派生 |
| `radiator_N_fins` | 个 | 翅片总数，派生 |
| `radiator_air_area_fins` | m² | 翅片总表面积，派生 |
| `radiator_tube_Leq` | m | 歧管和分流损失的附加等效管长，派生 |

### 5.4 冷凝器

| 字段 | 单位 | 含义 |
| --- | --- | --- |
| `condenser_L` | m | 冷凝器总长度（模型含两个冷凝器） |
| `condenser_W` | m | 冷凝器总宽度 |
| `condenser_H` | m | 冷凝器总高度 |
| `condenser_N_tubes` | 个 | 制冷剂管数量 |
| `condenser_N_tube_channels` | 个/管 | 每根制冷剂管的通道数 |
| `condenser_tube_H` | m | 单根制冷剂管高度 |
| `condenser_fin_spacing` | m | 翅片间距 |
| `condenser_wall_thickness` | m | 材料壁厚 |
| `condenser_wall_conductivity` | W/(m·K) | 材料导热系数 |
| `condenser_gap_H` | m | 制冷剂管之间的高度，派生 |
| `condenser_air_area_flow` | m² | 空气流通横截面积，派生 |
| `condenser_air_area_primary` | m² | 一次空气侧换热面积，派生 |
| `condenser_N_fins` | 个 | 翅片总数，派生 |
| `condenser_air_area_fins` | m² | 翅片总表面积，派生 |
| `condenser_tube_area_webs` | m² | 制冷剂管内筋总表面积，派生 |
| `condenser_tube_Leq` | m | 歧管、分流和内筋损失的附加等效管长，派生 |

### 5.5 蒸发器

| 字段 | 单位 | 含义 |
| --- | --- | --- |
| `evaporator_L` | m | 蒸发器总长度 |
| `evaporator_W` | m | 蒸发器总宽度 |
| `evaporator_H` | m | 蒸发器总高度 |
| `evaporator_N_tubes` | 个 | 制冷剂管数量 |
| `evaporator_N_tube_channels` | 个/管 | 每根制冷剂管的通道数 |
| `evaporator_tube_H` | m | 单根制冷剂管高度 |
| `evaporator_fin_spacing` | m | 翅片间距 |
| `evaporator_wall_thickness` | m | 材料壁厚 |
| `evaporator_wall_conductivity` | W/(m·K) | 材料导热系数 |
| `evaporator_gap_H` | m | 制冷剂管之间的高度，派生 |
| `evaporator_air_area_flow` | m² | 空气流通横截面积，派生 |
| `evaporator_air_area_primary` | m² | 一次空气侧换热面积，派生 |
| `evaporator_N_fins` | 个 | 翅片总数，派生 |
| `evaporator_air_area_fins` | m² | 翅片总表面积，派生 |
| `evaporator_tube_area_webs` | m² | 制冷剂管内筋总表面积，派生 |
| `evaporator_tube_Leq` | m | 歧管、分流和内筋损失的附加等效管长，派生 |

### 5.6 Chiller

| 字段 | 单位 | 含义 |
| --- | --- | --- |
| `chiller_N_tubes` | 个 | 制冷剂管数量 |
| `chiller_tube_L` | m | 单根制冷剂管长度 |
| `chiller_tube_D` | m | 单根制冷剂管直径 |
| `chiller_wall_thickness` | m | 材料壁厚 |
| `chiller_wall_conductivity` | W/(m·K) | 材料导热系数 |
| `chiller_N_baffles` | 个 | 冷却液折流板数量 |
| `chiller_area_primary` | m² | 主换热表面积，派生 |
| `chiller_area_baffles` | m² | 折流板总表面积，派生 |
| `chiller_tube_Leq` | m | 歧管和分流损失的附加等效管长，派生 |

### 5.7 电池

| 字段 | 单位 | 含义 |
| --- | --- | --- |
| `battery_N_cells` | 个/包 | 每个电池包的电芯数 |
| `battery_cell_mass` | kg | 单体电芯质量 |
| `battery_cell_cp` | J/(kg·K) | 电芯比热容 |
| `battery_SOC_LUT` | 0–1 | SOC 查表断点；源脚本注释中的 `[Ohm]` 与字段含义不一致，本字典按无量纲 SOC 解释 |
| `battery_temperature_LUT` | °C | 电池温度查表断点 |
| `battery_capacity_LUT` | A·h | 随温度变化的电池容量表 |
| `battery_Em_LUT` | V | 开路电压二维表；行为 SOC，列为温度 |
| `battery_R0_LUT` | Ω | 串联内阻二维表；行为 SOC，列为温度 |
| `battery_R1_LUT` | Ω | 一阶 RC 支路电阻二维表；行为 SOC，列为温度 |
| `battery_C1_LUT` | F | 一阶 RC 支路电容二维表；行为 SOC，列为温度 |

## 6. 验证结果字段

`verify_models(stopTime)` 返回结构体数组，并在命令行显示表格：

| 字段 | 类型/单位 | 含义 |
| --- | --- | --- |
| `Model` | 字符串 | 被验证的模型名称 |
| `StopTime` | s | 本次短时验证的停止时间 |
| `ElapsedSeconds` | s | 本机执行该模型验证的墙钟耗时，不是仿真时间 |
| `Status` | 字符串 | 验证状态；当前脚本成功时写入 `passed`，失败时直接抛出异常 |

`VALIDATION.md` 保存的是 2026-07-14 的验证环境、方法和通过结论，不包含上述热流/功率时序结果。完整的部件实验/模拟对比数据和制热 COP 结果位于 `results/热管理模型验证_中文表头.xlsx`。
