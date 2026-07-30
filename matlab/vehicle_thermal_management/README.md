# 电动汽车热管理 XM 模型包（D 盘最终版）

本包以 `D:\Matlab\work` 中的两份 SLX 为最终源模型，包含制冷、制热模型及共同运行依赖。

## 数据来源与结果位置

| 内容 | 位置 | 说明 |
| --- | --- | --- |
| 最终源模型 | `D:\Matlab\work\ElectricVehicleThermalManagement_XM_cooling.slx`、`D:\Matlab\work\ElectricVehicleThermalManagement_XM_heating.slx` | 本仓库中的两份同名 SLX 是交付副本，文件校验值见 `SOURCE_SHA256.txt` |
| 车速场景数据 | `ElectricVehicleThermalManagementVehicleSpeed.mat` | Signal Editor 数据；包含 `DriveCycle` 和 `ZeroSpeed` 场景，当前两份模型均选用 `ZeroSpeed`，活动信号为 `speed`，单位为 km/h |
| 初始状态及部件参数 | `ElectricVehicleThermalManagementParameters.m` | 两份模型的 Model Workspace 均以该脚本作为数据源 |
| 环境、空调及乘员工况 | 两份 SLX 的 `Scenario` 子系统 | 可使用 `ElectricVehicleThermalManagementScenario.m` 切换预设工况；调用会覆盖部分当前设置 |
| 仿真结果 | MATLAB 工作区中的 `outCooling`、`outHeating` | 类型为 `Simulink.SimulationOutput`；默认只保存在内存，不会自动生成结果文件 |
| 验证结果 | `verify_models` 返回值及命令行表格；历史记录见 `VALIDATION.md` | 字段为 `Model`、`StopTime`、`ElapsedSeconds`、`Status`；现有验证记录只保存通过/失败结论，不包含完整时序数据 |
| 验证数据与 COP 汇总 | `results/热管理模型验证_中文表头.xlsx` | 包含 OHX、Evap、Chiller、Compressor 的实验/模拟对比数据，以及 `COP-Heating` 制热 COP 表 |

数据血缘、当前工况、结果保存方法以及完整字段含义见 [`DATA_AND_RESULTS.md`](DATA_AND_RESULTS.md)。

## 环境要求

- MATLAB R2024b Update 6 或兼容版本
- Simulink
- Simscape
- Simscape Fluids

## 快速验证

在 MATLAB 中把当前文件夹切换到本目录，然后运行：

```matlab
evtm_setup
verify_models(1)
```

## 运行模型

使用模型自身保存的终止时间：

```matlab
outCooling = run_cooling();
outHeating = run_heating();
```

指定短时仿真终止时间：

```matlab
outCooling = run_cooling(10);
outHeating = run_heating(10);
```

关键计算结果位于返回对象中。例如：

```matlab
outCooling.who
outCooling.Q_OHX.Time
outCooling.Q_OHX.Data
outHeating.Power_comp.Data
```

如需把结果交付给其他人，请显式保存到统一的 `results` 目录：

```matlab
projectDir = evtm_setup();
resultsDir = fullfile(projectDir, 'results');
if ~isfolder(resultsDir), mkdir(resultsDir); end

outCooling = run_cooling();
outHeating = run_heating();
save(fullfile(resultsDir, 'cooling_result.mat'), 'outCooling', '-v7.3');
save(fullfile(resultsDir, 'heating_result.mat'), 'outHeating', '-v7.3');
```

> 当前仓库已包含验证数据和 COP 汇总 Excel，但未包含上述原始 `Simulink.SimulationOutput` MAT 文件。模型默认关闭“记录到文件”，因此配置中出现的 `out.mat` 只是候选文件名。

如需在 Simulink 界面中查看，先运行 `evtm_setup`，再执行：

```matlab
open_system('ElectricVehicleThermalManagement_XM_cooling')
open_system('ElectricVehicleThermalManagement_XM_heating')
```

## 已确认的工况

- 制冷模型：环境温度 55 °C，AC 开，保存的终止时间 3600 s。
- 制热模型：环境温度 -10 °C，AC 关，保存的终止时间 1800 s。
- 两个模型的 Signal Editor 均使用 `ZeroSpeed`，数据来自 `ElectricVehicleThermalManagementVehicleSpeed.mat`。

## 文件说明

- `ElectricVehicleThermalManagement_XM_cooling.slx`：D 盘制冷源模型。
- `ElectricVehicleThermalManagement_XM_heating.slx`：D 盘制热源模型。
- `ElectricVehicleThermalManagementVehicleSpeed.mat`：共同车速场景数据。
- `ElectricVehicleThermalManagementParameters.m`：共同模型工作区参数。
- `ElectricVehicleThermalManagementScenario.m`：可选官方工况切换函数，不会自动执行；调用后会覆盖模型中部分当前工况设置。
- `evtm_setup.m`：检查文件和产品依赖，并加入当前 MATLAB 路径。
- `run_cooling.m`、`run_heating.m`：推荐仿真入口。
- `verify_models.m`：对两模型进行短时验证。
- `DATA_AND_RESULTS.md`：数据来源、数据流、结果位置及完整字段字典。
- `results/热管理模型验证_中文表头.xlsx`：全部模型验证数据及制热 COP 汇总表。
- `SOURCE_SHA256.txt`：源文件完整性校验值。

## 未包含内容

`.slxc`、`.slx.autosave`、`slprj/`、代码生成目录和原始仿真输出 MAT 均未打包；验证数据和 COP 汇总结果已收录在 `results/热管理模型验证_中文表头.xlsx`。

两个源模型仍会报告若干未匹配 Goto/From 标签警告，但已确认这些警告不阻止短时仿真完成。详见 `VALIDATION.md`。

## 来源与许可

模型基于 MathWorks R2024b Electric Vehicle Thermal Management 示例改造。使用和再分发前请阅读 `NOTICE.md`，并确保使用者拥有所需 MathWorks 产品许可。
