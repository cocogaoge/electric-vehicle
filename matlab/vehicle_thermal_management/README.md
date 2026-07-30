# Vehicle Thermal Management Simulink Models

本模块提供车辆热管理系统的 MATLAB/Simulink 高保真模型，用于制冷、制热工况下的系统仿真、PENN 代理模型校验，以及控制策略开发前的数据基准构建。

## Scope

本目录包含两套整车热管理模型：

- `ElectricVehicleThermalManagement_XM_cooling.slx`：制冷工况模型。
- `ElectricVehicleThermalManagement_XM_heating.slx`：制热工况模型。

模型覆盖压缩机、冷凝/蒸发换热、Chiller、电池热管理、乘员舱热负荷以及车速场景输入。当前仓库保留模型运行所需的脚本、参数、场景数据和验证摘要，不保留自动生成缓存、代码生成目录或大体积原始仿真输出。

## Requirements

- MATLAB R2024b Update 6 或兼容版本
- Simulink
- Simscape
- Simscape Fluids

## Key Files

| File | Purpose |
| --- | --- |
| `evtm_setup.m` | 检查依赖、校验关键文件、添加 MATLAB 路径 |
| `run_cooling.m` | 制冷模型推荐运行入口 |
| `run_heating.m` | 制热模型推荐运行入口 |
| `verify_models.m` | 对制冷/制热模型执行短时冒烟验证 |
| `ElectricVehicleThermalManagementParameters.m` | 两套模型共享的部件参数与初始状态 |
| `ElectricVehicleThermalManagementScenario.m` | 可选场景切换脚本，调用后会覆盖模型内部分工况设置 |
| `ElectricVehicleThermalManagementVehicleSpeed.mat` | Signal Editor 车速场景数据 |
| `DATA_AND_RESULTS.md` | 数据来源、字段定义和结果保存说明 |
| `VALIDATION.md` | 已执行验证记录 |
| `results/热管理模型验证_中文表头.xlsx` | 实验/仿真对比数据和制热 COP 汇总 |

## Quick Start

在 MATLAB 中切换到本目录后运行：

```matlab
evtm_setup
verify_models(1)
```

运行完整模型：

```matlab
outCooling = run_cooling();
outHeating = run_heating();
```

指定短时仿真时长：

```matlab
outCooling = run_cooling(10);
outHeating = run_heating(10);
```

打开 Simulink 模型：

```matlab
open_system('ElectricVehicleThermalManagement_XM_cooling')
open_system('ElectricVehicleThermalManagement_XM_heating')
```

## Outputs

`run_cooling` 和 `run_heating` 返回 `Simulink.SimulationOutput` 对象。常用查看方式：

```matlab
outCooling.who
outCooling.Q_OHX.Time
outCooling.Q_OHX.Data
outHeating.Power_comp.Data
```

如需落盘保存，请显式写入 `results/`：

```matlab
projectDir = evtm_setup();
resultsDir = fullfile(projectDir, 'results');
if ~isfolder(resultsDir), mkdir(resultsDir); end

outCooling = run_cooling();
outHeating = run_heating();
save(fullfile(resultsDir, 'cooling_result.mat'), 'outCooling', '-v7.3');
save(fullfile(resultsDir, 'heating_result.mat'), 'outHeating', '-v7.3');
```

## Validated Scenarios

- Cooling：环境温度 55 degC，AC 开，模型保存终止时间 3600 s。
- Heating：环境温度 -10 degC，AC 关，模型保存终止时间 1800 s。
- 两个模型当前均使用 `ZeroSpeed` 场景，活动信号为 `speed`，单位 km/h。

## Notes

- `.slxc`、`.slx.autosave`、`slprj/`、代码生成目录和原始仿真 MAT 文件不纳入 Git。
- 两套模型可能报告未匹配 Goto/From 标签警告；已有短时验证表明这些警告不阻断仿真。
- 模型基于 MathWorks Electric Vehicle Thermal Management 示例改造。使用与再分发前请确认 MathWorks 产品许可，并阅读 `NOTICE.md`。
