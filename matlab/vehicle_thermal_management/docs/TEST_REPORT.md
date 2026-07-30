# 热管理模型验证报告

测试日期：2026-07-30（Asia/Shanghai）

## 1. 测试环境

- Windows 11 专业版，Build 26200
- MATLAB R2024b Update 6
- Simulink R2024b
- Simscape R2024b
- Simscape Fluids R2024b

## 2. 模型和多工况流程验证

| 检查 | 结果 | 说明 |
| --- | --- | --- |
| 8 个 MATLAB 文件 Code Analyzer | 通过 | 0 个问题 |
| `scripts/verify_models.m` / `models/cooling.slx` | 通过 | `verify_models(1)` 可以启动和运行模型 |
| `scripts/verify_models.m` / `models/heating.slx` | 通过 | `verify_models(1)` 可以启动和运行模型 |
| `scripts/run_cooling.m` | 通过 | `run_cooling(10)` 输出包含 `Power_comp,Q_Chiller,Q_Evap,Q_OHX` |
| `scripts/run_heating.m` | 通过 | `run_heating(10)` 输出包含 `Power_comp,Q_Chiller,Q_Evap` |
| 两行 `scripts/run_vehicle_table.m` | 通过 | 生成点表和两张 `COP_candidate_*` |

两行 10 s 流程检查结果：

| 模式 | 环境温度 | 有效换热量 | 压缩机功率 | COP |
| --- | ---: | ---: | ---: | ---: |
| cooling | 55 °C | −7057.92 W | 2147.60 W | 3.28645 |
| heating | −10 °C | 1087.33 W | 421.64 W | 2.57879 |

这些数值只用于验证运行流程、符号和表格导出，不是稳态验收值。

## 3. 最终 COP 表验证

| 文件 | 数据尺寸 | 结构检查 | 结果 |
| --- | ---: | --- | --- |
| `COP_agent_cooling.xlsx` | 7 × 16 | A1 为空，第一行是换热量，第一列是环境温度 | 通过 |
| `COP_agent_heating.xlsx` | 6 × 21 | A1 为空，第一行是换热量，第一列是环境温度 | 通过 |

两张表均无隐藏行列、合并单元格、公式、空 COP 或错误值，坐标轴严格递增。

热管理模型目录中的最终表为：

- `matlab/vehicle_thermal_management/COP_agent_cooling.xlsx`
- `matlab/vehicle_thermal_management/COP_agent_heating.xlsx`

主项目交付副本为：

- `python/data/public_dataset_10k/COP_agent_cooling.xlsx`
- `python/data/public_dataset_10k/COP_agent_heating.xlsx`

主项目目录只是 Excel 文件的交付位置，不是热管理模型的运行依赖。两处对应文件的字节数和 SHA-256 一致。

## 4. 结论

制冷模型、制热模型、单模型短时运行、多工况批处理和最终 COP 表均已通过当前验证。候选 COP 表仍需完成完整工况和稳态物理验证后，才能替换最终接口表。
