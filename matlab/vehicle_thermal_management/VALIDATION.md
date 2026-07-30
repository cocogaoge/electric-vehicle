# 验证记录

验证日期：2026-07-14

源文件：

- `D:\Matlab\work\ElectricVehicleThermalManagement_XM_cooling.slx`
- `D:\Matlab\work\ElectricVehicleThermalManagement_XM_heating.slx`

验证环境：MATLAB R2024b Update 6、Simulink、Simscape、Simscape Fluids、Windows 11。

验证方法：把两份 D 盘 SLX、参数脚本和车速 MAT 文件复制到独立临时目录，从该目录分别执行 1 秒 `Simulink.SimulationInput` 仿真。原 D 盘文件未被修改。

结果：

- 制冷模型：通过。
- 制热模型：通过。
- 未出现缺失 MAT 文件、缺失参数脚本或未定义模型变量错误。
- 两个模型存在若干未匹配 Goto/From 标签警告，但未阻止仿真完成。

制冷模型开启 Simscape 编译工件磁盘缓存，制热模型关闭；该设置只影响 `.slxc` 缓存大小与首次编译性能，不改变本包所需源文件清单。
