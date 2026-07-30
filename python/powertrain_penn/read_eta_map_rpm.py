import numpy as np
import pandas as pd
from typing import Dict, Tuple
def read_eta_map_rpm(file_path: str) -> Dict[str, np.ndarray]:
    import os
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"效率地图文件不存在：{file_path}")

    tried = []
    df = None
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(file_path, index_col=0, encoding=enc, sep=sep)
                tried.append((enc, sep, "OK"))
                break
            except Exception as e:
                tried.append((enc, sep, str(e)))
        if df is not None:
            break
    if df is None:
        raise RuntimeError(f"读取效率地图失败：{file_path}\n尝试：{tried}")

    def _to_float_list(xs):
        out = []
        for x in xs:
            s = str(x).strip().lower().replace("rpm", "").replace("nm", "")
            s = s.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
            out.append(float(s))
        return np.array(out, dtype=float)

    motor_torque = _to_float_list(df.index.to_list())      # Nm
    motor_speed_rpm = _to_float_list(df.columns.to_list()) # rpm
    efficiency = df.to_numpy(dtype=float)

    if efficiency.shape != (motor_torque.size, motor_speed_rpm.size):
        raise ValueError(f"效率矩阵尺寸不匹配：{efficiency.shape} vs ({motor_torque.size},{motor_speed_rpm.size})")

    # 轴升序排序 + 重排
    ti = np.argsort(motor_torque)
    wi = np.argsort(motor_speed_rpm)
    motor_torque = motor_torque[ti]
    motor_speed_rpm = motor_speed_rpm[wi]
    efficiency = efficiency[np.ix_(ti, wi)]

    # 简单填充缺失值（可选）
    efficiency = np.where(np.isfinite(efficiency), efficiency, 0.01)

    print(f"[eta-map] {os.path.basename(file_path)}: speed(rpm) range "
          f"{motor_speed_rpm.min():.1f} ~ {motor_speed_rpm.max():.1f}")

    return {
        'motor_speed': motor_speed_rpm,   # 注意：这里就是 rpm
        'motor_torque': motor_torque,     # Nm
        'efficiency': efficiency          # 形状 (Nt, Nw)
    }