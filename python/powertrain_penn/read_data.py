# # # 本程序用于读取实车的cvs数据
# # import os
# # import pandas as pd
# # import matplotlib.pyplot as plt
# # def read_data(file_path):
# #     # --- 1. 定义文件路径和要提取的列名 ---
# #     rename_mapping = {
# #         "ts": "ts",
# #         "vehspd": "v_tgt",
# #         "BrkSysAxRoadSlope": "Slope",
# #         "prsntloaddata": "Load", #单位是kg
# #         "HvBattActBusU": "Ubat",
# #         "HvBattActCur":"Ibat",
# #         "BattSocRaw": "SOC",
# #         "FrntMotActSpd": "Spd_Fmotor",
# #         "FrntMotActTq": "Trq_Fmotor",
# #         "FrntMotActCur": "Cur_Fmotor",
# #         "FrntMotActU": "U_Fmotor",
# #         "ReMotActSpd": "Spd_Rmotor",
# #         "ReMotActTq": "Trq_Rmotor",
# #         "ReMotActCur": "Cur_Rmotor",
# #         "ReMotActU": "U_Rmotor",
# #         "AgsaActPosn": "ags_open",
# #         "HvBattInletCooltT": "Tin_front",
# #         "FrntMotCooltT":"Tout_front",
# #         "ReMotCooltT": "Tout_rear",
# #         "FrntMotMotT":"T_Fmotor",
# #         "ReMotMotT":"T_Rmotor",
# #         "FrntMotCooltCircFlowEstimd":"mdot_front",
# #         "ReMotCooltCircFlowEstimd":"mdot_rear",
# #         "hvbattoutletcooltt":"Tout_Batt",
# #     }
# #     required_columns = ['ts', 'v_tgt', 'Slope', 'Ubat', 'Ibat', 'SOC', 'Spd_Fmotor', 'Trq_Fmotor', 'Cur_Fmotor','U_Fmotor',
# #                         'P_Fmotor','Spd_Rmotor','Trq_Rmotor','Cur_Rmotor','U_Rmotor','P_Rmotor','P_elec_tot','ags_open',
# #                         'Tin_front','Tout_front','Tin_rear','Tout_rear','T_Fmotor','T_Rmotor','mdot_front','mdot_rear','Tout_Batt']
# #     try:
# #         # --- 2. 读取CSV文件 ---
# #         # 建议加上 low_memory=False，当文件很大列很多时，可以避免类型推断的警告
# #         df = pd.read_csv(file_path, encoding='utf-8', low_memory=False)
# #         df.rename(columns=rename_mapping, inplace=True)
# #         df['P_Fmotor'] = (df['Cur_Fmotor'] * df['U_Fmotor'] )
# #         df['P_Rmotor'] = (df['Cur_Rmotor'] * df['U_Rmotor'])
# #         df['P_elec_tot'] = (df['P_Fmotor'])+(df['P_Rmotor'])
# #         df['Tin_rear'] = df['Tin_front']
# #         processed_df = df[required_columns]
# #         #print(os.path.basename(file_path), "长度:", processed_df.shape[0])
# #         #print(processed_df.head())
# #         return processed_df
# #     except FileNotFoundError:
# #         print(f"错误：找不到文件 '{file_path}'。")
# #         return pd.DataFrame()  # 发生错误时返回空DataFrame
# #     except Exception as e:
# #         print(f"读取或处理文件 '{os.path.basename(file_path)}' 时发生错误: {e}")
# #         return pd.DataFrame()  # 发生错误时返回空DataFrame
# # if __name__ == "__main__":
# #     csv_file_path = r"D:\powertrain_model\Train_data\adhoc_16667429.csv"
# #     data = read_data(csv_file_path)
# import os
# import pandas as pd
# def read_data(file_path):
#     # --- 1. 定义文件路径和要提取的列名 ---
#     rename_mapping = {
#         "ts": "ts",
#         "vehspd": "v_tgt",
#         "BrkSysAxRoadSlope": "Slope",
#         "prsntloaddata": "Load",  # 单位是kg
#         "HvBattActBusU": "Ubat",
#         "HvBattActCur": "Ibat",
#         "BattSocRaw": "SOC",
#         "FrntMotActSpd": "Spd_Fmotor",
#         "FrntMotActTq": "Trq_Fmotor",
#         "FrntMotActCur": "Cur_Fmotor",
#         "FrntMotActU": "U_Fmotor",
#         "ReMotActSpd": "Spd_Rmotor",
#         "ReMotActTq": "Trq_Rmotor",
#         "ReMotActCur": "Cur_Rmotor",
#         "ReMotActU": "U_Rmotor",
#         "AgsaActPosn": "ags_open",
#         "HvBattInletCooltT": "Tin_front",
#         "FrntMotCooltT": "Tout_front",
#         "ReMotCooltT": "Tout_rear",
#         "FrntMotMotT": "T_Fmotor",
#         "ReMotMotT": "T_Rmotor",
#         "FrntMotCooltCircFlowEstimd": "mdot_front",
#         "ReMotCooltCircFlowEstimd": "mdot_rear",
#         "hvbattoutletcooltt": "Tout_Batt",
#     }
#     required_columns = ['ts', 'v_tgt', 'Slope', 'Ubat', 'Ibat', 'SOC', 'Spd_Fmotor', 'Trq_Fmotor', 'Cur_Fmotor',
#                         'U_Fmotor', 'P_Fmotor', 'Spd_Rmotor', 'Trq_Rmotor', 'Cur_Rmotor', 'U_Rmotor',
#                         'P_Rmotor', 'P_elec_tot', 'ags_open',
#                         'Tin_front', 'Tout_front', 'Tin_rear', 'Tout_rear', 'T_Fmotor', 'T_Rmotor',
#                         'mdot_front', 'mdot_rear', 'Tout_Batt']
#     try:
#         # --- 2. 读取CSV文件 ---
#         df = pd.read_csv(file_path, encoding='utf-8', low_memory=False)
#         df.rename(columns=rename_mapping, inplace=True)
#
#         # 处理条件，更新 Cur_Fmotor 和 Cur_Rmotor 的值
#         df.loc[(df["Cur_Fmotor"] == -0.1) & (df["v_tgt"] == 0), "Cur_Fmotor"] = 0
#         df.loc[(df["Cur_Rmotor"] == -0.1) & (df["v_tgt"] == 0), "Cur_Rmotor"] = 0
#
#         # 计算功率输出
#         df['P_Fmotor'] = 0.001*(df['Cur_Fmotor'] * df['U_Fmotor'])
#         df['P_Rmotor'] = 0.001*(df['Cur_Rmotor'] * df['U_Rmotor'])
#         df['P_elec_tot'] = (df['P_Fmotor']) + (df['P_Rmotor'])
#         df['Tin_rear'] = df['Tin_front']
#
#         # 选择所需的列
#         processed_df = df[required_columns]
#
#         return processed_df
#     except FileNotFoundError:
#         print(f"错误：找不到文件 '{file_path}'。")
#         return pd.DataFrame()  # 发生错误时返回空DataFrame
#     except Exception as e:
#         print(f"读取或处理文件 '{os.path.basename(file_path)}' 时发生错误: {e}")
#         return pd.DataFrame()  # 发生错误时返回空DataFrame
#
#
# if __name__ == "__main__":
#     csv_file_path = r"D:\powertrain_model\Train_data\adhoc_16667429.csv"
#     data = read_data(csv_file_path)

import os
import numpy as np
import pandas as pd

def read_data(file_path):
    # --- 1. 定义文件路径和要提取的列名 ---
    rename_mapping = {
        "ts": "ts",
        "vehspd": "v_tgt",
        #"BrkSysAxRoadSlope": "Slope",
        "vculgtslopfordisp": "Slope",
        "prsntloaddata": "Load",  # 单位是kg
        "HvBattActBusU": "Ubat",
        "HvBattActCur": "Ibat",
        "BattSocRaw": "SOC",
        "FrntMotActSpd": "Spd_Fmotor",
        "FrntMotActTq": "Trq_Fmotor",
        "FrntMotActCur": "Cur_Fmotor",
        "FrntMotActU": "U_Fmotor",
        "ReMotActSpd": "Spd_Rmotor",
        "ReMotActTq": "Trq_Rmotor",
        "ReMotActCur": "Cur_Rmotor",
        "ReMotActU": "U_Rmotor",
        "AgsaActPosn": "ags_open",
        "HvBattInletCooltT": "Tin_front",
        "FrntMotCooltT": "Tout_front",
        "ReMotCooltT": "Tout_rear",
        "FrntMotMotT": "T_Fmotor",
        "ReMotMotT": "T_Rmotor",
        "FrntMotCooltCircFlowEstimd": "mdot_front",
        "ReMotCooltCircFlowEstimd": "mdot_rear",
        "hvbattoutletcooltt": "Tout_Batt",
        "bcpmstcylp" : "Brk_masterCylinder_pressure",
        "mstcylpcmp" : "Brk_Cylinder_pressure"
    }

    required_columns = [
        'ts', 'v_tgt', 'Slope', 'Ubat', 'Ibat', 'SOC',
        'Spd_Fmotor', 'Trq_Fmotor', 'Cur_Fmotor',
        'U_Fmotor', 'P_Fmotor',
        'Spd_Rmotor', 'Trq_Rmotor', 'Cur_Rmotor', 'U_Rmotor',
        'P_Rmotor', 'P_elec_tot', 'ags_open',
        'Tin_front', 'Tout_front', 'Tin_rear', 'Tout_rear',
        'T_Fmotor', 'T_Rmotor',
        'mdot_front', 'mdot_rear', 'Tout_Batt',
        'v_kmh','Brk_masterCylinder_pressure','Brk_Cylinder_pressure'
    ]

    try:
        ext = os.path.splitext(file_path)[1].lower()

        # --- 2. 读取 NPZ 或 CSV 文件，统一得到 df ---
        if ext == ".npz":
            npz = np.load(file_path, allow_pickle=True)

            df = None

            # 情况1：你用类似 np.savez(..., data=df.values, columns=df.columns) 保存
            if ("data" in npz.files) and ("columns" in npz.files):
                arr = npz["data"]
                cols = list(npz["columns"])
                df = pd.DataFrame(arr, columns=cols)

            # 情况2：arr_0 是结构化数组（有 dtype.names）
            elif "arr_0" in npz.files and npz["arr_0"].dtype.names is not None:
                arr = npz["arr_0"]
                df = pd.DataFrame(arr)

            # 情况3：字典式 key -> array，每个 array 一列
            if df is None:
                data_dict = {}
                for k in npz.files:
                    a = npz[k]
                    # 保证每个列是一维：如果是 (T,1) 就 squeeze 成 (T,)
                    if a.ndim == 1:
                        data_dict[k] = a
                    elif a.ndim == 2 and a.shape[1] == 1:
                        data_dict[k] = a[:, 0]
                    elif a.ndim == 2 and a.shape[0] == 1:
                        # 只有一行的情况，转置成列
                        data_dict[k] = a.ravel()
                    else:
                        # 多维度的就先跳过（通常不是我们要的时序列）
                        continue
                df = pd.DataFrame(data_dict)

        else:
            # 兼容老的 CSV 数据
            df = pd.read_csv(file_path, encoding='utf-8', low_memory=False)

        # 如果到这里 df 还是 None 或为空，直接返回空表
        if df is None or df.empty:
            print(f"读取 '{os.path.basename(file_path)}' 后得到空 DataFrame。")
            return pd.DataFrame()

        # --- 3. 统一列名到 rename_mapping ---
        df.rename(columns=rename_mapping, inplace=True)

        # 处理条件，更新 Cur_Fmotor 和 Cur_Rmotor 的值
        if "Cur_Fmotor" in df.columns and "v_tgt" in df.columns:
            df.loc[(df["Cur_Fmotor"] == -0.1) & (df["v_tgt"] == 0), "Cur_Fmotor"] = 0
        if "Cur_Rmotor" in df.columns and "v_tgt" in df.columns:
            df.loc[(df["Cur_Rmotor"] == -0.1) & (df["v_tgt"] == 0), "Cur_Rmotor"] = 0

        # 车速：km/h & m/s
        df['v_kmh'] = df['v_tgt']                # 原始车速
        df['v_mps'] = df['v_tgt'] / 3.6          # 动力学用 m/s
        df['Slope'] = 1* df['Slope']   # 动力学用 m/s

        # 计算功率输出（kW）
        df['P_Fmotor'] = 0.001 * (df['Cur_Fmotor'] * df['U_Fmotor'])
        df['P_Rmotor'] = 0.001 * (df['Cur_Rmotor'] * df['U_Rmotor'])
        df['P_elec_tot'] = df['P_Fmotor'] + df['P_Rmotor']
        #df['P_elec_tot'] = 0.001 * df['Ubat'] * df['Ibat']

        # 若没有单独的后回路入口温度，则先用前回路代替
        if 'Tin_rear' not in df.columns:
            df['Tin_rear'] = df['Tin_front']

        # 选择所需的列
        processed_df = df[required_columns]

        return processed_df

    except FileNotFoundError:
        print(f"错误：找不到文件 '{file_path}'。")
        return pd.DataFrame()
    except Exception as e:
        print(f"读取或处理文件 '{os.path.basename(file_path)}' 时发生错误: {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    # 你可以在这里换成一个 npz 路径测试
    data_file_path = r"D:\powertrain_model\Test_data\adhoc_17079216_MS13-L1_HXMQHDNXP1BAKN4Y8_segment_1.csv"
    data = read_data(data_file_path)
    import pandas as pd

    # 显示所有行
    pd.set_option('display.max_rows', None)
    # 显示所有列
    pd.set_option('display.max_columns', None)
    # 不限制单行宽度（避免 ... 折叠）
    pd.set_option('display.width', None)
    # 不折叠列内容
    pd.set_option('display.max_colwidth', None)

    print(data)