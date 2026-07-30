import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
def read_battery_data(file_path):
    # --- 1. 定义文件路径和要提取的列名 ---
    rename_mapping = {
        "SubCANR_HvBattActCur": "PackCurrent",
        "TmRteIn_HvBattActPackU": "PackVoltage",
        "sTmSigIn_Te_HvBattCellTMax": "PackTmax",
        "sTmSigIn_Te_HvBattCellTMin": "PackTmin",
        "TmRteOut_HvBattInletCooltT": "PackInlet",
        "TmRteOut_HvBattOutletCooltT": "PackOutlet",
        "hvbattcellmaxsoc": "PackSOCmax",
        "hvbattcellminsoc": "PackSOCmin",
        "Pump_Heat_ActFlow": "PumpFlow",
        "COMM_VehicleSpd": "VehicleSpeed",
        "TmRteOut_AmbTEstimd": "Tamb",
    }

    required_columns = ['PackCurrent', 'PackVoltage', 'PackT', 'PackSOC', 'PackInlet', 'PackOutlet', 'PumpFlow', 'VehicleSpeed', 'Tamb']
    try:
        # --- 2. 读取CSV文件 ---
        # 建议加上 low_memory=False，当文件很大列很多时，可以避免类型推断的警告
        df = pd.read_csv(file_path, encoding='utf-8', low_memory=False)
        df.rename(columns=rename_mapping, inplace=True)
        df['PackSOC'] = (df['PackSOCmax'] + df['PackSOCmin'] )/2
        df['PackT'] = (df['PackTmax'] + df['PackTmin']) / 2
        df['PackCurrent'] = -df['PackCurrent']#工况中放电为正，电池系统放电为负，因此需要取负
        processed_df = df[required_columns]
        #print(os.path.basename(file_path), "长度:", processed_df.shape[0])
        return processed_df
    except FileNotFoundError:
        print(f"错误：找不到文件 '{file_path}'。")
        return pd.DataFrame()  # 发生错误时返回空DataFrame
    except Exception as e:
        print(f"读取或处理文件 '{os.path.basename(file_path)}' 时发生错误: {e}")
        return pd.DataFrame()  # 发生错误时返回空DataFrame


def plot_battery_data(battery_data):
    Time = range(0, len(battery_data['PackCurrent']), 1)
    y_data1 = battery_data['PackCurrent']
    y_data2 = battery_data['PackVoltage']
    fig, ax1 = plt.subplots()
    ax1.set_ylabel('Current(A)', color='r')
    ax1.tick_params(axis='y', labelcolor='r')  # Y轴刻度颜色
    ax1.plot(Time, y_data1, label='PackCurrent', color='r')
    ax2 = ax1.twinx()
    ax2.set_ylabel('Voltage(V)', color='b')
    ax2.tick_params(axis='y', labelcolor='b')  # Y轴刻度颜色
    ax2.plot(Time, y_data2, label='PackVoltage', color='b')
    plt.savefig('my_plot.png')
    #plt.show()
    return