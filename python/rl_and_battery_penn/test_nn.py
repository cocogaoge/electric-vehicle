import os
import glob
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from train_build_nn import BatteryPINN, BatteryTransformer, get_constants
from pytorch_battery import differentiable_battery_step
from read_battery_data import read_battery_data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def predict_pinn(model, sequence_tensor, constants):
    model.eval()
    seq_len = sequence_tensor.shape[0]
    initial_data = sequence_tensor[0]
    sim_state = (initial_data[1], initial_data[2], initial_data[5], initial_data[3], torch.tensor(0.0, device=device))
    
    pred_V, pred_T, pred_Tout, pred_SOC = [], [], [], []
    
    with torch.no_grad():
        for t in range(seq_len - 1):
            _, current_Tb, _, current_SOC, _ = sim_state
            current_I, future_I = sequence_tensor[t, 0], sequence_tensor[t + 1, 0]
            control_Tin, control_flow = sequence_tensor[t, 4], sequence_tensor[t, 6]
            vehspeed, current_Tamb = sequence_tensor[t, 7], sequence_tensor[t, 8]
            
            drivers = (future_I, control_Tin, control_flow, current_Tamb)
            e1 = torch.stack([current_SOC, current_Tb, current_I]).unsqueeze(0)
            e2 = torch.stack([current_SOC, current_Tb]).unsqueeze(0)
            t1 = vehspeed.view(1, 1)
            t2 = control_flow.view(1, 1)
            
            params = model(e1, e2, t1, t2)[0]
            sim_state = differentiable_battery_step(sim_state, drivers, params, constants)
            
            pred_V.append(sim_state[0])
            pred_T.append(sim_state[1])
            pred_Tout.append(sim_state[2])
            pred_SOC.append(sim_state[3])
            
    return torch.stack(pred_V).cpu().numpy(), torch.stack(pred_T).cpu().numpy(), \
           torch.stack(pred_Tout).cpu().numpy(), torch.stack(pred_SOC).cpu().numpy()

def predict_transformer(model, sequence_tensor):
    model.eval()
    with torch.no_grad():
        x = sequence_tensor[:-1].unsqueeze(0)
        preds = model(x).squeeze(0).cpu().numpy() # [seq_len-1, 4]
    return preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]

def calc_metrics(pred, true):
    #
    mae = np.mean(np.abs(pred - true))
    rmse = np.sqrt(np.mean(np.square(pred - true)))
    return mae, rmse

def main():
    TEST_FOLDER = r'./taotrain/test1'
    RESULT_FOLDER = r'./resultsNNandPENN'
    os.makedirs(RESULT_FOLDER, exist_ok=True)

    constants = get_constants(device)
    
    pinn = BatteryPINN().to(device)
    pinn.load_state_dict(torch.load('pinn_model.pth'))
    
    trans = BatteryTransformer().to(device)
    trans.load_state_dict(torch.load('transformer_model.pth'))
    
    test_files = glob.glob(os.path.join(TEST_FOLDER, '*.csv'))
    
    for file_path in test_files:
        df = read_battery_data(file_path)
        if df.empty: continue
        
        file_name = os.path.basename(file_path)
        cols = ['PackCurrent', 'PackVoltage', 'PackT', 'PackSOC', 'PackInlet', 'PackOutlet', 'PumpFlow', 'VehicleSpeed', 'Tamb']
        # 直接把 DataFrame 转换为纯 Python 的嵌套列表 (list)，彻底绕开 NumPy 的底层 API
        data_list = df[cols].ffill().bfill().values.tolist()
        # PyTorch 可以完美原生解析 Python list
        seq_tensor = torch.tensor(data_list, dtype=torch.float32, device=device)
        # 真实值

        # 1. 提取为标准的 numpy 数组
        data_np = df[cols].ffill().bfill().to_numpy(dtype=np.float32)

        # 2. 转换为 PyTorch 张量
        seq_tensor = torch.from_numpy(data_np).to(device)
        true_V = data_np[1:, 1]
        true_T = data_np[1:, 2]
        
        # 预测
        pv_v, pv_t, pv_tout, pv_soc = predict_pinn(pinn, seq_tensor, constants)
        tv_v, tv_t, tv_tout, tv_soc = predict_transformer(trans, seq_tensor)
        
        print(f"--- {file_name} ---")
        print(f"PINN V-RMSE: {calc_metrics(pv_v, true_V)[1]:.4f} | Trans V-RMSE: {calc_metrics(tv_v, true_V)[1]:.4f}")
        
        # 可视化对比
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(true_V, label='True Voltage', color='black')
        plt.plot(pv_v, label='PINN Predicted', linestyle='--')
        plt.plot(tv_v, label='Transformer Predicted', linestyle=':')
        plt.title('Voltage Comparison')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(true_T, label='True Temp', color='black')
        plt.plot(pv_t, label='PINN Predicted', linestyle='--')
        plt.plot(tv_t, label='Transformer Predicted', linestyle=':')
        plt.title('Temperature Comparison')
        plt.legend()
        
        plt.savefig(os.path.join(RESULT_FOLDER, f"{file_name}_comparison.png"))
        plt.close()

if __name__ == "__main__":
    main()