import os, glob
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

# =========================
# 0) 路径
# =========================
TEST_DATA_DIR = r"D:\powertrain_model\Train_NN_model\NN_Result_Temp\Selected_Cases\Top5pct_BestFiles_RawCSV"
OUT_DIR = r"D:\powertrain_model\Train_NN_model\NN_Result_Temp\Selected_Cases\Best_pferformence"
PRED_DIR = os.path.join(OUT_DIR, "Pred_by_file")
os.makedirs(PRED_DIR, exist_ok=True)

MODEL_DIRS = {
    "GRU": r"D:\powertrain_model\Train_NN_model\Run_PURE_GRU_ToutFrontRear_dt",
    "LSTM": r"D:\powertrain_model\Train_NN_model\Run_PURE_LSTM_ToutFrontRear_dt",
    "MLP": r"D:\powertrain_model\Train_NN_model\Run_PURE_MLP_ToutFrontRear_dt",
    "TRANSFORMER": r"D:\powertrain_model\Train_NN_model\Run_PURE_TRANSFORMER_ToutFrontRear_dt",
}

TARGETS = ["Tout_front", "Tout_rear"]
DT_FRONT = "dT_front"
DT_REAR  = "dT_rear"

# =========================
# 1) Rename mapping（与你训练一致）
# =========================
RENAME_MAPPING = {
    "ts": "ts",
    "vehspd": "v_tgt",
    "vculgtslopfordisp": "Slope",
    "BrkSysAxRoadSlope": "Slope",
    "prsntloaddata": "Load",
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
}

# =========================
# 2) TransformerBlock（如果你的 Transformer 模型里用到了）
# =========================
class TransformerBlock(layers.Layer):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffn = tf.keras.Sequential([layers.Dense(d_ff, activation="relu"), layers.Dense(d_model)])
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        attn = self.mha(x, x, training=training)
        x = self.ln1(x + self.drop1(attn, training=training))
        f = self.ffn(x, training=training)
        x = self.ln2(x + self.drop2(f, training=training))
        return x

# =========================
# 3) 工具
# =========================
def norm01(x, mn, mx):
    return (x - mn) / (mx - mn + 1e-8)

def denorm01(xn, mn, mx):
    return xn * (mx - mn + 1e-8) + mn

def rmse_vec(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))

def make_windows(X_t, seq_len=32, stride=1):
    N = X_t.shape[0]
    if N < seq_len:
        return None
    end_idx = np.arange(seq_len - 1, N, stride)
    M = len(end_idx)
    Xw = np.empty((M, seq_len, X_t.shape[1]), dtype=np.float32)
    for k, i in enumerate(end_idx):
        Xw[k] = X_t[i - seq_len + 1: i + 1]
    return Xw

def safe_predict_numpy(model, X, batch_size=4096):
    if X is None or len(X) == 0:
        return None
    ds = tf.data.Dataset.from_tensor_slices(X).batch(batch_size)
    return model.predict(ds, verbose=0)

def load_norm_params(model_dir):
    npz_path = os.path.join(model_dir, "norm_params.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing norm params: {npz_path}")
    npz = np.load(npz_path, allow_pickle=True)
    return (
        npz["x_min"], npz["x_max"],
        npz["y_min"], npz["y_max"],
        list(npz["features"]),
        list(npz["targets"]),
    )

def load_one_model(model_dir):
    model_path = os.path.join(model_dir, "final_backbone.keras")
    return tf.keras.models.load_model(
        model_path,
        custom_objects={"TransformerBlock": TransformerBlock},
        compile=False
    )

def read_data_csv(csv_path, needed_cols):
    df = pd.read_csv(csv_path)
    df.rename(columns=RENAME_MAPPING, inplace=True)
    df = df.loc[:, ~df.columns.duplicated(keep="first")]

    exist = [c for c in needed_cols if c in df.columns]
    df[exist] = df[exist].apply(pd.to_numeric, errors="coerce")

    # dT 特征（必须和训练一致）
    if ("Tout_front" in df.columns) and ("Tin_front" in df.columns):
        df[DT_FRONT] = df["Tout_front"] - df["Tin_front"]
    if ("Tout_rear" in df.columns) and ("Tin_front" in df.columns):
        df[DT_REAR] = df["Tout_rear"] - df["Tin_front"]

    df = df.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    subset = [c for c in needed_cols if c in df.columns]
    df = df.dropna(subset=subset)
    return df

# =========================
# 4) 主流程
# =========================
def main():
    # 载入4个模型与其归一化参数
    pack = {}
    all_needed = set(["ts"] + TARGETS)

    for name, mdir in MODEL_DIRS.items():
        x_min, x_max, y_min, y_max, features, targets_in_model = load_norm_params(mdir)
        if list(targets_in_model) != TARGETS:
            print(f"[WARN] {name} targets in model = {targets_in_model}, but script TARGETS = {TARGETS}")

        model = load_one_model(mdir)
        pack[name] = dict(
            model=model, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
            features=features, targets=targets_in_model
        )
        all_needed.update(features)
        all_needed.update([DT_FRONT, DT_REAR, "Tin_front"])  # dT 计算需要
        print(f"[Loaded] {name}: n_features={len(features)}, targets={targets_in_model}")

    test_files = sorted(glob.glob(os.path.join(TEST_DATA_DIR, "*.csv")))
    if not test_files:
        raise RuntimeError(f"No csv found in {TEST_DATA_DIR}")

    rows_file_model = []   # 输出2
    rows_overall = []      # 输出1（先累计误差再汇总）

    # overall 累计：每模型分别累计 SSE 和 count
    overall_acc = {m: {"sse": np.zeros(len(TARGETS), dtype=np.float64), "n": 0} for m in pack.keys()}

    for csv_path in test_files:
        file_stem = os.path.splitext(os.path.basename(csv_path))[0]
        print(f"\n=== Testing: {file_stem} ===")

        df = read_data_csv(csv_path, needed_cols=list(all_needed))
        if len(df) < 3:
            print(f"[Skip] {file_stem}: too short after clean (len={len(df)})")
            continue

        ts = df["ts"].to_numpy() if "ts" in df.columns else np.arange(len(df))
        ts_y = ts[1:]  # 对齐到 t+1
        Y_true = df[TARGETS].to_numpy(np.float32)[1:]  # t+1

        out_df = pd.DataFrame({"ts_y": ts_y})
        out_df["True_Tout_front"] = Y_true[:, 0]
        out_df["True_Tout_rear"]  = Y_true[:, 1]

        # 四模型预测
        for name in ["MLP", "LSTM", "GRU", "TRANSFORMER"]:
            if name not in pack:
                continue
            model = pack[name]["model"]
            features = pack[name]["features"]
            x_min = pack[name]["x_min"]; x_max = pack[name]["x_max"]
            y_min = pack[name]["y_min"]; y_max = pack[name]["y_max"]

            miss_f = [c for c in features if c not in df.columns]
            if miss_f:
                print(f"[Skip model] {file_stem} {name}: missing features {miss_f[:8]} ...")
                continue

            X = df[features].to_numpy(np.float32)

            # 判断是否序列模型：输入维度为3则是 (None, seq_len, n_feat)
            is_seq = (len(model.input_shape) == 3)

            if not is_seq:
                # MLP: 用 t=0..N-2 预测 t+1=1..N-1
                Xn = norm01(X, x_min, x_max)
                X_in = Xn[:-1]
                Yhat_n = safe_predict_numpy(model, X_in)
                if Yhat_n is None:
                    continue
                Yhat = denorm01(Yhat_n, y_min, y_max)

                out_df[f"{name}_Tout_front"] = Yhat[:, 0]
                out_df[f"{name}_Tout_rear"]  = Yhat[:, 1]

                rmse = rmse_vec(Y_true, Yhat)

                # overall accumulate
                err = (Y_true - Yhat).astype(np.float64)
                overall_acc[name]["sse"] += np.sum(err**2, axis=0)
                overall_acc[name]["n"] += len(Y_true)

            else:
                seq_len = model.input_shape[1]
                Xn2 = norm01(X, x_min[None, None, :] if x_min.ndim==1 else x_min, x_max[None, None, :] if x_max.ndim==1 else x_max)
                # 上面兼容你保存 x_min 为(24,) 的情况：window 前先做点式norm也可，但这里做简化
                # 更稳妥：直接按 (24,) 做 norm，然后再 window
                Xn2 = norm01(X, x_min, x_max)
                Xw = make_windows(Xn2, seq_len=seq_len, stride=1)
                if Xw is None:
                    print(f"[Skip model] {file_stem} {name}: too short for seq_len={seq_len}")
                    continue

                Yhat_n = safe_predict_numpy(model, Xw)
                if Yhat_n is None:
                    continue
                Yhat = denorm01(Yhat_n, y_min, y_max)

                # 对齐到 out_df（ts[1:]）
                start = seq_len - 1
                pred_len = Yhat.shape[0]
                col_f = np.full((len(out_df),), np.nan, dtype=np.float32)
                col_r = np.full((len(out_df),), np.nan, dtype=np.float32)

                end = min(start + pred_len, len(out_df))
                col_f[start:end] = Yhat[:end-start, 0]
                col_r[start:end] = Yhat[:end-start, 1]
                out_df[f"{name}_Tout_front"] = col_f
                out_df[f"{name}_Tout_rear"]  = col_r

                valid_true = Y_true[start:start + pred_len]
                valid_pred = Yhat[:len(valid_true)]
                rmse = rmse_vec(valid_true, valid_pred)

                err = (valid_true - valid_pred).astype(np.float64)
                overall_acc[name]["sse"] += np.sum(err**2, axis=0)
                overall_acc[name]["n"] += len(valid_true)

            rows_file_model.append({
                "file": file_stem,
                "model": name,
                "RMSE_Tout_front": float(rmse[0]),
                "RMSE_Tout_rear":  float(rmse[1]),
            })

        # 输出3：每文件预测对比
        out_path = os.path.join(PRED_DIR, f"pred_{file_stem}.csv")
        out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print("[Saved]", out_path)

    # 输出1：总体RMSE（按 overall_acc 汇总）
    for name, acc in overall_acc.items():
        if acc["n"] <= 0:
            continue
        rmse = np.sqrt(acc["sse"] / acc["n"])
        rows_overall.append({
            "model": name,
            "N_samples": int(acc["n"]),
            "RMSE_Tout_front": float(rmse[0]),
            "RMSE_Tout_rear":  float(rmse[1]),
            "RMSE_mean": float(np.mean(rmse)),
        })

    df_overall = pd.DataFrame(rows_overall).sort_values("RMSE_mean")
    df_file_model = pd.DataFrame(rows_file_model).sort_values(["file", "model"])

    out1 = os.path.join(OUT_DIR, "overall_rmse_by_model.csv")
    out2 = os.path.join(OUT_DIR, "rmse_by_file_and_model.csv")
    df_overall.to_csv(out1, index=False, encoding="utf-8-sig")
    df_file_model.to_csv(out2, index=False, encoding="utf-8-sig")

    print("\n[DONE] Saved:")
    print("  1) ", out1)
    print("  2) ", out2)
    print("  3) ", PRED_DIR)

if __name__ == "__main__":
    main()
