import os, glob, shutil
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

import matplotlib
matplotlib.use("Agg")  # 后台保存图片，不弹窗（适合批量跑）
import matplotlib.pyplot as plt

# =========================
# 0) 路径（按你的需求：最终都放到 DEST_ROOT）
# =========================
TEST_DATA_DIR = r"D:\Data\0_Modena_L_powertrainData\Train_data"

DEST_ROOT = r"D:\powertrain_model\Train_NN_model\Test_All_model_All_train_data"
os.makedirs(DEST_ROOT, exist_ok=True)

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
# 2) TransformerBlock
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
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model file: {model_path}")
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

    if ("Tout_front" in df.columns) and ("Tin_front" in df.columns):
        df[DT_FRONT] = df["Tout_front"] - df["Tin_front"]
    if ("Tout_rear" in df.columns) and ("Tin_front" in df.columns):
        df[DT_REAR] = df["Tout_rear"] - df["Tin_front"]

    df = df.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    subset = [c for c in needed_cols if c in df.columns]
    df = df.dropna(subset=subset)
    return df

def sanitize_name(name: str) -> str:
    bad = '<>:"/\\|?*'
    for ch in bad:
        name = name.replace(ch, "_")
    return name.strip().strip(".")

def ensure_case_dir(dest_root, file_stem):
    case_dir = os.path.join(dest_root, sanitize_name(file_stem))
    os.makedirs(case_dir, exist_ok=True)
    return case_dir

def copy_raw_csv(csv_path, case_dir):
    dst = os.path.join(case_dir, os.path.basename(csv_path))
    shutil.copy2(csv_path, dst)
    return dst

def plot_lstm_compare(out_df: pd.DataFrame, file_stem: str, case_dir: str):
    """
    只绘制：
    - True_Tout_front vs LSTM_Tout_front
    - True_Tout_rear  vs LSTM_Tout_rear
    """
    need_cols = ["ts_y", "True_Tout_front", "True_Tout_rear", "LSTM_Tout_front", "LSTM_Tout_rear"]
    miss = [c for c in need_cols if c not in out_df.columns]
    if miss:
        print(f"[Skip plot] {file_stem}: missing columns {miss}")
        return None

    dfp = out_df[need_cols].copy()
    # 丢掉LSTM预测为NaN的点（序列模型前 seq_len-1 会是NaN）
    dfp = dfp.dropna(subset=["LSTM_Tout_front", "LSTM_Tout_rear"])
    if len(dfp) < 2:
        print(f"[Skip plot] {file_stem}: not enough valid LSTM points after dropna")
        return None

    ts = dfp["ts_y"].to_numpy()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Front
    axes[0].plot(ts, dfp["True_Tout_front"].to_numpy(), label="True Tout_front", linewidth=1.5)
    axes[0].plot(ts, dfp["LSTM_Tout_front"].to_numpy(), label="LSTM Tout_front", linewidth=1.5)
    axes[0].set_ylabel("Temp (°C)")
    axes[0].set_title(f"{file_stem} - Front motor coolant Tout")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Rear
    axes[1].plot(ts, dfp["True_Tout_rear"].to_numpy(), label="True Tout_rear", linewidth=1.5)
    axes[1].plot(ts, dfp["LSTM_Tout_rear"].to_numpy(), label="LSTM Tout_rear", linewidth=1.5)
    axes[1].set_xlabel("ts_y")
    axes[1].set_ylabel("Temp (°C)")
    axes[1].set_title(f"{file_stem} - Rear motor coolant Tout")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()

    fig_path = os.path.join(case_dir, f"plot_LSTM_vs_TRUE_{sanitize_name(file_stem)}.png")
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    return fig_path

# =========================
# 4) 主流程
# =========================
def main():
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
        all_needed.update([DT_FRONT, DT_REAR, "Tin_front"])
        print(f"[Loaded] {name}: n_features={len(features)}, targets={targets_in_model}")

    test_files = sorted(glob.glob(os.path.join(TEST_DATA_DIR, "*.csv")))
    if not test_files:
        raise RuntimeError(f"No csv found in {TEST_DATA_DIR}")

    rows_file_model = []
    rows_overall = []
    overall_acc = {m: {"sse": np.zeros(len(TARGETS), dtype=np.float64), "n": 0} for m in pack.keys()}

    for csv_path in test_files:
        file_stem = os.path.splitext(os.path.basename(csv_path))[0]
        print(f"\n=== Testing: {file_stem} ===")

        case_dir = ensure_case_dir(DEST_ROOT, file_stem)
        copied_csv = copy_raw_csv(csv_path, case_dir)

        df = read_data_csv(csv_path, needed_cols=list(all_needed))
        if len(df) < 3:
            print(f"[Skip] {file_stem}: too short after clean (len={len(df)})")
            continue

        ts = df["ts"].to_numpy() if "ts" in df.columns else np.arange(len(df))
        ts_y = ts[1:]
        Y_true = df[TARGETS].to_numpy(np.float32)[1:]

        out_df = pd.DataFrame({"ts_y": ts_y})
        out_df["True_Tout_front"] = Y_true[:, 0]
        out_df["True_Tout_rear"]  = Y_true[:, 1]

        one_file_rows = []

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
            is_seq = (len(model.input_shape) == 3)

            if not is_seq:
                Xn = norm01(X, x_min, x_max)
                X_in = Xn[:-1]
                Yhat_n = safe_predict_numpy(model, X_in)
                if Yhat_n is None:
                    continue
                Yhat = denorm01(Yhat_n, y_min, y_max)

                out_df[f"{name}_Tout_front"] = Yhat[:, 0]
                out_df[f"{name}_Tout_rear"]  = Yhat[:, 1]

                rmse = rmse_vec(Y_true, Yhat)

                err = (Y_true - Yhat).astype(np.float64)
                overall_acc[name]["sse"] += np.sum(err**2, axis=0)
                overall_acc[name]["n"] += len(Y_true)

            else:
                seq_len = model.input_shape[1]
                Xn2 = norm01(X, x_min, x_max)
                Xw = make_windows(Xn2, seq_len=seq_len, stride=1)
                if Xw is None:
                    print(f"[Skip model] {file_stem} {name}: too short for seq_len={seq_len}")
                    continue

                Yhat_n = safe_predict_numpy(model, Xw)
                if Yhat_n is None:
                    continue
                Yhat = denorm01(Yhat_n, y_min, y_max)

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

            one_file_rows.append({
                "file": file_stem,
                "model": name,
                "RMSE_Tout_front": float(rmse[0]),
                "RMSE_Tout_rear":  float(rmse[1]),
                "RMSE_mean": float(np.mean(rmse)),
            })

            rows_file_model.append({
                "file": file_stem,
                "model": name,
                "RMSE_Tout_front": float(rmse[0]),
                "RMSE_Tout_rear":  float(rmse[1]),
            })

        pred_out_path = os.path.join(case_dir, f"pred_{file_stem}.csv")
        out_df.to_csv(pred_out_path, index=False, encoding="utf-8-sig")

        rmse_out_path = os.path.join(case_dir, f"rmse_{file_stem}.csv")
        pd.DataFrame(one_file_rows).sort_values("RMSE_mean").to_csv(rmse_out_path, index=False, encoding="utf-8-sig")

        # 新增：只画 LSTM vs True 的对比图
        fig_path = plot_lstm_compare(out_df, file_stem=file_stem, case_dir=case_dir)

        print("[Saved]")
        print("  raw :", copied_csv)
        print("  pred:", pred_out_path)
        print("  rmse:", rmse_out_path)
        if fig_path:
            print("  fig :", fig_path)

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

    out1 = os.path.join(DEST_ROOT, "overall_rmse_by_model.csv")
    out2 = os.path.join(DEST_ROOT, "rmse_by_file_and_model.csv")
    df_overall.to_csv(out1, index=False, encoding="utf-8-sig")
    df_file_model.to_csv(out2, index=False, encoding="utf-8-sig")

    print("\n[DONE] Saved to:")
    print("  DEST_ROOT:", DEST_ROOT)
    print("  1) ", out1)
    print("  2) ", out2)
    print("  3) Each case folder: raw csv + pred_*.csv + rmse_*.csv + plot_LSTM_vs_TRUE_*.png")

if __name__ == "__main__":
    main()