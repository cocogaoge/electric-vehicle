import os
import math
import shutil
import numpy as np
import pandas as pd

# ============================================================
# 0) 你需要改的 3 个路径
# ============================================================
RMSE_CSV = r"D:\powertrain_model\Train_NN_model\NN_Result_Temp\rmse_by_file_and_model.csv"
TEST_DATA_DIR = r"D:\Data\0_Modena_L_powertrainData\Train_data"   # 这里放的是原始测试csv
OUT_DIR = r"D:\powertrain_model\Train_NN_model\NN_Result_Temp\Selected_Cases"

# 如果你的测试文件名不完全等于 rmse_csv 里的 file（例如 rmse里不含 long_win 前缀），
# 你需要改下面这个匹配函数（脚本里给了容错匹配）
# ============================================================

# ============================================================
# 1) 可调超参数
# ============================================================
TOP_PCT = 0.05               # 前5%
CASE_K_MIN = 3
CASE_K_MAX = 5

# “显著优于MLP”的阈值：seq vs MLP 至少提升30%
IMPROVE_MIN = 0.30

# “温度范围广”的阈值：至少15°C（按你的数据可调 10~25）
TRANGE_MIN = 15.0

# 代表case排序时：温度范围的权重 & 提升率的权重
W_TRANGE = 1.0
W_IMPROVE = 1.0

# ============================================================
# 2) 列名映射（和你训练/测试保持一致；如果测试csv列名已经是Tout_front就不会受影响）
# ============================================================
RENAME_MAPPING = {
    "FrntMotCooltT": "Tout_front",
    "ReMotCooltT": "Tout_rear",
    "HvBattInletCooltT": "Tin_front",
    "hvbattoutletcooltt": "Tout_Batt",
    "vehspd": "v_tgt",
    "vculgtslopfordisp": "Slope",
    "prsntloaddata": "Load",
    "HvBattActBusU": "Ubat",
    "HvBattActCur": "Ibat",
    "BattSocRaw": "SOC",
    "AgsaActPosn": "ags_open",
}

# ============================================================
# 3) 工具函数
# ============================================================
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def list_test_csvs(test_dir):
    files = []
    for fn in os.listdir(test_dir):
        if fn.lower().endswith(".csv"):
            files.append(os.path.join(test_dir, fn))
    return sorted(files)

def build_test_index(test_dir):
    """
    建一个“文件stem -> 完整路径”的索引，便于从 rmse_csv 的 file 字段找原始csv。
    """
    idx = {}
    for p in list_test_csvs(test_dir):
        stem = os.path.splitext(os.path.basename(p))[0]
        idx[stem] = p
    return idx

def find_best_match_csv(file_key, stem_to_path):
    """
    容错匹配：
    1) 先完全匹配
    2) 找包含关系（file_key 是 stem 的子串 或 stem 是 file_key 的子串）
    3) 找末尾匹配（有些前缀不同）
    """
    if file_key in stem_to_path:
        return stem_to_path[file_key]

    # 包含关系
    cand = []
    for stem, p in stem_to_path.items():
        if (file_key in stem) or (stem in file_key):
            cand.append((len(stem), p))
    if cand:
        cand.sort(key=lambda x: -x[0])  # stem越长越精确
        return cand[0][1]

    # 末尾匹配
    cand = []
    for stem, p in stem_to_path.items():
        if stem.endswith(file_key) or file_key.endswith(stem):
            cand.append((len(stem), p))
    if cand:
        cand.sort(key=lambda x: -x[0])
        return cand[0][1]

    return None

def read_temp_range(csv_path):
    """
    读取原始测试csv，计算真实Tout_front / Tout_rear 温度范围（max-min）。
    返回：(range_front, range_rear, range_max)
    """
    df = pd.read_csv(csv_path)
    df.rename(columns=RENAME_MAPPING, inplace=True)
    df = df.loc[:, ~df.columns.duplicated(keep="first")]

    need = ["Tout_front", "Tout_rear"]
    for c in need:
        if c not in df.columns:
            return np.nan, np.nan, np.nan

    df[need] = df[need].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=need)
    if len(df) < 5:
        return np.nan, np.nan, np.nan

    rf = float(df["Tout_front"].max() - df["Tout_front"].min())
    rr = float(df["Tout_rear"].max() - df["Tout_rear"].min())
    return rf, rr, max(rf, rr)

def copy_selected(files, dest_dir, stem_to_path):
    ensure_dir(dest_dir)
    copied = []
    missed = []
    for fkey in files:
        src = find_best_match_csv(fkey, stem_to_path)
        if src is None:
            missed.append(fkey)
            continue
        dst = os.path.join(dest_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied, missed

# ============================================================
# 4) 主逻辑
# ============================================================
def main():
    ensure_dir(OUT_DIR)

    df = pd.read_csv(RMSE_CSV)
    required_cols = ["file", "model", "RMSE_Tout_front", "RMSE_Tout_rear"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column in rmse csv: {c}")

    # 每行综合RMSE（前后平均）
    df["RMSE_avg"] = 0.5 * (df["RMSE_Tout_front"] + df["RMSE_Tout_rear"])

    # ========= A) 前5%最优文件（跨模型平均最小） =========
    file_mean = df.groupby("file", as_index=False).agg(
        mean_rmse=("RMSE_avg", "mean"),
        std_rmse=("RMSE_avg", "std"),
        min_rmse=("RMSE_avg", "min"),
        max_rmse=("RMSE_avg", "max"),
    )
    file_mean["gap_rmse"] = file_mean["max_rmse"] - file_mean["min_rmse"]

    n_files = len(file_mean)
    k = max(1, int(math.ceil(n_files * TOP_PCT)))
    top_files_df = file_mean.sort_values("mean_rmse").head(k).copy()

    top_list_csv = os.path.join(OUT_DIR, "top5pct_best_files_stats.csv")
    top_files_df.to_csv(top_list_csv, index=False, encoding="utf-8-sig")

    # 复制原始csv
    stem_to_path = build_test_index(TEST_DATA_DIR)
    top_dest = ensure_dir(os.path.join(OUT_DIR, "Top5pct_BestFiles_RawCSV"))
    copied, missed = copy_selected(top_files_df["file"].tolist(), top_dest, stem_to_path)

    print(f"[A] Top {TOP_PCT*100:.1f}% files: {k}/{n_files}")
    print(f"    Stats saved: {top_list_csv}")
    print(f"    Copied raw csv: {len(copied)}, missed: {len(missed)}")
    if missed:
        print("    Missed examples:", missed[:5])

    # ========= B) 3-5个代表case：LSTM/GRU显著优于MLP + 温度范围广 =========
    # 转成宽表：每个file一行，每个model一个rmse
    wide = df.pivot_table(index="file", columns="model", values="RMSE_avg", aggfunc="mean")
    # 必要列检查
    for m in ["LSTM", "GRU", "MLP"]:
        if m not in wide.columns:
            raise ValueError(f"Missing model in rmse csv: {m}")

    wide = wide.reset_index()
    wide["rmse_seq"] = wide[["LSTM", "GRU"]].mean(axis=1)  # 更稳健
    wide["improve_vs_mlp"] = (wide["MLP"] - wide["rmse_seq"]) / (wide["MLP"] + 1e-12)

    # 读取温度范围
    tr_f_list, tr_r_list, tr_max_list = [], [], []
    for fkey in wide["file"].tolist():
        src = find_best_match_csv(fkey, stem_to_path)
        if src is None:
            tr_f_list.append(np.nan); tr_r_list.append(np.nan); tr_max_list.append(np.nan)
            continue
        rf, rr, rmax = read_temp_range(src)
        tr_f_list.append(rf); tr_r_list.append(rr); tr_max_list.append(rmax)

    wide["T_range_front"] = tr_f_list
    wide["T_range_rear"] = tr_r_list
    wide["T_range_max"] = tr_max_list

    # 过滤条件
    cand = wide[
        (wide["improve_vs_mlp"] >= IMPROVE_MIN) &
        (wide["T_range_max"] >= TRANGE_MIN) &
        np.isfinite(wide["T_range_max"])
    ].copy()

    # 打分排序（温度范围大 + 提升率高）
    cand["score"] = W_TRANGE * cand["T_range_max"] + W_IMPROVE * (100.0 * cand["improve_vs_mlp"])
    cand = cand.sort_values("score", ascending=False)

    # 取3-5个（若候选不足则尽量多取）
    take_k = min(CASE_K_MAX, len(cand))
    take_k = max(min(CASE_K_MIN, len(cand)), take_k)
    sel_cases = cand.head(take_k).copy()

    cases_csv = os.path.join(OUT_DIR, "selected_cases_LSTM_GRU_better_than_MLP_wideTemp.csv")
    sel_cases.to_csv(cases_csv, index=False, encoding="utf-8-sig")

    # 复制case原始csv
    case_dest = ensure_dir(os.path.join(OUT_DIR, "Cases_RawCSV_LSTMGRU_better_wideTemp"))
    copied2, missed2 = copy_selected(sel_cases["file"].tolist(), case_dest, stem_to_path)

    print(f"\n[B] Selected cases (LSTM/GRU >> MLP, wide temp): {len(sel_cases)}")
    print(f"    Rule: improve>= {IMPROVE_MIN:.0%}, T_range>= {TRANGE_MIN:.1f}°C")
    print(f"    Saved: {cases_csv}")
    print(f"    Copied raw csv: {len(copied2)}, missed: {len(missed2)}")

    # 给你在控制台打印一下最终case（方便你直接挑来画图）
    if len(sel_cases):
        show_cols = ["file", "LSTM", "GRU", "MLP", "rmse_seq", "improve_vs_mlp", "T_range_max"]
        show_cols = [c for c in show_cols if c in sel_cases.columns]
        print("\nTop cases:")
        print(sel_cases[show_cols].to_string(index=False))

if __name__ == "__main__":
    main()
