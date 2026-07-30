# change.py
# 把输入txt里每行路径的 .csv 后缀改为 .npz，并写到输出txt

from pathlib import Path

# ======= 在这里填写你的路径 =======
INPUT_TXT  = r"D:\powertrain_model\Train_data\val_files.txt"
OUTPUT_TXT = r"D:\powertrain_model\Train_data\val_files_npz.txt"
# ===============================

def convert_line(line: str) -> str:
    s = line.strip()
    if not s:
        return ""
    p = Path(s)
    if p.suffix.lower() == ".csv":
        p = p.with_suffix(".npz")
    return p.as_posix()

def main():
    with open(INPUT_TXT, "r", encoding="utf-8") as f:
        lines = f.readlines()

    out_lines = []
    for line in lines:
        new = convert_line(line)
        out_lines.append(new + "\n" if new != "" else "\n")

    # 确保输出目录存在
    Path(OUTPUT_TXT).parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.writelines(out_lines)

    print("Done.")
    print("Input :", INPUT_TXT)
    print("Output:", OUTPUT_TXT)

if __name__ == "__main__":
    main()