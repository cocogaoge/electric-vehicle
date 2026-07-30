import os
import shutil

SRC_ROOT = r"D:\powertrain_model\Train_NN_model\Test_All_model_All_train_data"
DST_ROOT = os.path.join(SRC_ROOT, "Pic")  # 在该路径下新建 Pic

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif"}

def is_image(fn: str) -> bool:
    return os.path.splitext(fn)[1].lower() in IMG_EXTS

def main():
    # 1) 重新创建 Pic（如果存在就先删掉）
    if os.path.exists(DST_ROOT):
        shutil.rmtree(DST_ROOT)
    os.makedirs(DST_ROOT, exist_ok=True)

    copied = 0
    skipped = 0

    # 2) 遍历 SRC_ROOT 下所有子文件夹/子子文件夹，把图片复制到 Pic
    for root, dirs, files in os.walk(SRC_ROOT):
        # 不要把 Pic 自己再扫进去，避免死循环/重复
        if os.path.abspath(root).startswith(os.path.abspath(DST_ROOT)):
            continue

        for fn in files:
            if not is_image(fn):
                continue

            src_path = os.path.join(root, fn)

            # 为避免不同文件夹里同名图片覆盖：用“相对路径_文件名”做新名字
            rel_dir = os.path.relpath(root, SRC_ROOT)
            rel_dir_safe = rel_dir.replace("\\", "__").replace("/", "__").replace(":", "")
            base, ext = os.path.splitext(fn)
            new_name = f"{rel_dir_safe}__{base}{ext}" if rel_dir_safe != "." else fn

            dst_path = os.path.join(DST_ROOT, new_name)

            # 极端情况下仍然重名：加序号
            if os.path.exists(dst_path):
                k = 1
                while True:
                    dst_path_k = os.path.join(DST_ROOT, f"{os.path.splitext(new_name)[0]}__dup{k}{ext}")
                    if not os.path.exists(dst_path_k):
                        dst_path = dst_path_k
                        break
                    k += 1
                skipped += 1

            shutil.copy2(src_path, dst_path)
            copied += 1

    print("SRC_ROOT:", SRC_ROOT)
    print("DST_ROOT:", DST_ROOT)
    print("Copied images:", copied)
    print("Renamed due to duplicates:", skipped)

if __name__ == "__main__":
    main()