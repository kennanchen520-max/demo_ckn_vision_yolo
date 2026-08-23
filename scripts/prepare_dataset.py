"""把标注好的图片 + YOLO txt 切分成 train/val，并生成 data.yaml。

用法:
    python prepare_dataset.py --images <图片目录> --labels <txt目录> --out <数据集根目录> [--val-ratio 0.2]
"""

import argparse
import glob
import os
import random
import shutil
from collections import Counter

CLASSES = ["blue3", "blue1", "bluesb", "red3", "red1", "redsb"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="源图片目录（jpg）")
    ap.add_argument("--labels", required=True, help="YOLO txt 目录")
    ap.add_argument("--out", required=True, help="数据集根目录（输出 images/train, labels/val 等）")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例")
    return ap.parse_args()


def class_dist(split_dir):
    """统计某个划分里各类别的框数量。"""
    c = Counter()
    for f in glob.glob(os.path.join(split_dir, "*.txt")):
        for line in open(f):
            c[CLASSES[int(line.split()[0])]] += 1
    return dict(c)


def main():
    a = parse_args()
    for split in ["train", "val"]:
        os.makedirs(os.path.join(a.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(a.out, "labels", split), exist_ok=True)

    imgs = sorted(glob.glob(os.path.join(a.images, "*.jpg")))
    random.seed(42)  # 固定随机种子，保证每次切分结果一致
    random.shuffle(imgs)
    n_val = int(len(imgs) * a.val_ratio)
    val_ids = {os.path.basename(f)[:-4] for f in imgs[:n_val]}
    train_ids = {os.path.basename(f)[:-4] for f in imgs[n_val:]}

    def copy_set(ids, split):
        for name in ids:
            img = os.path.join(a.images, f"{name}.jpg")
            lab = os.path.join(a.labels, f"{name}.txt")
            if os.path.exists(lab):
                shutil.copy(img, os.path.join(a.out, "images", split, f"{name}.jpg"))
                shutil.copy(lab, os.path.join(a.out, "labels", split, f"{name}.txt"))

    copy_set(train_ids, "train")
    copy_set(val_ids, "val")

    dt = class_dist(os.path.join(a.out, "labels", "train"))
    dv = class_dist(os.path.join(a.out, "labels", "val"))
    print("train 图片:", len(os.listdir(os.path.join(a.out, "images", "train"))))
    print("val 图片:", len(os.listdir(os.path.join(a.out, "images", "val"))))
    print("train 类别分布:", dt)
    print("val 类别分布:", dv)

    with open(os.path.join(a.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {a.out}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(CLASSES)}\n")
        f.write(f"names: {CLASSES}\n")
    print("data.yaml 已生成")


if __name__ == "__main__":
    main()
