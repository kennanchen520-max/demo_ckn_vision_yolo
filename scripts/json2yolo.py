"""把 X-AnyLabeling 的 .json 标注（xlabel 格式）转换为 YOLO 格式 .txt。

用法:
    python json2yolo.py --json-dir <含json的目录> --out <txt输出目录>

json 里每个 shape 是 rectangle，含 label 和 4 个点（左上、右上、右下、左下）。
YOLO txt 每行: <class_index> <cx> <cy> <w> <h>  (全部归一化到 0~1)
"""

import argparse
import glob
import json
import os


# 类别顺序 = data.yaml 的 names 顺序，编号从 0 开始
CLASSES = ["blue3", "blue1", "bluesb", "red3", "red1", "redsb"]
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-dir", required=True, help="含 .json 标注的目录")
    ap.add_argument("--out", required=True, help="YOLO txt 输出目录")
    return ap.parse_args()


def shape_to_yolo_line(shape, img_w, img_h):
    """把一个 rectangle shape 转成 YOLO 行文本。"""
    label = shape.get("label")
    if label not in CLASS_INDEX:
        raise ValueError(f"未知类别: {label}")
    pts = shape.get("points", [])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    xmin, ymin = min(xs), min(ys)
    w = max(xs) - xmin
    h = max(ys) - ymin
    cx = (xmin + w / 2.0) / img_w
    cy = (ymin + h / 2.0) / img_h
    wn = w / img_w
    hn = h / img_h
    # 四舍五入到 6 位小数，保证文件干净
    return f"{CLASS_INDEX[label]} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}"


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    json_files = sorted(glob.glob(os.path.join(a.json_dir, "*.json")))
    written, skipped_empty = 0, 0

    for jf in json_files:
        stem = os.path.splitext(os.path.basename(jf))[0]
        with open(jf, encoding="utf-8") as f:
            data = json.load(f)
        img_w, img_h = data.get("imageWidth"), data.get("imageHeight")
        lines = []
        for shape in data.get("shapes", []):
            if shape.get("shape_type") != "rectangle":
                continue  # 跳过非矩形（本任务不应出现）
            lines.append(shape_to_yolo_line(shape, img_w, img_h))

        out_txt = os.path.join(a.out, f"{stem}.txt")
        if lines:
            with open(out_txt, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            written += 1
        else:
            # 无标注也写个空文件，保证图/标签一一对应
            open(out_txt, "w", encoding="utf-8").close()
            skipped_empty += 1

    print(f"转换完成: {written} 个有标注, {skipped_empty} 个空标注, 共 {len(json_files)}")


if __name__ == "__main__":
    main()
