"""生成模型在验证集上的完整成绩单：mAP、Precision、Recall、F1。

用法:
    python metrics_report.py --weights runs/detect/rm11s/weights/best.pt
"""

import argparse

from ultralytics import YOLO

CLASSES = ["blue3", "blue1", "bluesb", "red3", "red1", "redsb"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/dataset/data.yaml")
    return ap.parse_args()


def main():
    a = parse_args()
    r = YOLO(a.weights).val(data=a.data, verbose=False)
    b = r.box

    print("\n========== 模型成绩单 ==========")
    print(f"模型: {a.weights}\n")
    print(f"{'类别':<8}{'P':>8}{'R':>8}{'F1':>8}{'mAP50':>8}{'mAP50-95':>10}")
    print("-" * 50)
    for i, cls_idx in enumerate(b.ap_class_index):
        name = CLASSES[cls_idx] if cls_idx < len(CLASSES) else f"cls{cls_idx}"
        print(f"{name:<8}{float(b.p[i]):>8.3f}{float(b.r[i]):>8.3f}"
              f"{float(b.f1[i]):>8.3f}{float(b.ap50[i]):>8.3f}{float(b.ap[i]):>10.3f}")
    print("-" * 50)
    print(f"{'all':<8}{float(b.mp):>8.3f}{float(b.mr):>8.3f}"
          f"{float(b.f1.mean()):>8.3f}{float(b.map50):>8.3f}{float(b.map):>10.3f}")
    print("================================\n")


if __name__ == "__main__":
    main()
