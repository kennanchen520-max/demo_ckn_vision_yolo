"""把训练好的 .pt 模型导出为 ONNX 格式。

用法:
    python yolo_convert.py --weights runs/detect/rm11s/weights/best.pt
"""

import argparse

from ultralytics import YOLO


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="训练好的 .pt 权重路径")
    ap.add_argument("--format", default="onnx", help="导出格式（onnx/engine 等）")
    ap.add_argument("--imgsz", type=int, default=640)
    return ap.parse_args()


def main():
    a = parse_args()
    model = YOLO(a.weights)
    path = model.export(format=a.format, imgsz=a.imgsz, dynamic=False)
    print(f"导出成功: {path}")


if __name__ == "__main__":
    main()
