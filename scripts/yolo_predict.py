"""用训练好的模型对图片做目标检测，把框画在图上保存。

用法:
    python yolo_predict.py --weights runs/detect/rm11s/weights/best.pt \
        --source data/dataset/images/val --out runs/predict
"""

import argparse

from ultralytics import YOLO


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="模型权重 .pt 或 .onnx")
    ap.add_argument("--source", required=True, help="图片路径或目录")
    ap.add_argument("--out", default="runs/predict", help="结果输出目录")
    ap.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    return ap.parse_args()


def main():
    a = parse_args()
    model = YOLO(a.weights)
    results = model.predict(
        source=a.source,
        project=a.out,
        save=True,          # 保存画了框的图片
        imgsz=640,
        conf=a.conf,
    )
    print(f"处理了 {len(results)} 张图片")
    print(f"结果保存到 {a.out}/predict/")


if __name__ == "__main__":
    main()
