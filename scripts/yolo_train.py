"""训练 YOLO 目标检测模型。

用法:
    python yolo_train.py --model yolo11n.pt --data data/dataset/data.yaml \
        --epochs 300 --name rm11s
"""

import argparse

from ultralytics import YOLO


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt", help="预训练权重或 .pt 路径")
    ap.add_argument("--data", required=True, help="data.yaml 路径")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640, help="训练输入分辨率")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=0, help="早停耐心值，0=关闭")
    ap.add_argument("--name", default="train", help="本次运行的名称（runs/detect/<name>）")
    ap.add_argument("--project", default="", help="输出根目录（默认空=用 ultralytics 默认 runs 目录）")
    return ap.parse_args()


def main():
    a = parse_args()
    model = YOLO(a.model)
    model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        patience=a.patience,
        name=a.name,
        project=a.project,
        device=0,          # 使用 GPU
    )


if __name__ == "__main__":
    main()
