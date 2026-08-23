"""测试模型：对图片做检测，打印每个目标的具体数据。

用法:
    python test_model.py --weights runs/detect/rm11s/weights/best.pt \
        --source <图片或文件夹路径>
"""

import argparse

from ultralytics import YOLO

CLASSES = ["blue3", "blue1", "bluesb", "red3", "red1", "redsb"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help=".pt 或 .onnx")
    ap.add_argument("--source", required=True, help="图片路径、文件夹，或 0=摄像头")
    ap.add_argument("--conf", type=float, default=0.25)
    return ap.parse_args()


def main():
    a = parse_args()
    model = YOLO(a.weights)
    results = model.predict(source=a.source, imgsz=640, conf=a.conf, verbose=False)

    for i, r in enumerate(results):
        img_name = r.path.split("\\")[-1].split("/")[-1]
        print(f"\n=== {img_name} ===")
        if len(r.boxes) == 0:
            print("  没有检测到目标")
            continue
        for b in r.boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            x1, y1, x2, y2 = [round(float(v), 1) for v in b.xyxy[0]]
            print(
                f"  {CLASSES[cls_id]:6s}  置信度 {conf:.2f}   "
                f"框 [{x1:.0f},{y1:.0f} -> {x2:.0f},{y2:.0f}]"
            )
    print("\n（框的坐标单位是像素，阶段二就用它算中心点）")


if __name__ == "__main__":
    main()
