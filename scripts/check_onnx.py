"""对比 .pt 和 .onnx 两个模型的检测结果是否一致（验证转换无损）。"""

import glob
import os

from ultralytics import YOLO

PT = "runs/detect/rm11s/weights/best.pt"
ONNX = "runs/detect/rm11s/weights/best.onnx"


def dets(model, img):
    r = model.predict(img, imgsz=640, verbose=False, conf=0.25)[0]
    out = []
    for b in r.boxes:
        out.append((round(float(b.conf[0]), 2), int(b.cls[0])))
    return sorted(out)


def main():
    pt = YOLO(PT)
    onnx = YOLO(ONNX)
    imgs = sorted(glob.glob("data/dataset/images/val/*.jpg"))[:20]
    agree, diff = 0, 0
    for f in imgs:
        d1 = dets(pt, f)
        d2 = dets(onnx, f)
        if len(d1) == len(d2) and d1 == d2:
            agree += 1
        else:
            diff += 1
            print(f"不一致: {os.path.basename(f)}  pt={d1}  onnx={d2}")
    print(f"抽查 {len(imgs)} 张: 一致 {agree}, 不一致 {diff}")


if __name__ == "__main__":
    main()
