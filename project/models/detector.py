"""
[INPUT]: 依赖 ultralytics 的 YOLO（COCO 预训练权重，不微调；权重存 models/weights/）
[OUTPUT]: 对外提供 EXDARK_CLASSES、EXDARK_TO_COCO、Detector
[POS]: models 的下游检测器。增强前后三路图像都过同一个 Detector 实例，只输出 ExDark 12 类
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from pathlib import Path

import numpy as np

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

# ============================================================
# ExDark 12 类 → COCO 类别 id（ultralytics 的 80 类编号）
# People→person, Motorbike→motorcycle, Table→dining table
# ============================================================
EXDARK_CLASSES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
                  "Chair", "Cup", "Dog", "Motorbike", "People", "Table"]
EXDARK_TO_COCO = {"Bicycle": 1, "Boat": 8, "Bottle": 39, "Bus": 5, "Car": 2, "Cat": 15,
                  "Chair": 56, "Cup": 41, "Dog": 16, "Motorbike": 3, "People": 0, "Table": 60}
COCO_TO_EXDARK = {v: k for k, v in EXDARK_TO_COCO.items()}


class Detector:
    def __init__(self, weights="yolo26n.pt", imgsz=640, conf=0.001, iou=0.7, device=None):
        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset
        # 裸文件名一律放到 models/weights/，与启动目录无关；缺失时从 ultralytics/assets 下载到这里
        path = Path(weights) if Path(weights).parent != Path(".") else WEIGHTS_DIR / weights
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(attempt_download_asset(path))
        self.weights, self.imgsz, self.conf, self.iou = weights, imgsz, conf, iou
        self.device = device
        self.classes = sorted(EXDARK_TO_COCO.values())

    def __call__(self, img):
        """img: HxWx3 RGB float [0,1]。返回 [(ExDark 类名, 置信度, x1, y1, x2, y2)]，坐标为原图像素。"""
        bgr = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1]
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                               classes=self.classes, device=self.device, verbose=False)[0]
        out = []
        for c, s, box in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            out.append((COCO_TO_EXDARK[int(c)], float(s), *box))
        return out
