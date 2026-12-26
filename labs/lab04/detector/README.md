# 车辆检测器与权重

实验四使用标准 [Ultralytics YOLO26n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) 的 COCO 检测权重。未微调。SHA-256 为 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`。来源代码为 [Ultralytics v8.4.233](https://github.com/ultralytics/ultralytics/tree/v8.4.233)，随附上游 [AGPL-3.0 文本](LICENSE-AGPL-3.0)。

完整包内的 `yolo26n.pt` 供 `src/traffic_detect.py` 计算候选。课堂回测可用同一文件。日常复核直接读取已保存的逐帧车辆检测结果，不需要加载此权重。模型只给出每帧的车辆位置和置信度，不负责跨帧身份关联。

全自动实验增加上游 [Ultralytics YOLO26m](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt) 的 COCO 预训练权重，未微调。SHA-256 为 `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`。与轻量模型共用上面的软件版本和许可。`src/auto_video.py` 的默认模式使用两个模型，高召回模式只使用中型模型。发行附件 `lab04.zip` 包含两份权重。只下载源代码时，将权重按原名放在此目录。
