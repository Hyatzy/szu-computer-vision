# 可选车辆检测器

实验四使用标准 [Ultralytics YOLO26n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) 的 COCO 检测权重。未微调。SHA-256 为 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`。来源代码为 [Ultralytics v8.4.233](https://github.com/ultralytics/ultralytics/tree/v8.4.233)，随附上游 [AGPL-3.0 文本](LICENSE-AGPL-3.0)。

完整包内的 `yolo26n.pt` 供 `src/traffic_detect.py` 计算候选。课堂回测可用同一文件。日常复核直接读取已保存的逐帧车辆检测结果，不需要加载此权重。模型只给出每帧的车辆位置和置信度，不负责跨帧身份关联。
