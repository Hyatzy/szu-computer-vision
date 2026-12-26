# 实验二　YOLO26 单目深度估计

[完整工程 ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v2.0/lab02.zip) · [实验报告 PDF](https://github.com/Hyatzy/szu-computer-vision/blob/main/reports/02-depth.pdf) · [全部实验](https://github.com/Hyatzy/szu-computer-vision/tree/main/labs)

手机测点上的校准能否迁移到不同相机？实验保留街景复现和三张手机照片，再用 Depth8 验证集的四对 RGB 与深度图检验迁移。下图依次为彩色图、参考深度、输入 384 和 768 的预测。深度共用 0–8 米色尺，误差按未截断数据计算。

![四张验证图在两种输入尺寸上的深度](results/validate/depth8.png)

## 复现

下载工程，解压进入 `lab02`。使用独立的 Python 3.12 环境，保留包内权重与照片。脚本默认使用 CPU。运行会覆盖结果，历史计时随设备负载变化。

```bash
python -m pip install -r requirements.txt
python run.py
python figures.py
python 误差复核.py
python optimize.py
python validate.py
```

## 阅读结果

- `measurements.csv` 给出手机场景 A、B 的六个卷尺测点。场景 C 的玻璃反射只作定性观察。`results/prescale` 区分预缩放和原图直缩，`results/optimize` 保留尺寸搜索与逐点预测。
- [跨场景校准](results/validate/calibration.csv)每次只用另一场景三点。倍率中位数、仿射、逆深度三种方法的六点 MAE 分别为 0.218、0.324、0.288 米。两张照片均已用于探索。
- [Depth8 逐图误差](results/validate/dense.csv)使用 1,252,894 个共同有效像素，先逐图计算，再给四图相同权重。384 和 768 的 MAE 分别为 0.731 和 0.443 米。六个手机测点合得的倍率 0.5056 使 768 的 MAE 增至 0.766 米。四个 NPZ 保存配对预测及有效掩膜。
- `results/validate/sceneA.ply` 提供 76,800 个彩色点。下图基于 EXIF 等效焦距和居中主点，使用原始预测，未经过棋盘格标定，不能当作实测三维坐标。

![场景 A 的近似点云俯视图](results/validate/cloud.png)

街景来自 Ultralytics 包，手机照片为自摄，已去掉定位元数据。模型使用 [YOLO26n-depth](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-depth.pt) 和 [Ultralytics 8.4.220](https://github.com/ultralytics/ultralytics/tree/v8.4.220)，授权文本见 `LICENSE-AGPL-3.0`。小型验证数据来自 [Depth8 PNG 包](https://github.com/ultralytics/assets/releases/download/v0.0.0/depth8-png.zip)，具体划分与单位见 `depth8-png/data.yaml`。完整包另附 `原实验说明.md`。
