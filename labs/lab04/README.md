# 实验四　MobileSAM 车辆跟踪与越线

[完整工程 ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v2.0/lab04.zip) · [实验报告 PDF](https://github.com/Hyatzy/szu-computer-vision/blob/main/reports/04-mobilesam.pdf) · [全部实验](https://github.com/Hyatzy/szu-computer-vision/tree/main/labs)

一辆黑色轿车驶过画面中的 y=400 像素线。先按课程任务每五帧取一帧，再用原始帧率连续处理 141 帧。下图由左至右是每帧分割、每 20 帧分割、近线加密、加密并检查轮廓一致性。由上至下是原视频第 200、205、210、235 帧。黄线为 AI 根据原视频描出的近似轮廓，青线为跟踪结果。

![未加遮挡的跟踪对照](outputs/adaptive/clean.png)

## 复现

下载完整工程，解压进入 `lab04`。在 Python 3.12 独立环境运行。入口直接导入随包提供的 [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) 源码和权重，见 `MobileSAM/LICENSE`。视频为 [Roboflow 公开交通视频](https://media.roboflow.com/supervision/video-examples/vehicles.mp4) 第 110–250 帧，缩放至 1280×720，25 帧/秒。片段帧号从零开始，加 110 得到原视频帧号。

```bash
python -m pip install -r requirements.txt
python src/run_experiment.py
python src/verify_tracking.py
python src/adaptive.py
```

- 完整包 `原实验说明.md` 给出首框和点提示。`outputs/tracking_result.mp4` 与 `outputs/tracking_optical_flow.mp4` 展示每五帧取一帧的结果。`outputs/recheck` 保留三轮复测与异常检查。
- [连续处理汇总](outputs/adaptive/summary.csv)记录每轮平均毫秒数、调用次数和越线帧。首框之后只使用历史和当帧图像。近线方案仅在光流预计质心进入上下 14 像素范围时加密分割。一致性检查在加密帧拒绝与运动预测的 IoU 低于 0.60 的新掩膜。
- [逐帧轮廓](outputs/adaptive/iou.csv)只在八个指定帧比较，参照没有参与提示，不能视作人工真值。[阈值扫描](outputs/adaptive/events.csv)用 395–405 像素重查首次越线，空值表示未触发。
- 原片近线加密比固定间隔多调用 10 次，平均轮廓 IoU 从 0.811 增至 0.843，首次越线从第 205 帧变成第 204 帧。四线程 CPU 计时排除了视频读写和画图。前三种方法三轮轮换，一致性方案另跑三轮，时间会随机器负载而变。

## 模拟遮挡

![遮挡对照，行列次序同上](outputs/adaptive/blocked.png)

第 199–207 帧叠加 24×84 像素灰块，继续用未遮挡轮廓作参照。固定间隔仍在 205 帧报警，直接加密未报警。检查一致性后第 207 帧报警，但第 235 帧 IoU 仅 0.020。遮挡恰好发生在固定关键帧之间，不能由这一次试验推断哪种方法在所有遮挡中最优。
