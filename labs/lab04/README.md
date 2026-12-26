# 实验四　MobileSAM 车辆跟踪与越线

[完整工程 ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v3.0/lab04.zip) · [实验报告 PDF](https://github.com/Hyatzy/szu-computer-vision/blob/main/reports/04-mobilesam.pdf) · [全部实验](https://github.com/Hyatzy/szu-computer-vision/tree/main/labs)

## 遮挡结束，跟踪器还认得那辆车吗？

![棋盘格遮挡四行四列对照](outputs/robust/texture.png)

行对应公开视频第 195、205、210、235 帧。列依次为固定间隔、近线加密、带尺度的运动传播、匀速预测加模板恢复。黄色是从原片描绘的近似轮廓，青色是预测。四个方案共用同一首框。右两列均以 14 帧为基础分割间隔。

| 原片连续 141 帧 | MobileSAM 调用次数 | 八帧平均 IoU | 首次越线帧 |
| --- | ---: | ---: | ---: |
| 固定间隔 | 8 | 0.811 | 205 |
| 近线加密 | 18 | 0.843 | 204 |
| 双向光流、尺度与匀速恢复 | 11 | 0.872 | 204 |
| 透视预测 | 11 | 0.872 | 204 |

[间隔对照](outputs/robust/intervals.csv) · [原片和七组遮挡](outputs/robust/summary.csv) · [九种遮挡的透视外推](outputs/perspective/summary.csv) · [逐帧得分](outputs/perspective/iou.csv) · [源码](src/robust.py)

### 为什么长时间遮挡还需要透视预测？

![遮挡第 216 至 235 帧，左为匀速恢复，右为透视预测](outputs/perspective/long.png)
![遮挡第 220 至 237 帧，左为匀速恢复，右为透视预测](outputs/perspective/exit.png)

每组左为匀速恢复，右为透视预测，行序同上。车辆靠近相机时，像面速度与车身像素面积一起增加。第 216 至 235 帧叠加灰块后，匀速方案在第 235 帧只有 0.424。用过去 8 至 16 帧的质心和面积变化估计接近速率后，同一帧为 **0.861**。后加的第 220 至 237 帧遮挡中，同一帧由 0.436 升至 **0.871**。

九种遮挡的八帧 IoU 等权平均为 0.869，首次越线八次在第 204 帧，一次在第 205 帧。前七种用于观察和改进，最后新增中心和出画前两种遮挡。全部来自同一辆车。参照为 AI 描绘的八个原片轮廓，衡量遮挡时完整车身的估计。急转或急刹情形尚未检验。

## 基础实验与前一次复测

一辆黑色轿车驶过画面中的 y=400 像素线。先按课程任务每五帧取一帧，再用原始帧率连续处理 141 帧。下图由左至右是每帧分割、每 20 帧分割、近线加密、加密并检查轮廓一致性。由上至下是原视频第 200、205、210、235 帧。黄线为 AI 根据原视频描出的近似轮廓，青线为跟踪结果。

![未加遮挡的跟踪对照](outputs/adaptive/clean.png)

## 复现

下载完整工程，解压进入 `lab04`。在 Python 3.12 独立环境运行。入口直接导入随包提供的 [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) 源码和权重，见 `MobileSAM/LICENSE`。视频为 [Roboflow 公开交通视频](https://media.roboflow.com/supervision/video-examples/vehicles.mp4) 第 110–250 帧，缩放至 1280×720，25 帧/秒。片段帧号从零开始，加 110 得到原视频帧号。

```bash
python -m pip install -r requirements.txt
python src/run_experiment.py
python src/verify_tracking.py
python src/adaptive.py
python src/robust.py --periods
python src/robust.py
python src/robust.py --perspective
```

- 完整包 `原实验说明.md` 给出首框和点提示。`outputs/tracking_result.mp4` 与 `outputs/tracking_optical_flow.mp4` 展示每五帧取一帧的结果。`outputs/recheck` 保留三轮复测与异常检查。
- [连续处理汇总](outputs/adaptive/summary.csv)记录每轮平均毫秒数、调用次数和越线帧。首框之后只使用历史和当帧图像。近线方案仅在光流预计质心进入上下 14 像素范围时加密分割。一致性检查在加密帧拒绝与运动预测的 IoU 低于 0.60 的新掩膜。
- [逐帧轮廓](outputs/adaptive/iou.csv)只在八个指定帧比较，参照没有参与提示，不能视作人工真值。[阈值扫描](outputs/adaptive/events.csv)用 395–405 像素重查首次越线，空值表示未触发。
- 原片近线加密比固定间隔多调用 10 次，平均轮廓 IoU 从 0.811 增至 0.843，首次越线从第 205 帧变成第 204 帧。四线程 CPU 计时排除了视频读写和画图。前三种方法三轮轮换，一致性方案另跑三轮，时间会随机器负载而变。

## 模拟遮挡

![遮挡对照，行列次序同上](outputs/adaptive/blocked.png)

第 199–207 帧叠加 24×84 像素灰块，继续用未遮挡轮廓作参照。固定间隔仍在 205 帧报警，直接加密未报警。检查一致性后第 207 帧报警，但第 235 帧 IoU 仅 0.020。遮挡恰好发生在固定关键帧之间，不能由这一次试验推断哪种方法在所有遮挡中最优。
