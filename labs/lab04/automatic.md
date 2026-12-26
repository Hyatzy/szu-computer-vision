# 全自动多车跟踪的运行与核对

[实验与结果](README.md) · [自动跟踪规则](automatic-protocol.md) · [停留车辆的编号恢复](memory-protocol.md) · [原始数据来源](reproduction.md) · [下载完整工程](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v5.0/lab04.zip)

## 只想看效果

- [看 5.64 秒的课程演示](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v5.0/lab04-auto.mp4)。画面中的数字是预测编号。黑车 03 在片段第 94 帧越线，对应原片第 204 帧。
- [下载逐帧复核页](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v5.0/lab04-auto.html)。保存后用本地浏览器打开。选车、拖动进度条、查看前一帧、关闭掩膜，或切换到实测结果与逐帧案例。网页只展示已计算的结果，不读取电脑上的其他文件。
- [查看 64 段评估视频的汇总表](outputs/auto/analysis/overall.csv)和[各组分数](outputs/auto/summary.csv)。先看 `found` 和 `objects`，再看 `across80`、`idf1` 与 `fp`。发现过一次不代表持续跟对了车。

## 用自己的视频

下载发行页里的 `lab04.zip`，解压进入 `lab04`。GitHub 自动生成的 Source code 压缩包只含仓库文件，模型和自动检测缓存放在发行附件里。所有命令从 `lab04` 根目录执行。使用 Python 3.12 和独立环境，按平台安装 PyTorch。程序读本机权重，推理不需要网络。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-auto.txt
python src/auto_video.py --line 400
python src/auto_video.py --source "/path/to/road.mp4" --output runs/road
```

Windows 在 PowerShell 中执行 `.venv\Scripts\Activate.ps1` 激活环境。视频解码使用 OpenCV。推荐安装带 libx264 的 FFmpeg 并加入 PATH，程序就会输出 H.264。缺少 FFmpeg 时用 OpenCV 的 mp4v 编码。中文视频标注优先使用系统的冬青黑体、微软雅黑或 Noto Sans CJK，缺少时使用英文。

第一条视频命令直接打开随附课程原片，使用原题的水平线。第二条命令将路径换成自己的视频。程序检测汽车、客车、卡车、自行车和摩托车，从空记录开始，不需要点击目标、首帧坐标、车流数量或标注文件。默认水平线在画面高度的一半。可用 `--line 400` 指定距原图上边缘 400 像素的位置。改变这条线只改变越线判断，不改变发现或跟踪。

| 参数 | 用途 |
| --- | --- |
| `--method flow` | 默认模式。双检测器、一对一分配、速度与光流。适合平衡误报和漏报 |
| `--method sensitive` | 只用中型检测器，降低建轨门限。可多发现车辆，也会产生更多误报 |
| `--remember` | 针对在画面中保持稳定、短暂被挡的车尝试恢复旧编号，默认关闭 |
| `--method nano --boxes-only` | 执行轻量对照。直接按框中心报警，跳过 MobileSAM |
| `--cars-only` | 限制为汽车、客车和卡车，和主评测的类别一致 |
| `--device cpu` | 指定 CPU。默认依次检测 CUDA、Apple MPS、CPU |
| `--limit 50`、`--no-video` | 只运行前 50 帧或跳过视频渲染，仍保存逐帧结果 |

输出默认在 `runs/automatic/`。换视频时建议指定不同的 `--output`。`annotated.mp4` 是无声标注视频，`observations.csv` 每行对应一个时刻的一个编号。`crossings.csv` 每个编号至多一条首次越线记录。`metadata.json` 保存输入摘要、模型配置和计时。`video.json.gz` 同时保存二值掩膜和报警信息。`frame` 从 0 开始。`time_s` 按解码帧号除以视频报告的帧率计算，适用于恒定帧率。可变帧率应以原始时间戳为准。

```sh
python src/auto_render.py --source data/traffic_clip.mp4 \
  --records outputs/auto/demo/video.json.gz --output runs/again.mp4 --stills 0 93 94 140
python src/auto_view.py --output runs/lab04-auto.html
```

### 同一段录像的设备对照

课堂图和复核页取自 CPU 输出。另用默认设备选择在 Apple M5 上复测完整录像。两次都从空状态开始。CPU 用时 464.3559 秒，MPS 用时 39.1636 秒。这里只测逐帧处理，各执行一次，未将模型加载和导出视频计入。两次运行所处的机器负载不同，MPS 的中型检测器还用了半精度。这个时间只描述实测过程。逐帧编号相同，质心平均距离为 0.060 像素，最大为 0.731 像素。两次的唯一报警都是 03 号在片段第 94 帧向下越线。

```sh
python src/auto_video.py --line 400 --device cpu --output runs/cpu
python src/auto_video.py --line 400 --device mps --output runs/mps
```

## 不用模型也能核对的内容

```sh
python src/auto_check.py
python src/auto_analysis.py --output runs/analysis
```

这两条只用标准库，在网页仓库下载的工程也可以运行。第一条从 `outputs/auto/matches/` 的逐帧可配对关系重新求解最大匹配、全片编号分配和事件匹配，并核对各视频和汇总表。它验证从配对证据到分数的计算，没有重新识别画面。第二条复算开发排序、同段配对重抽、车辆发现时间、天气与课堂轨迹的距离。配对重抽对两种方法使用相同的片段下标，固定随机种子 20261226，重复 5,000 次。样本含相似机位，区间只说明这批视频内的波动。

完整工程另有以下检查。前两项只用标准库。后两项需安装自动跟踪依赖。

```sh
python src/auto_check.py --full
python src/auto_evidence.py
python src/auto_tests.py
python src/auto_replay.py --keys U26 K02 K16
```

- `auto_check.py --full` 另核对三份封存清单与权重摘要。`auto_evidence.py` 检查输入、候选、预测的文件摘要和逐帧编号是否与评分记录一致，复核车身像素数和视频越线。脚本使用断言，请正常运行 Python。
- `auto_tests.py` 用构造输入检查空帧、中途出现、弱候选、重复检测、短暂消失、编号冲突、忽略区、遮挡、掩膜编码和越线方向。
- `auto_replay.py` 从缓存候选和光流重新执行融合、跨帧关联和编号恢复，逐帧比较全部框与编号。省略 `--keys` 可核对全部 81 段。它不打开参考标注。完整运行检测网络和重新评分需要下面的外部数据。

## 从图像重新运行

原始图像和上游标注不在发行包里。按[数据说明](reproduction.md)准备 UA-DETRAC 的 60 段训练视频及 CSV、KITTI Tracking 全部 21 段左相机训练视频和 `data_tracking_label_2.zip`、KITTI-MOTS 实例标注 `instances.zip`。可使用完整的 `ua_detrac_training_set.zip` 与 `data_tracking_image_2.zip`，也可以每段单独放在 `selected/U01.zip` 至 `selected/U60.zip` 和 `selected/K00.zip` 至 `selected/K20.zip`。保持源 ZIP 内部文件路径和图像原始字节不变。[逐段清单](outputs/auto/inputs.csv)记录源片名、图像摘要和独立计数。每段按顺序连接每张原始图像的二进制 SHA-256，再求整段 SHA-256。整包来自不同的压缩软件时，外层 ZIP 摘要可以不同。

以下为本次使用的 MPS 配置。CPU 用户将 `--device mps` 改为 `--device cpu` 并删除 `--half`。其他硬件与精度会带来数值变化，复核原提交时可保留发行包的候选。下列示例写入新目录，不覆盖提交记录。

```sh
DATA=/path/to/traffic
OUT=runs/all
python src/auto_detect.py --data "$DATA" --weights detector/yolo26m.pt \
  --device mps --half --size 1280 --batch 4 --split all --output "$OUT/medium"
python src/auto_detect.py --data "$DATA" --weights detector/yolo26n.pt \
  --device mps --size 960 --batch 4 --threshold 0.07 --split all --output "$OUT/nano"
python src/auto_motion.py --data "$DATA" --split all --output "$OUT/moves"
python src/auto_fuse.py --first "$OUT/medium" --second "$OUT/nano" \
  --split all --output "$OUT/joint"
python src/auto_predict.py --nano "$OUT/nano" --medium "$OUT/medium" \
  --joint "$OUT/joint" --motion "$OUT/moves" --split all --output "$OUT/tracks"
python src/auto_memory.py --tracks "$OUT/tracks" --split all
python src/auto_segment.py --tracks "$OUT/tracks/flow" --data "$DATA" \
  --device mps --rules single --split all --output "$OUT/pixels"
```

实际推理中，小模型已有 73 段图像摘要一致的候选，沿用 `outputs/real/proposals`，另算了 8 段，保存在 `outputs/auto/records/nano_extra`。中型模型对 81 段全新运行。主跟踪器的输入只由图像生成。等这些文件落盘后，再进行以下评分。

```sh
python src/auto_truth.py --data "$DATA" --split all --output "$OUT/ref"
python src/auto_inputs.py --data "$DATA" --truth "$OUT/ref" --output "$OUT/score/inputs.csv"
python src/auto_evaluate.py --truth "$OUT/ref" --tracks "$OUT/tracks" \
  --instances "$DATA/instances.zip" --pixels "$OUT/pixels/single" \
  --split all --methods nano medium dual velocity flow sensitive memory sensitive_memory \
  --output "$OUT/eval"
python src/auto_collect.py --input "$OUT/eval" --split all --memory --output "$OUT/score"
python src/auto_check.py --results "$OUT/score"
```

`auto_inputs.py` 另从路侧 CSV 和全部车身像素独立重建框，核对每个编号的每一帧。`auto_evaluate.py` 仅评分。主评测对帧内所有候选一对一配对，包括没有车辆标注的画面。旧的首框选取条件、首帧和时长限制均未沿用。按组看 `summary.csv`，按视频看 `videos.csv`，每个参考编号看 `vehicles.csv`，越线与遮挡见 `alarms.csv` 和 `recovery.csv`。

## 补充复核

以下命令在完整工程中使用已归档的预测，只需要准备对应原图与标注。`$OUT/ref` 来自上面的 `auto_truth.py`。

```sh
python src/auto_errors.py --truth "$OUT/ref"
python src/auto_fleet.py --data "$DATA"
python src/auto_grid.py --truth "$OUT/ref" --stage base --source mn
python src/auto_examples.py --data "$DATA" --truth "$OUT/ref"
python src/auto_road.py --data "$DATA" --video runs/road.mp4
python src/auto_mixed.py --data "$DATA" --output runs/K16.mkv
python src/auto_video.py --source runs/K16.mkv --device cpu --remember --output runs/mixed
python src/auto_mixed.py --records runs/mixed/video.json.gz --output runs/mixed/identities.csv
```

开发记录在 `outputs/auto/development`。`auto_grid.py` 去掉 `--stage` 与 `--source` 后可复算 69 个在线配置和 54 个录像后处理配置，逐列比较。`n`、`m1280`、`m1600` 分别为 960 像素小模型与两种长边的中型模型。`m960f` 是中型模型水平翻转预测。`both` 合并 m1280 与 m960f，`mn` 合并 m1280 与 n，`ln` 合并 m1600 与 n，`mn75` 只把未配对分数倍率从 0.56 改为 0.75。录像插值使用未来帧，不纳入在线方法选择。分割在开发组单独比较矩形、整图和局部方阵。默认直接调用 `auto_segment.py` 时须明确传入 `--rules single` 以重现本次选择。

`auto_fleet.py` 按 KITTI Tracking 原始框的 Car、Van、Truck 汇总发现与逐帧命中。框先按车辆整体配对，再按参考车型分组。它不评价细分类准确率。`auto_road.py` 复放 U26 的框与车身掩膜，图像文件从 1 编号，`road_tracks.csv` 及越线表用从 0 开始的帧索引。要重跑该片段的分割，给 `auto_segment.py` 加 `--keys U26 --rules single`，将 `--tracks` 指向默认模式的框。

`auto_mixed.py` 从左相机完整序列 0016 生成 10 帧每秒的 FFV1 无损本地录像，并逐帧验证解码后的像素。输出文件已存在时请换一个文件名。通用入口照常从空状态运行。两轮车记录只验证混合车流功能。骑行者参考框包括人和车，口径与自行车车身不同，未混入汽车分数。
