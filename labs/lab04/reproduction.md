# 实验四的复现和逐帧核对

[实验主页](README.md) · [外测规则](protocol.md) · [课堂遮挡对照](course_test.md) · [完整工程](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v5.0/lab04.zip) · [离线复核页](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v4.0/lab04-review.html)

本页复现给定第一帧车辆框的原任务。自动找出车辆、为中途来车编号和批量分割，见[全自动跟踪](automatic.md)。两部分共用同一组原始图像，全自动实验另加入 8 段车载视频。

## 最快的核查方式

下载离线复核页，用浏览器打开。页面内的图片、标注和轨迹都随文件保存。每一幅裁剪图可以单独隐藏原预测或融合预测。展开关键帧全景后，可按车号逐个查看当帧的全部入选目标。先看相邻车辆相互遮挡的例子，再到对应视频查看每辆车的得分。图中样例为评分后挑选，包含成功和失败。汇总表使用所有符合条件的轨迹。

在 `lab04` 下运行以下命令。推荐 Python 3.12，不加 `-O`。这些检查只用标准库，不会覆盖实测表，也无需模型、视频或网络。GitHub 的主分支也能运行这组命令。

```bash
python src/test_traffic.py
python src/traffic_metrics.py
python src/traffic_conditions.py
python src/traffic_audit.py
python src/course_gate.py --check
python src/course_gate.py --folder outputs/real/course/stress --check
```

- `traffic_metrics.py` 从五份逐帧记录重建逐车、逐视频、越线、错跟和重叠结束后的分数，并按视频成对重抽 5,000 次。检查各方法是否用了同一首框、起始掩膜、目标编号和参考时刻。新表与已发布的表逐文件比较。
- `traffic_conditions.py` 从帧号和遮挡分组重算天气、车身遮挡和恢复结果。
- `traffic_audit.py` 用独立实现重新计算每辆车的均值、连续错跟、缺失预测和首次越线。完整包还可运行 `python src/traffic_audit.py --full`，附加核对代码、协议、权重和检测缓存的输入摘要。
- `course_gate.py` 仅根据两种方法的轨迹切换，然后才读取八帧的轮廓得分。`test_traffic.py` 覆盖时窗边界、标注空缺、目标丢失和跨版本求和等十组情况。

## 原始输入从哪里来

课堂视频已包含在完整工程内。外部测试使用以下数据集。下载须遵守各发布方的使用条件。原始视频、全量标注和下载凭证均不随工程分发。将表内文件放入同一个目录，例如 `../traffic-data`。评分使用路侧图像包内的 CSV 和车载图像对应的实例掩膜，天气和遮挡分组还需要两套补充标注。

| 本地文件 | 发布来源和读取范围 |
| --- | --- |
| `ua_detrac_training_set.zip` | [UA-DETRAC 论文，Wen 等](https://arxiv.org/abs/1511.04136) · [abhineet123 整理的图像和 CSV](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/72045f434a646e6dc9b04e251a4108705cdfa5bf)。取每个 `detrac_编号_MVI_原序号` 目录的 `annotations.csv` 及前 200 张 JPEG。保留原图编码。 |
| `ua_train_xml.zip` | [UA-DETRAC 原始标注镜像，第 2 版](https://www.kaggle.com/datasets/bratjay/ua-detrac-orig/versions/2)。可将原包另存为此名，或只保留训练 XML。内部路径须含 `Train-Annotations-XML` 并以 `/MVI_原序号.xml` 结束。提供天气、相机状态和参与遮挡关系的编号。 |
| `data_tracking_image_2.zip` | [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) · [左彩色相机图像](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip)。读取 `training/image_02/四位序列号/`。 |
| `instances.zip` | [KITTI-MOTS，Voigtlaender 等](https://arxiv.org/abs/1902.03604) · [项目页](https://www.vision.rwth-aachen.de/page/mots) · [16 位实例 PNG](https://www.vision.rwth-aachen.de/media/resource_files/instances.zip) · [序列划分](https://github.com/VisualComputingInstitute/mots_tools/tree/master/mots_eval)。只评车辆类别，实例值 1000–1999。 |
| `data_tracking_label_2.zip` | [KITTI Tracking 原标注](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_label_2.zip)。以 `Car` 的原编号加 1000 匹配 MOTS，核对位置后才使用遮挡等级。 |

同样支持精简存储。在数据目录内以 `selected/U01.zip` 至 `selected/U60.zip` 及 `selected/K02.zip` 等单段压缩包代替两套大图像包，保持原始内部路径、原图和路侧 CSV 的字节不变。车载需要的 13 个序列见[分组](protocol.md)。程序优先读取单段压缩包。`outputs/real/inputs.csv` 记录 73 段共 15,671 张输入帧。`images_sha256` 按帧序连接各图像文件的 SHA-256 二进制摘要后再计算一次 SHA-256。`archive_sha256` 只适用于本次精简压缩包。重新压缩可改变后者。

## 从视频重跑

解压完整工程，进入 `lab04` 目录，在独立 Python 3.12 环境安装 `requirements.txt`。随包的 MobileSAM 采用官方 `vit_t` 权重。实际外测在 Apple Silicon 上使用 MPS，课堂回测使用 CPU。Linux 或 Windows 可把 `mps` 改为 `cpu` 或可用的 `cuda`。设备和库版本会影响临界点的输出。以下命令按 macOS 或 Linux 终端书写，结果写入新目录，原表保留。

```bash
python -m pip install -r requirements.txt
DATA=../traffic-data
OUT=rerun
python src/traffic_eval.py --data "$DATA" --device mps --split all \
  --proposals outputs/real/proposals --output "$OUT/parts" --masks "$OUT/masks"
python src/traffic_metrics.py --work "$OUT/parts" --output "$OUT"
python src/traffic_conditions.py --data "$DATA" --output "$OUT"
python src/traffic_inputs.py --data "$DATA" --output "$OUT"
python src/traffic_masks.py --instances "$DATA/instances.zip" --masks "$OUT/masks" --output "$OUT" --write
```

- 可先把 `--split all` 改为 `--keys U03 K12`，用两个开发片段试运行第一条模型命令。全量核对时请另用空目录。中断后用相同选项加 `--resume` 续跑。默认 `--split dev` 只跑开发组。全部五种方法需要相同的首框和视频。缓存重复使用整图编码，不能据此计算在线帧率。
- 如果只想从原标注核对发布结果，在完整包内运行 `python src/traffic_inputs.py --data "$DATA"` 和 `python src/traffic_masks.py --instances "$DATA/instances.zip"`。前者独立筛选首框、轨迹与越线时刻，后者解包五种方法的车载二值掩膜，逐像素计算本车交并比及重合最多的其他车。
- 如需重做检测，先安装 `requirements-detection.txt`，然后运行 `python src/traffic_detect.py --weights detector/yolo26n.pt --data "$DATA" --split all --device mps --output "$OUT/proposals"`。把模型命令中的 `--proposals` 改到新目录。检测使用 YOLO26n、输入边长 960、置信度下限 0.07、批量 4，保留汽车、公交车、卡车。详见[检测器来源与许可](detector/README.md)。整个跟踪过程中，检测器从图像独立提取候选，跟踪器只能访问当前时刻的候选。两种预训练模型都没有在此次数据上微调。
- `evaluation.sha256` 和 `course.sha256` 分别记录外测与课堂切换试验的方案和程序版本。开发组选择结束后才开始保留组评测。重跑时请将开发分数和保留分数分开。
- 原表用 Python 3.9 生成。用 Python 3.12 复核时，内置求和的舍入差异影响了 `tracks.csv` 的两个末位。发布脚本改为按原顺序逐项相加，两个版本重建的各表逐字节一致。预测、原表、方法顺序与判定规则均未调整。`evaluation.sha256` 同时列出发布脚本和[评测时的脚本快照](outputs/real/development/traffic_metrics.py.gz)。快照解压后的 SHA-256 为 `7953eed8bbb15dfdb6d8ddc0a59751c9c47883064ed0dfc18013ff9bbcad3f71`。

## 为什么选这五种方法

开发阶段在 17 段视频的 255 条轨迹上比较了[九种方案](outputs/real/development/full_summary.csv)。其中 `visual` 在光流不足时使用模板，`guided` 引入检测候选，`guard7` 增加全局运动和静止保护，`guard` 再根据速度改变重分割频率。路侧组中 `guard` 的平均框 IoU 为 0.836，出现 7 条持续错跟。`identity` 将接受检测的条件收紧，路侧框 IoU 为 0.830，持续错跟降到 3 条，车载掩膜 IoU 由 0.646 升至 0.657。保留组检验时选用后者，并与原透视、纯光流、固定重分割及去掉检测的同结构方法比较。

另在 U01、U03、K00、K03、K04、K12 上单独比较了[每 3 帧更新及局部放大](outputs/real/development/subset_summary.csv)，分别对应 `dense` 与 `zoom`。这里只涉及 70 条轨迹。两张表均附同名的 `videos` 和 `tracks` 明细，来自开发组，不与保留组相加。复跑时可把以下参数分别加到开发组的 `traffic_eval.py` 和 `traffic_metrics.py --work` 命令，务必分开输出目录。

```text
--methods perspective flow refresh visual guided guard7 guard no_detector identity --keys U01 U02 U03 U04 U05 U06 U07 U08 U09 U10 U11 U12 U13 K00 K03 K04 K12
--methods perspective dense zoom identity --keys K00 K03 K04 K12 U01 U03
```

## 课堂遮挡与插图

```bash
python src/course_transfer.py
python src/course_transfer.py --stress
python src/traffic_cases.py --data "$DATA" --cache samples.json --html review.html
python src/traffic_figures.py --samples samples.json --out figures
```

前两条使用工程随附的课堂原片和检测候选，重写 `outputs/real/course` 与 `stress` 下的结果。若自行计算候选，给这两条命令追加 `--weights detector/yolo26n.pt` 并安装检测依赖。后两条使用发布的逐帧记录、原始图像和可见车身标注，重画交互页面和静态图。绘图需中文字体，如 Noto Sans CJK SC。`samples.json` 是可以删除的中间文件。

## 读表时的约定

下列相对路径均以 `outputs/real/` 为起点。路侧时间从第 1 帧开始，车载时间从第 0 帧开始，课堂回测沿用原视频第 110–250 帧。

| 文件 | 含义 |
| --- | --- |
| `coverage.csv`、`manifest.csv` | 独立统计的样本范围，以及分方法的输入摘要、排除数、提示数、解码次数。 |
| `summary.csv`、`paired.csv`、`vehicle_pairs.csv` | 按车均值、视频等权均值、逐帧指标、长轨迹与配对差值区间。`track_iou` 是报告主指标。最后一表按同一车辆比较，记录均值升降和持续错跟的新增与减少，使用逐车表保留的十位有效数字。 |
| `frames/*.csv.gz`、`tracks.csv`、`videos.csv` | 按帧、按车、按视频的结果。坐标为左上角和右下角，`g` 表示参考，`p` 表示预测。`seed=1` 不计分。空预测计零。`sustained` 表示至少连续三帧更贴近邻车，且和该邻车的 IoU 超过 0.5，各帧邻车编号允许不同。 |
| `crossings.csv`、`lines.csv`、`alarm_errors.csv` | 参考与报警时间、三种容差、提前或延迟超窗、全程未报及未越线却报警的次数。超窗同时记误报和漏报。另列命中后回看整条轨迹的平均 IoU 低于 0.5 或持续错跟数量，两项可能交叉。这一项为观察案例后的补充分析。 |
| `episodes.csv`、`recoveries.csv` | 按几何重叠或标注中断定义的事件。几何重叠没有前后顺序。 |
| `alignment.csv`、`frame_conditions.csv.gz`、`weather.csv`、`occlusion.csv` | 分组前的编号与位置对齐、天气和车身可见程度。无法匹配的时刻仍参加主评测。 |
| `clear_events.csv`、`clear_summary.csv` | KITTI 跟踪标注由至少三帧遮挡回到完全可见时的首帧与五帧恢复。`complete5_ok` 只统计有完整五帧记录的机会。 |
| `mask_check.csv`、`kitti_masks/` | 车载像素交并比核对记录及完整包内的预测掩膜。车辆编号和帧号确定每个压缩文件中的条目。 |
| `cases.json`、`figures/` | 事后选取的示例及报告插图。所有轨迹均在选图前计分。 |
