# 实验二　YOLO26 单目深度估计

[实验报告 PDF](https://github.com/Hyatzy/szu-computer-vision/blob/main/reports/02-depth.pdf) · [下载交互复核页](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab02-v4.0/lab02-review.html) · [完整工程 ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab02-v4.0/lab02.zip) · [全部实验](https://github.com/Hyatzy/szu-computer-vision/tree/main/labs)

**已知纸张尺寸时，可以直接用相机几何测距。** 如果只给目标图上的查询位置，则用另一张照片校准网络。要判断模型对室内各处的预测能力，重点看整图误差。

| 测什么 | 可用信息与方法 | 评分范围 | 平均绝对误差 |
| --- | --- | --- | ---: |
| 手机测点 | 课程预缩放，768 单次 | 两图六点 | 2.073 m |
| 自动定位与测距 | 目标 A4 的外形、尺寸和相机内参 | 两图六张纸 | 1.82 cm |
| 支承面测距 | 同图另两张 A4 和目标下沿中点 | 轮流留出六个目标 | 5.51 cm |
| 跨图网络校准 | 另一图三张 A4，预滤波后五档取中位数 | 两图六点 | 6.87 cm |
| Depth8 整图 | 四张训练图定倍率，640 翻转平均 | 四张验证图 | 22.73 cm |
| Depth8 整图 | 排除重合房间后学习单次校准，再用四张训练图统一定标 | 四张验证图 | **16.80 cm** |
| NYU 整图 | 训练房间学习校准，单次前向 | 654 张测试图 | 43.73 cm |
| NYU 整图 | 训练房间学习校准，五次前向 | 654 张测试图 | 43.33 cm |

下载 HTML 后可直接用浏览器打开，切换测点和预测方案。在手机测距中选自动定位、支承面或跨图网络方案，再切换原图、亮度、JPEG 或模糊。建议先看 B3 模糊前后的读数。切到“整图深度”，默认展示课程示例图 V4。拖动分界线，比较原始 768 与右侧选中的单次学习校准、五次学习校准或 640 翻转校准。MAE 为平均绝对误差，越小越好。整图先按有效像素求值，再对每张图等权平均。

## 手机测距　同一部手机，两组摆放

A、B 是地板和桌面场景，各有三张近似正对镜头的完整 A4 纸，距离为 0.8 至 3.0 m。玻璃隔墙图 C 用于约束镜头畸变和检查误检。三图均为自摄，A、B 也参与了方法选择。[卷尺记录](measurements.csv)

### 从整张照片找到 A4

![由笔迹搜索纸边，自动检出两幅原图中的六张 A4，图中显示纸箱所在区域](results/calibration/auto_paper.png)

[自动定位](auto_paper.py)从白纸上的深色笔迹向四周找边，用 210 × 297 mm 的长宽比筛选，再按纸色细化轮廓。笔迹提供位置和大小，无须识别数字。去畸变后取纸张两条长边的平均像素高度 *h*。相机焦距为 *f* 像素时，近似正对镜头的纸面深度为 *Z* = 0.297 × *f* / *h* 米。

在实验副本中移除粗角点表 `markers.csv` 和包含卷尺距离的 `measurements.csv`，只保留程序、原图和内参复跑，轮廓和预测文件完全一致。评分时才读回测点，要求纸面与内部测点一一对应。

原图和四种变体都匹配了六张纸，玻璃图 C 在五种条件下均无误检。亮度分别乘 0.8 和 1.2、JPEG 质量 70、高斯模糊 σ = 2 像素时，纸高 MAE 依次为 1.99、1.99、1.95、2.21 cm。这些是同一批照片的重复定位试验。[逐点估计](results/calibration/auto_points.csv) · [五种条件](results/calibration/auto_scores.csv)

<details>
<summary>相机标定、粗角点和同图卷尺参照</summary>

用同镜头九幅体育场远景自标定。五张奇数帧提供 2,913 对匹配。四张偶数帧的匹配交替分组，一组估计旋转，其余 1,061 对检验。联合远景与 C 的两条玻璃边后，焦距为 952.43 像素（1280 × 960 坐标），留出误差中位数由 EXIF 近似的 3.20 降至 0.52 像素。直边偏差中位数由仅用远景的 0.76 降至 0.38 像素，仍高于未校正的 0.31 像素。[标定图](results/calibration/joint.png) · [内参](results/calibration/joint_cameras.csv)

若预先给出[粗角点](markers.csv)，纸色法的六点 MAE 为 **1.80 cm**。初始坐标分别扰动 ±4 像素的 1,000 次试验中，加入纸色后 MAE 的第 95 百分位由 4.26 降至 1.82 cm。[扰动图](results/calibration/edge_stability.png) · [统计](results/calibration/edge_summary.csv)

每图若另给 1 号纸的卷尺距离，只评其余四点。远景标定校正畸变后，按同一批纸边的高度比计算，MAE 从 3.79 降至 1.12 cm。固定宽搜索范围得 0.78 cm，两个方案都在这四个点上比较过。[同图参照](results/calibration/anchor.png) · [几何对照](results/calibration/geometry_scores.csv)

</details>

### 用同一平面上的两张纸推算第三张的距离

[支承面法](ground.py)假定三个目标的下沿中点接触同一水平面。每次用同图另两张 A4 的纸高估计距离，拟合落脚位置和逆深度的关系。目标测距只取自动轮廓的下沿中点。用背景竖线校正相机横滚后，六点 MAE 从 9.37 降至 **5.51 cm**。在 1280 × 960 坐标中把脚点上下各移一像素，预测平均变化 1.74 cm。纸边是否贴合支承面未经独立测量，定位仍依靠 A4 外形和笔迹，换成任意物体时还需重新验证。[留一预测](results/calibration/ground_predictions.csv) · [敏感性](results/calibration/ground_summary.csv)

### 在另一张照片上校准网络

先用 A 校准 B，再反向复测。每个测点取 5 × 5 窗口中位数。用源图三个网络读数和纸高法距离拟合直线，校正整体比例和偏差。斜率与截距固定后用于目标图，拟合时不使用目标图的纸高或卷尺距离。表中单位为厘米，横纵各平移 −2 至 2 个原图像素，目标样点随图像同步移动。

| 源图定位与每图推理方式 | 原图 MAE | 25 个位置平均 | 最差位置 |
| --- | ---: | ---: | ---: |
| 粗角点，640 平移五次取均值 | 8.13 | 12.81 | 19.84 |
| 自动定位，640 单次 | 8.25 | 14.38 | 25.26 |
| 自动定位，五档中位数 | 16.74 | 16.90 | 34.47 |
| 自动定位，预滤波后取五档中位数 | 6.87 | 11.95 | 19.29 |

首行在 640 输入上平均原图与上下左右各移一像素的结果。末行先做高斯预滤波（强度 0.1），降低细纹在缩图时的影响，再对 576、608、640、672、704 五档取中位数。相比自动定位的 640 单次，末行在 16/25 个位置降低了误差。

[预滤波实验](antialias.py)实际运行 1,000 次前向计算（两图 × 四档滤波 × 五种尺寸 × 25 个位置），复用读数比较 16 种方案。**6.87 cm** 是在相同六点上选出的原图结果。位置试验保持原图亮度和清晰度。[前期 240 种组合](results/calibration/phone_scores.csv) · [平移融合](results/calibration/offset_scores.csv) · [滤波读数](results/calibration/filter_raw.csv) · [全部方案](results/calibration/filter_scores.csv)

### 只改变待测图的亮度和清晰度

[成像扰动实验](photometric.py)固定另一张原图的纸高、网络读数和拟合系数。只改变待测图，在原坐标重新预测。MAE 和读数变化均以厘米计。读数变化是五档预测相对原图的平均绝对变化。改善点数统计五档预测比单次预测更接近卷尺值的次数。

| 待测图 | 640 单次 MAE | 预滤波五档 MAE | 读数变化 | 改善点数 |
| --- | ---: | ---: | ---: | ---: |
| 原图 | 8.25 | 6.87 | — | 4/6 |
| 亮度 × 0.8 | 11.23 | 6.12 | 4.26 | 4/6 |
| 亮度 × 1.2 | 33.11 | 11.75 | 17.10 | 6/6 |
| JPEG 质量 70 | 9.28 | 7.09 | 6.17 | 3/6 |
| 高斯模糊 σ = 2 像素 | 38.66 | 30.14 | 25.89 | 4/6 |

四种扰动共 24 次读数，单次和五档的 MAE 分别为 23.07 和 **13.78 cm**。五档方案有 17 次更接近实测值。五档误差最大的是高斯模糊 σ = 2 像素条件下的 B3。该点卷尺实测 2.50 m，五档预测由原图的 2.531 m 变为 2.987 m，读数变化 45.58 cm，与卷尺相差 **48.66 cm**。四种变化都来自原来的两张照片，只能说明这两张照片中预测对成像变化的敏感程度。[逐尺度读数、系数与误差](results/calibration/photometric.csv)

## Depth8　校准能否改善整幅深度图？

四张训练图用于定倍率，四张验证图共 1,252,894 个有效像素。对每张训练图取参考值与预测比值的对数均值，再对四个均值等权平均并取指数。640 水平翻转还原后与原方向预测取均值，对应的统一倍率为 0.846963。表中是逐图 MAE，单位为厘米。

| 方法 | V1 | V2 | V3 | V4 | 四图均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 768 原始 | 69.99 | 25.64 | 18.54 | 63.06 | 44.31 |
| 768 定标 | 18.47 | 22.60 | 33.45 | 30.95 | 26.37 |
| 640 翻转平均 | 66.51 | 35.13 | 13.77 | 57.10 | 43.13 |
| 640 翻转平均后定标 | 22.24 | 12.85 | 20.02 | 35.83 | 22.73 |

640 翻转定标后的绝对相对误差均值为 15.24%，δ₁ 为 82.71%。V3 的 MAE 却高于原始 768。依次少用一张训练图，四图 MAE 在 22.65 至 30.31 cm 之间。若把手机六点的倍率 0.5056 直接套到 768，误差反而升至 76.62 cm。四张验证图已用于方案比较，结论限于小样本复测。[倍率来源](results/calibration/depth8_factors.csv) · [逐图结果](results/calibration/depth8_per_image.csv) · [删图检验](results/calibration/depth8_folds.csv)

**跨数据集重合。** 用灰度缩略图逐一比对，Depth8 的训练图 0448、0962 同时属于 NYU 官方测试组，验证图 0451、0532 分别属于 NYU 训练组、测试组。使用 Depth8 倍率时，完整 NYU 测试组的结果受训练图重合影响，需另看剔除这四张图所在房间的结果。[彩色帧匹配方法](nyu_eval.py)

![课程示例对应的 V4，依次为原图、768、640 翻转定标和 Kinect 参考深度](results/calibration/v4.png)

**课程示例和本次复测用的是同一张 V4。** 课程示例图 2 标注 MAE 为 0.64 m，原始 768 复测为 0.631 m。该图预测均值为 2.117 m，Kinect 参考均值为 1.486 m。校正偏大的尺度后，768 在 V4 上优于 640 翻转方案。图中共用 0.5 至 3.0 m 色标，计算误差时保留全部有效深度。

## NYU Depth V2　只给一张室内彩色照片

沿用官方 [训练与测试图号](results/nyu/split.csv)。训练组 795 张、249 个房间，测试组 654 张、215 个房间，两组房间名无交集。只训练附加校准层，冻结 YOLO26n-depth。推理只读同一张 RGB 图，不给该图的深度、纸张尺寸或比例尺。

- **单次**复用 768 预测和网络中间特征。**五次**另加 640 × 640 和 576 × 768 各两个朝向。先将翻转预测还原并与正向取均值，再对三种尺寸取几何平均。
- 校准层在 48 × 64 网格上预测对数深度修正量。先从训练房间中留出 174 张做开发，用其余 621 张拟合。单次和五次分别选第 22、9 轮，再用全部训练图各重训两次，平均两个随机种子的修正量。[开发集划分](results/nyu/development.csv) · [训练曲线](results/nyu/learning.png) · [重训记录](results/nyu/refit.csv)

下表三项 Depth8 倍率都使用过 NYU 测试图 0448、0962 的参考深度，全组结果不属于独立测试。**去重列**保持模型和倍率不变，按房间名排除与四张匹配图同房间的全部测试照片，剩余 644 张、212 个房间。NYU 训练组倍率与附加校准层只用 NYU 训练组的深度。上游预训练是否用过 NYU 图像尚不明确。[重叠图核对](results/nyu/overlap.csv)

| 输入与校准 | 前向 | 全组 MAE | 去重 MAE | 全组 AbsRel | 全组 δ₁ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 768 原始 | 1 | 66.80 | 66.98 | 30.11% | 53.19% |
| 768 加 NYU 训练组倍率 | 1 | 55.96 | 56.19 | 22.38% | 63.33% |
| 768 加 Depth8 倍率 | 1 | 56.59 | 56.84 | 21.40% | 63.34% |
| 640 翻转加 Depth8 倍率 | 2 | 53.75 | 53.93 | 20.09% | 65.00% |
| 576 × 768 翻转加 Depth8 倍率 | 2 | 56.67 | 56.85 | 21.38% | 62.50% |
| 多尺寸几何平均 | 5 | 61.99 | 62.23 | 27.32% | 57.08% |
| 单次学习校准 | 1 | 43.73 | 43.88 | 17.10% | 74.76% |
| 五次学习校准 | 5 | 43.33 | 43.41 | 16.63% | 74.90% |

MAE 单位为厘米。按 640 × 480 全帧中有限且为正的补全深度评分，所有方法共享有效像素。AbsRel 是绝对误差与参考值之比的均值。δ₁ 是预测与参考互为比值均小于 1.25 的像素比例。这里采用本实验的全帧评价方式。[18 种方案汇总](results/nyu/metrics.csv) · [逐图明细](results/nyu/per_image.csv)

![去重后五次校准和原始预测的逐图配对及房间重抽区间](results/nyu/paired.png)

去重后，五次校准在 522 张图上降低了 MAE，187 个房间的平均误差降低。相对原始 768，逐图 MAE 差值均值为 -23.57 cm。以房间为单位有放回重抽 3,000 次，95% 区间为 -26.51 至 -20.70 cm。负值表示误差降低。改用[未补洞的传感器有效点](results/nyu/raw_sensor.csv)，去重后的原始、单次与五次 MAE 分别为 64.57、40.27、39.83 cm。

**同图有已知距离时另算。** 在 3 × 3 网格中心取参考深度，按参考与 768 预测之比的中位数缩放。全组分别给 0、1、5、9 个参考点时，MAE 为 66.80、49.34、40.67、39.62 cm。所有方案均从评分中去掉这九个位置。[同图参照明细](results/nyu/anchor.csv)

**日常推理推荐单次校准。** 在官方 654 张测试图上，单次校准把 MAE 从 66.80 cm 降至 43.73 cm。五次推理为 43.33 cm。两者按图配对，五次减单次的差值为 −0.40 cm，按房间重抽的 95% 区间为 −1.12 至 +0.33 cm，包含零。在 Apple M5 CPU 上使用 8 个线程，单次与五次方案的耗时中位数分别是 132.48 和 480.38 ms。[差值与区间](results/nyu/tradeoff.csv)

### 跨设备复测与推理代价

将 NYU 模型直接用于自摄手机图，保留课程预缩放和测点，不再使用 A4 或手机实测距离校准。耗时另在同一幅 NYU 测试图上测量，每种方法预热 2 次，再交替运行 12 次。包括预处理、推理与校准，排除权重加载和文件读写。前向次数只计 YOLO，新增参数量含两个校准层实例。[手机逐点结果](results/nyu/phone_points.csv) · [计时记录](results/nyu/timing.csv)

| 方式 | 前向 | 新增参数量 | CPU 中位数（ms） | 手机六点 MAE（m） |
| --- | ---: | ---: | ---: | ---: |
| 768 原始 | 1 | 0 | 123.7 | 2.073 |
| 单次学习校准 | 1 | 51,474 | 132.5 | 0.668 |
| 五次学习校准 | 5 | 51,666 | 480.4 | 0.644 |

迁回 Depth8 时，选轮次和重训都排除与 Depth8 重叠的房间，剩余 792 张训练图、248 个房间。另比较使用四张 Depth8 训练图统一定标、按同来源两张训练图分别定标的结果。所有列都在原来的四张验证图上评分。[训练图号](results/nyu/external/development.csv) · [逐图结果](results/nyu/external/per_image.csv) · [对照图](results/nyu/external.png)

| Depth8 四图 MAE（cm） | 直接使用 | 四图统一倍率 | 同来源两图倍率 |
| --- | ---: | ---: | ---: |
| 768 原始 | 44.31 | 26.37 | 30.74 |
| 640 翻转 | 43.13 | 22.73 | 29.58 |
| 576 × 768 翻转 | 37.54 | 24.41 | 34.10 |
| 单次学习校准 | 32.03 | 16.80 | 18.93 |
| 五次学习校准 | 32.00 | 18.66 | 19.74 |

单次学习校准后，用四张训练图估计统一倍率 1.1792。V1 至 V4 的 MAE 分别是 12.52、20.55、13.01、21.14 cm，等权平均为 **16.80 cm**，δ₁ 为 94.01%。课程示例图 2 对应 V4，MAE 从 63.06 cm 降至 21.14 cm。V2 上原有 640 翻转校准更准，误差为 12.85 cm。四图均值使用同一种方法，没有逐图择优。[各方案逐图对照](results/nyu/external/metrics.csv)

<details>
<summary>课程复现、早期方案与点云</summary>

- 街景来自 Ultralytics，用于复现推理流程。手机课程预缩放后，384 与 768 的六点 MAE 分别为 4.079、2.073 m。原图直缩至 768 为 1.632 m。用另一图三点的卷尺倍率中位数后为 21.76 cm。[课程记录](results/summary.csv) · [缩放对照](results/prescale/summary.csv) · [跨图定标](results/validate/calibration.csv)
- 旧版用粗角点和另一图的卷尺读数估计纸高比例常数，六点 MAE 为 3.47 cm。[原始读数](results/markers/measure.csv) · [早期扰动](results/markers/stability.csv) · [纸边复核](results/calibration/paper_edges.png) · [相机留出检验](results/calibration/intrinsics.png)
- Depth8 原八档加翻转共 16 次，取中位数得到 39.42 cm。[双尺寸对照](results/validate/depth8.png) · [融合误差图](results/ensemble/compare.png) · [训练组排序](results/ensemble/ranking.csv) · [验证组逐图结果](results/ensemble/val.csv)
- [原始点云](results/validate/cloud.png)使用 EXIF 近似内参。[两场景点云](results/calibration/phone_clouds.png)使用远景标定和跨图 A4 姿态校准。只有六个点有卷尺记录，其他位置供观察。

</details>

## 复核与重跑

解压完整工程 ZIP，进入 `lab02`。建议用副本和独立的 Python 3.12 环境。主分支保留脚本、图表与配置。权重、自摄原图、Depth8、预测数组和 PLY 在 ZIP 中。

**离线核对已有结果**只需安装 NumPy。脚本只读，不加载模型。

```bash
python verify_results.py
```

**试一张照片**无需下载 NYU 数据。安装依赖后可离线运行。以下示例使用课程图 2 对应的 V4，也可替换为本地室内照片。输出目录内的 `preview.png` 显示原图和两幅同色标预测，`corrected.npy` 保存单位为米的深度。改用 `--mode fusion` 可运行五次方案。这个入口使用 795 张图拟合的完整校准器。严格排除重合房间的 Depth8 数值请用 `external.py` 复核。

```bash
python -m pip install -r requirements-nyu.txt
python apply_calibration.py --input depth8-png/images/val/kv2_kinect2data_002499_2014-05-25_16-55-43_094959634447_rgbf000208-resize.jpg --mode single --out demo
```

<details>
<summary>单独运行自动测距、脚点和网络校准</summary>

使用完整包中已有的联合内参。在同镜头、同方向、未经缩放的 4096 × 3072 横拍原图上，`--input` 直接打印检测框和距离。`--predict-only` 另行批量预测，`--score-only` 再用测点表评分。

```bash
python -m pip install -r requirements.txt
python auto_paper.py --input photos/IMG_20261223_095121.jpg
python auto_paper.py --predict-only
python auto_paper.py --score-only
python ground.py --predict-only
python ground.py --score-only
python antialias.py --predict-only
python antialias.py --score-only
python photometric.py
```

自动定位与支承面预测无需测点表。网络仍需要查询坐标。若要隔离卷尺值，可在 `antialias.py --predict-only` 后附 `--positions positions.csv`，按原表顺序仅保留 `scene,id,x,y` 四列。

</details>

<details>
<summary>重跑课程、标定、几何与 Depth8 实验</summary>

在工程目录依次执行。以下脚本会覆盖对应的结果文件。标定默认使用包内九张远景裁片，角点扰动每档执行 1,000 次。

```bash
python -m pip install -r requirements.txt
python run.py
python figures.py
python 误差复核.py
python optimize.py
python validate.py
python ensemble.py
python marker_depth.py
python selfcal.py
python paper.py
python phone_transfer.py
python shift_test.py
python joint.py
python stability.py
python auto_paper.py
python ground.py
python offsets.py
python antialias.py
python photometric.py
python multiscene.py
python calibration_figures.py
python verify_results.py
```

</details>

<details>
<summary>重训 NYU 校准层，复测迁移并重建交互页</summary>

[NYU Depth V2 数据说明](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html)提供数据来源与使用条件。完整 ZIP 不含约 2.97 GB 的 [nyu_depth_v2_labeled.mat](https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat) 和 [splits.mat](https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat)。数据集来自 Nathan Silberman、Pushmeet Kohli、Derek Hoiem 与 Rob Fergus。请将这两个原文件放在工程旁的 `nyu-data` 文件夹。原始数据和预测缓存共需预留约 15 GB 磁盘空间。

下载后可按文件名核对 SHA-256。

```text
2d724b0c0ab358aa1ce5df855e5bd14a2279ab7202efe22f32a30d612dcb86aa  nyu_depth_v2_labeled.mat
6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee  splits.mat
```

```bash
python -m pip install -r requirements-nyu.txt
python nyu_eval.py overlap ../nyu-data
python nyu_eval.py cache ../nyu-data
python calibrator.py ../nyu-data
python score_nyu.py ../nyu-data
python device_test.py
python timing.py ../nyu-data
python calibrator.py ../nyu-data --external
python external.py
python nyu_figures.py
python verify_results.py
python review.py
```

`python score_nyu.py --summary-only` 可只从逐图 CSV 重算 NYU 汇总。重建交互页时先安装 `requirements-nyu.txt` 中的依赖，再执行 `python review.py`。脚本用包内照片、模型、校准参数和结果生成 `results/review.html`，无须原始 MAT 文件。直接打开已生成的 HTML 只需浏览器。

</details>

自摄照片已去掉定位元数据。使用 [Ultralytics 8.4.220](https://github.com/ultralytics/ultralytics/tree/v8.4.220)、[YOLO26n-depth 权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-depth.pt) 和 [Depth8 PNG 数据](https://github.com/ultralytics/assets/releases/download/v0.0.0/depth8-png.zip)。Depth8 的毫米值除以 1,000 得米，零值无效。完整包附 `LICENSE-AGPL-3.0`。
