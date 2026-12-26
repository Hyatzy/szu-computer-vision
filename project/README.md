# NightVision-X · 实现与复现

[直接使用本机算力](https://hyatzy.github.io/nightvision-x-browser/) · [魔搭创空间](https://www.modelscope.cn/studios/hyatzywww/NightVision-X) · [报告](../reports/05-nightvision-x.pdf) · [课堂演示](../reports/NightVision-X.pptx)

## 选择运行方式

本目录供在线查阅核心代码、参数和统计结果。运行时请下载 [v1.0.0 发布包](https://github.com/Hyatzy/szu-computer-vision/releases/tag/v1.0.0)，模型、第三方依赖文件和完整实验记录按用途分别打包。

| 下载 | 内容与启动方式 |
| --- | --- |
| [浏览器版](https://github.com/Hyatzy/szu-computer-vision/releases/download/v1.0.0/NightVision-X-browser.zip) | 解压后进入 NightVision-X-browser，运行 `python3 -m http.server 8732 --bind 127.0.0.1`，访问 [本机站点](http://127.0.0.1:8732/)。包内有 ONNX 模型、WebAssembly 运行时、示例与图表。 |
| [Python 实验工程](https://github.com/Hyatzy/szu-computer-vision/releases/download/v1.0.0/NightVision-X-python.zip) | 解压后按 README 安装对应平台的 PyTorch 与 requirements.txt 依赖，再执行 `python app.py`。复现说明.md 给出逐图记录、置信区间与复跑命令。正式版本对应 1237bf0 和 Multinex e15790a。 |
| [魔搭部署包](https://github.com/Hyatzy/szu-computer-vision/releases/download/v1.0.0/NightVision-X-modelscope.zip) | 将解压目录内的文件放到 Gradio 创空间根目录。入口为 app.py，附带 CPU 配置、权重、示例与标注。视频限前 60 帧，长边 480 像素。 |

## 从代码读到结果

1. [局部融合](methods/lam.py) 用原图的局部亮度计算权重。暗处主要使用 Multinex，亮处保留更多原图信息。[参数文件](configs/params.yaml) 中的阈值为 0.15 和 0.65，高斯平滑 σ 为 15。
2. 对照 [增强评估](experiments/enhance_eval.py) 和 [检测评估](experiments/detect_eval.py)。[统计脚本](experiments/stats_ci.py) 从逐图记录估计配对差值的区间。浏览器版本的推理实现见 [app.js](browser/app.js)，云端部署脚本见 [build_modelscope.py](tools/build_modelscope.py)。
3. 查阅 [正式结果汇总](docs/结果汇总.md)、[原始指标](outputs/metrics.json) 和 [95% 区间](outputs/stats/win_v1/ci.csv)。报告采用 win_v1，在 RTX 4060 上完成。浏览器的耗时依赖访问设备，网页分析页展示已归档的实验值。

![亮区饱和与暗区平均亮度对照](outputs/figures/win_v1/fig_exposure.png)

下图从混合光照子集中选取亮区饱和比例下降最多的四张图。各列依次为原图、Multinex、融合结果和融合权重。整体效果请以上面的全组统计为准。

![四个混合光照样本的对照](outputs/figures/win_v1/fig_exdark_mixed.png)

## 数据和第三方组件

完整重跑需自行按 Python 包的 README 准备 LOL-v1、LOL-v2-real 和 ExDark 数据。发布包保留模型权重和相应声明，未附完整评测集。Multinex 采用 [PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/)，YOLO26n 来自 Ultralytics，浏览器端使用 ONNX Runtime Web。示例图来自 ExDark 和 LOL。各组件沿用各自许可。

Required Notice: Copyright (c) 2026 Alexandru Brateanu. Multinex is licensed under PolyForm Noncommercial License 1.0.0. Commercial use requires separate written permission.
