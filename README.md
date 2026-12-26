# 计算机视觉与人工智能基础

深圳大学 · 2026 秋季学期　｜　[课程报告与演示](reports/)　·　[四项实验源码](labs/)　·　[实验一、三下载](https://github.com/Hyatzy/szu-computer-vision/releases/tag/labs-v3.0)　·　[期末项目](project/)　·　[期末构建下载](https://github.com/Hyatzy/szu-computer-vision/releases/tag/v1.0.0)

## 四次实验

点实验名称可直接看结果图、运行步骤和源代码。需要在本地复现时，下载对应 ZIP，包内附模型权重和课程输入。

| 实验 | 实测发现 | 报告与工程 |
| --- | --- | --- |
| [01　进阶图像拼接](labs/lab01/) | 自摄体育场的护栏恢复竖直，152 个跑道色带位置的平均错位从 0.434 降到 0.105 像素。 | [PDF](reports/01-panorama.pdf) · [ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v3.0/lab01.zip) |
| [02　YOLO26 单目深度估计](labs/lab02/) | 两张手机照片共六个测点。已知 A4 尺寸时自动测距误差为 1.82 厘米，跨图校准网络后为 6.87 厘米。单次学习校准将 NYU 654 张测试图的平均绝对误差从 66.80 降至 43.73 厘米。用四张训练图统一定标后，Depth8 四张验证图平均误差为 16.80 厘米。 | [PDF](reports/02-depth.pdf) · [交互复核](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab02-v4.0/lab02-review.html) · [ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab02-v4.0/lab02.zip) |
| [03　三维高斯泼溅](labs/lab03/) | 增加 24 张源照片后，六个机位的平均 PSNR 从 13.88 升至 29.90 dB，补色后为 30.97 dB。 | [PDF](reports/03-3dgs.pdf) · [ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v3.0/lab03.zip) |
| [04　MobileSAM 全自动多车跟踪](labs/lab04/) | 无需画框。64 段评估录像中，默认模式找到 1,472/1,482 个参考编号。1,242 辆车由同一个编号覆盖至少八成标注帧。课程原片的 5 个编号保持了 141 帧。 | [PDF](reports/04-mobilesam.pdf) · [演示视频](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v5.0/lab04-auto.mp4) · [逐帧复核](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v5.0/lab04-auto.html) · [ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v5.0/lab04.zip) |

[实验二 v4.0](https://github.com/Hyatzy/szu-computer-vision/releases/tag/lab02-v4.0) 的[交互复核页](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab02-v4.0/lab02-review.html)下载后可直接用浏览器打开。完整工程含校准参数和测试结果。重跑 NYU Depth V2 时需另备 2.97 GB 原始数据。

[实验四 v5.0](https://github.com/Hyatzy/szu-computer-vision/releases/tag/lab04-v5.0) 支持[使用自己的视频](labs/lab04/automatic.md)。在复核页可以查看黑车的越线帧、比较 8 种跟踪方案、检查中途来车和漏检。原来的[给定首框实验](https://github.com/Hyatzy/szu-computer-vision/releases/tag/lab04-v4.0)仍可单独复核。

### 实验三的同一检验视角

![从左到右依次为参考照片、原稀疏方法、稠密初始化、拟合并补色](labs/lab03/outputs/novel/row_12.png)

Poster 00012，从左到右依次为参考照片、原稀疏方法、稠密初始化、拟合并补色。另可[查看相机环绕演示](labs/lab03/outputs/novel/orbit.gif)或[核对全部机位的指标](labs/lab03/outputs/novel/scores.csv)。

## NightVision-X　让暗处更清楚，同时保留灯光细节

[**打开在线体验版**](https://hyatzy.github.io/nightvision-x-browser/)　·　[期末报告 PDF](reports/05-nightvision-x.pdf)　·　[课堂演示 PPTX · 第 15 页看高考前自摄喊楼夜景](reports/NightVision-X.pptx)　·　[魔搭创空间](https://www.modelscope.cn/studios/hyatzywww/NightVision-X)

打开浏览器版，选择夜间街景，拖动分隔线比较原图和增强结果。再切到“目标检测”，观察同一辆车、同一处路灯在三种输入下的变化。模型在本机浏览器运行，首次打开需要加载模型和运行时。自己的图片和视频留在本机。

在 30 张明暗混合的夜景中，加入局部自适应融合（LAM）后，亮区饱和比例从 **65.7% 降至 43.6%**。在另一个 150 张图像的主子集中，暗区平均亮度从 0.281 变为 0.277。融合保留了大部分提亮效果，但冻结的 YOLO26n 在原图上仍取得最高 mAP50。

![ExDark 两个子集的亮区饱和比例与暗区亮度](project/outputs/figures/win_v1/fig_exposure.png)

想核对结果，可查看[分组统计](project/docs/结果汇总.md)、[置信区间](project/outputs/stats/win_v1/ci.csv)和[四组图像对照](project/outputs/figures/win_v1/fig_exdark_mixed.png)。[运行指南](project/README.md)分别介绍浏览器版、Python 实验工程和魔搭部署包。[SHA-256 校验值](SHA256SUMS.txt)对应三个发布附件。

公开报告与演示已去掉姓名和学号。自摄手机原图的公开副本也去掉了定位数据。
