# 计算机视觉与人工智能基础

深圳大学 · 2026 秋季学期　｜　[课程报告与演示](reports/)　·　[四项实验源码](labs/)　·　[实验工程下载](https://github.com/Hyatzy/szu-computer-vision/releases/tag/labs-v2.0)　·　[期末项目](project/)　·　[期末构建下载](https://github.com/Hyatzy/szu-computer-vision/releases/tag/v1.0.0)

## 四次实验

点实验名称可直接看结果图、运行步骤和源代码。需要在本地复现时，下载对应 ZIP，模型权重和实验输入均在包内。

| 实验 | 实测发现 | 报告与工程 |
| --- | --- | --- |
| [01　进阶图像拼接](labs/lab01/) | 横移拍摄时，地面修正将跑道色带的左右纵向偏差从 2.95、0.77 降至 0.57、0.30 像素。 | [PDF](reports/01-panorama.pdf) · [ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v2.0/lab01.zip) |
| [02　YOLO26 单目深度估计](labs/lab02/) | Depth8 四图平均误差从 0.731 降至 0.443 米。直接迁移手机倍率后反升至 0.766 米。 | [PDF](reports/02-depth.pdf) · [ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v2.0/lab02.zip) |
| [03　三维高斯泼溅](labs/lab03/) | 更换背景并筛点后，两检验视角 PSNR 达 13.20 和 13.61 dB。拟合单个视角的颜色未改善其他视角。 | [PDF](reports/03-3dgs.pdf) · [ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v2.0/lab03.zip) |
| [04　MobileSAM 车辆跟踪](labs/lab04/) | 近线加密使八帧近似轮廓 IoU 从 0.811 增至 0.843。模拟遮挡后，固定间隔方案更稳。 | [PDF](reports/04-mobilesam.pdf) · [ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v2.0/lab04.zip) |

## NightVision-X　让暗处更清楚，同时保留灯光细节

[**打开在线体验版**](https://hyatzy.github.io/nightvision-x-browser/)　·　[期末报告 PDF](reports/05-nightvision-x.pdf)　·　[课堂演示 PPTX](reports/NightVision-X.pptx)　·　[魔搭创空间](https://www.modelscope.cn/studios/hyatzywww/NightVision-X)

打开浏览器版，选择夜间街景，拖动分隔线比较原图和增强结果。再切到“目标检测”，观察同一辆车、同一处路灯在三种输入下的变化。模型在本机浏览器运行，首次打开需要加载模型和运行时。自己的图片和视频留在本机。

在 30 张明暗混合的夜景中，加入局部自适应融合（LAM）后，亮区饱和比例从 **65.7% 降至 43.6%**。在另一个 150 张图像的主子集中，暗区平均亮度从 0.281 变为 0.277。融合保留了大部分提亮效果，但冻结的 YOLO26n 在原图上仍取得最高 mAP50。

![ExDark 两个子集的亮区饱和比例与暗区亮度](project/outputs/figures/win_v1/fig_exposure.png)

想核对结果，可查看[分组统计](project/docs/结果汇总.md)、[置信区间](project/outputs/stats/win_v1/ci.csv)和[四组图像对照](project/outputs/figures/win_v1/fig_exdark_mixed.png)。[运行指南](project/README.md)分别介绍浏览器版、Python 实验工程和魔搭部署包。[SHA-256 校验值](SHA256SUMS.txt)对应三个发布附件。

公开报告与演示已去掉姓名和学号。自摄手机原图的公开副本也去掉了定位数据。
