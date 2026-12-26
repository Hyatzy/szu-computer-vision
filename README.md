# 计算机视觉与人工智能基础

深圳大学 · 2026 秋季学期　｜　[四次实验与期末报告](reports/)　·　[项目源码与结果](project/)　·　[完整构建下载](https://github.com/Hyatzy/szu-computer-vision/releases/tag/v1.0.0)

## NightVision-X　让暗处更清楚，同时保留灯光细节

[**在浏览器中试用**](https://hyatzy.github.io/nightvision-x-browser/)　·　[期末报告 PDF](reports/05-nightvision-x.pdf)　·　[课堂演示 PPTX](reports/NightVision-X.pptx)　·　[魔搭创空间](https://www.modelscope.cn/studios/hyatzywww/NightVision-X)

打开浏览器版，选择夜间街景，拖动分隔线比较原图和增强结果。再切到“目标检测”，观察同一辆车、同一处路灯在三种输入下的变化。模型在本机浏览器运行，首次打开需要加载模型和运行时。自己的图片和视频留在本机。

在 30 张明暗混合的夜景中，加入局部自适应融合（LAM）后，亮区饱和比例从 **65.7% 降至 43.6%**。在另一个 150 张图像的主子集中，暗区平均亮度从 0.281 变为 0.277。融合保留了大部分提亮效果，但冻结的 YOLO26n 在原图上仍取得最高 mAP50。

![ExDark 两个子集的亮区饱和比例与暗区亮度](project/outputs/figures/win_v1/fig_exposure.png)

想核对结果，可查看[分组统计](project/docs/结果汇总.md)、[置信区间](project/outputs/stats/win_v1/ci.csv)和[四组图像对照](project/outputs/figures/win_v1/fig_exdark_mixed.png)。[运行指南](project/README.md)分别介绍浏览器版、Python 实验工程和魔搭部署包。[SHA-256 校验值](SHA256SUMS.txt)对应三个发布附件。

## 四次实验

| 报告 | 实验问题 | 主要结果 |
| --- | --- | --- |
| [01　进阶图像拼接](reports/01-panorama.pdf) | 如何减轻全景两端的拉伸和近处重影？ | 改用柱面投影，结合地面单应和缝合线，失败案例的两处地面错位均降至 2 像素以内。 |
| [02　YOLO26 单目深度估计](reports/02-depth.pdf) | 提高输入分辨率能否改善实际测距？ | 六点平均绝对误差由 4.079 m 降至 2.073 m，推理时间增加。 |
| [03　三维高斯泼溅](reports/03-3dgs.pdf) | 如何验证投影和遮挡顺序？ | 先手算两个高斯的合成颜色，再用三个真实视角检验尺度、遮挡与细节。 |
| [04　MobileSAM 复现与应用](reports/04-mobilesam.pdf) | 如何追踪同一辆车并判断越线？ | 首次观察到越线在原视频第 205 帧。加入光流后，复测速度约为逐帧分割的 3.63 倍。 |

公开版已去除报告和演示文稿中的姓名与学号。实验结果及图表保留原始数值。四次实验提供报告，期末项目另附可运行版本与实验记录。
