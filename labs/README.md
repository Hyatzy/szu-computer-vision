# 四项实验 · 代码、报告与完整工程

点击实验名称可以直接看方法、结果图和运行命令。每个 ZIP 都包含源代码、课程输入、预训练权重（如适用）、依赖清单和运行结果。四个包可以单独使用。网页目录保留可读源码、对照表和代表性图片。

| 实验 | 想验证的问题 | 阅读报告 | 下载运行 |
| --- | --- | --- | --- |
| [01　进阶图像拼接](lab01/) | 跑道线对齐后，如何避免把直立的护栏拉弯？ | [PDF](../reports/01-panorama.pdf) | [lab01.zip · 139.7 MiB](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v3.0/lab01.zip) |
| [02　YOLO26 单目深度估计](lab02/) | 已知 A4 纸尺寸能把测距误差降到多少？换到新房间后，深度校准还有效吗？ | [PDF](../reports/02-depth.pdf) · [交互复核](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab02-v4.0/lab02-review.html) | [lab02.zip · 104.9 MiB](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab02-v4.0/lab02.zip) |
| [03　三维高斯泼溅](lab03/) | 加入相邻实拍视角后，椅子轮廓和背景分别恢复了多少？ | [PDF](../reports/03-3dgs.pdf) | [lab03.zip · 62.5 MiB](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v3.0/lab03.zip) |
| [04　MobileSAM 复现与应用](lab04/) | 车流交会后还跟着指定的车吗？当车身重新可见时，第一帧能否找回？ | [PDF](../reports/04-mobilesam.pdf) · [交互复核](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v4.0/lab04-review.html) | [lab04.zip · 110.0 MiB](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab04-v4.0/lab04.zip) |

[实验二 v4.0](https://github.com/Hyatzy/szu-computer-vision/releases/tag/lab02-v4.0) 的[交互复核页](https://github.com/Hyatzy/szu-computer-vision/releases/download/lab02-v4.0/lab02-review.html)下载后可直接用浏览器打开。完整工程含校准参数和测试结果。重跑 NYU Depth V2 时需另备 2.97 GB 原始数据。

[实验四 v4.0](https://github.com/Hyatzy/szu-computer-vision/releases/tag/lab04-v4.0) 含课堂视频、模型、逐帧结果和预测掩膜。可直接核对汇总数据。重新跑外部跟踪需要[另备视频和标注](lab04/reproduction.md)。

## 复现实验

从上表下载所需的 ZIP，解压并进入对应子目录。按包内 README 选择 Python 版本，建议不同实验使用独立的虚拟环境。复跑会更新解压目录里的结果，若要逐项比对，请保留一份原始副本。每个工程注明了外部代码、模型或数据的来源，原有许可继续适用。

[SHA-256 文件校验值](SHA256SUMS.txt) · [实验一、三发布页](https://github.com/Hyatzy/szu-computer-vision/releases/tag/labs-v3.0) · [NightVision-X 期末项目](../project/) · [返回首页](../)
