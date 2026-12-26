# 实验三　三维高斯泼溅

[完整工程 ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v3.0/lab03.zip) · [实验报告 PDF](https://github.com/Hyatzy/szu-computer-vision/blob/main/reports/03-3dgs.pdf) · [全部实验](https://github.com/Hyatzy/szu-computer-vision/tree/main/labs)

## 从稀疏点云到局部三维高斯

![机位 00012 从左至右为参考照片、稀疏基准、稠密初值、训练并补色](outputs/novel/row_12.png)

**从左到右**依次是检验照片、原稀疏方法、稠密初值、训练并补色。新增 24 张真实源照片。下表用同一个 Poster 场景的六个检验机位，00060 用于比较配置，未计入平均值。

| 六个机位等权平均 | PSNR（dB） | 灰度 SSIM | RGB 均方误差 |
| --- | ---: | ---: | ---: |
| 最近一张源照片 | 20.40 | 0.638 | 0.009984 |
| 稀疏点云、均色背景与筛点 | 13.88 | 0.522 | 0.041299 |
| 双源图稠密初始化 | 26.87 | 0.894 | 0.002653 |
| 五视角拟合 55 步 | 29.90 | 0.922 | 0.001625 |
| 低覆盖区域另行补色 | 30.97 | 0.927 | 0.000977 |

相对于原稀疏基准，六图平均均方误差降至约 **1/42.3**。原机位 00001、00076 合计约为 1/28.1，新增 00006、00012、00065、00072 合计约为 1/59.9。单张 00012 为 1/113。原稀疏方法筛点时排除三个原机位，改为排除全部七个后，基准均值从 13.88 变为 13.86 dB。比较给出了增加输入后的收益，无法据此推断其他场景的效果。

[视角分组与文件校验值](work/sources.csv) · [12 组开发配置](outputs/novel/dev.csv) · [分视角得分](outputs/novel/scores.csv) · [分组汇总](outputs/novel/groups.csv) · [排除七机位](outputs/novel/exclude7.csv) · [训练记录](outputs/novel/loss.csv)

![机位 00001 的直接渲染、覆盖图与补色结果](outputs/novel/alpha_1.png)

00001 的直接渲染、累积不透明度和补色结果。顶部灰带缺乏几何覆盖，补色不能恢复被遮挡的真实细节。[00001 对照](outputs/novel/row_1.png) · [00076 对照](outputs/novel/row_76.png)

### 相机环绕演示

![从两组固定三维高斯逐帧重投影的 60 帧环绕演示](outputs/novel/orbit.gif)

两个窗口分别使用 00012 和 00060 附近的固定局部模型。只改变相机位姿，每帧都从三维参数重新投影。两个窗口之间不共享一个全场景模型。[回读记录](outputs/novel/replay.csv) · [梯度检查](outputs/novel/gradient.csv)

### 方法与复现条件

1. 固定原有 COLMAP 相机参数，按位姿找五张相邻源图。在 [stereo.py](work/stereo.py) 中为用于初始化的两个视角各找四张辅助源图，在 96 个逆深度平面上匹配。全部七个目标视角只提供相机参数，目标彩色照片用于开发比较或评分。
2. [fit_scene.py](work/fit_scene.py) 用两张稠密图初始化 64,800 个三维高斯。[C++17 内核](work/gaussian_fit.cpp)实现透视投影、前后合成和反向求导。按五张源图轮流优化位置、RGB、不透明度、形状矩阵，用 Adam 更新。每个机位单独建模。新增代码由 AI 辅助完成。
3. 使用 CPU、OpenCV 和支持 C++17 的编译器。脚本用 `c++` 或 `CXX` 环境变量所指定的编译器在临时目录构建共享库，在 macOS 上实测。解压后直接运行 `python work/replay.py` 即可用附带模型重绘。要从头求深度，可先移走 `outputs/novel/depth_*.npz`。可选 `python work/tune_scene.py` 重跑 00060 的配置比较。

## 基础实验与前一次复测

固定点云以后，改善背景、筛点和拟合颜色分别有多大用处？下图为 00076 视角。从左到右是去畸变参考、黑底、点云均色背景、再筛点、改椭球、最后拟合颜色。这个视角未参加扩展实验的选参或颜色拟合。

![00076 六种图像](outputs/extend/frame_00076.png)

## 复现

下载完整工程，解压进入 `lab03`，使用独立 Python 环境。本次在 macOS、Python 3.9.6 上用 CPU 运行，依赖版本见 `requirements.txt`。原始数据取自 Nerfstudio 的 [Poster 固定版本](https://huggingface.co/datasets/nerfstudioteam/datasets/tree/461701c17e83c3f4d2481db32315aa7df703d2f8/poster)。完整包的 `work/README.md` 记录下载来源、校验与基础实验。

```bash
python -m pip install -r requirements.txt
(cd work && python -m gsplat.checks)
python work/run_all.py
python work/refine.py
python work/extend.py
python work/fit_scene.py
python work/audit.py
python work/replay.py
```

## 看哪些数

1. `gsplat.checks` 核对前后遮挡、空像素与非黑背景。背景只乘一次剩余透射率，红前蓝后时非黑背景的中心值应为 (0.64, 0.06, 0.28)。
2. `outputs/refine/search.csv` 保存 150 组对照。扩展实验固定 12,977 个点的基础尺度，在 00060 上按 PSNR 从 10、20、40、80 台近邻相机中选 20 台。排除三张目标图后，保留这些近邻相机观测过的点。
3. [逐视角结果](outputs/extend/views.csv)对比黑底、换背景、只筛点、两者结合、PCA 椭球和单视角颜色拟合。换背景并筛点后，00001 和 00076 的 PSNR 分别从 8.39、9.86 升到 13.20、13.61 dB。单独在黑底上筛点会变差。
4. `outputs/extend/colors.npy` 保存固定几何和透明度下的颜色解。用 00060 拟合后，该视角 PSNR 从 14.60 升至 15.68 dB，00076 从 13.63 降到 13.45 dB。此处仅指 `extend.py` 的固定几何实验。三张图共享同一 COLMAP 重建，不能视作三个独立场景。
