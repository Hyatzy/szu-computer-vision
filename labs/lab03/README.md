# 实验三　三维高斯泼溅

[完整工程 ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v2.0/lab03.zip) · [实验报告 PDF](https://github.com/Hyatzy/szu-computer-vision/blob/main/reports/03-3dgs.pdf) · [全部实验](https://github.com/Hyatzy/szu-computer-vision/tree/main/labs)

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
```

## 看哪些数

1. `gsplat.checks` 核对前后遮挡、空像素与非黑背景。背景只乘一次剩余透射率，红前蓝后时非黑背景的中心值应为 (0.64, 0.06, 0.28)。
2. `outputs/refine/search.csv` 保存 150 组对照。扩展实验固定 12,977 个点的基础尺度，在 00060 上按 PSNR 从 10、20、40、80 台近邻相机中选 20 台。排除三张目标图后，保留这些近邻相机观测过的点。
3. [逐视角结果](outputs/extend/views.csv)对比黑底、换背景、只筛点、两者结合、PCA 椭球和单视角颜色拟合。换背景并筛点后，00001 和 00076 的 PSNR 分别从 8.39、9.86 升到 13.20、13.61 dB。单独在黑底上筛点会变差。
4. `outputs/extend/colors.npy` 保存固定几何和透明度下的颜色解。用 00060 拟合后，该视角 PSNR 从 14.60 升至 15.68 dB，00076 从 13.63 降到 13.45 dB。只优化了颜色，未训练全套 3DGS。三张图共享同一 COLMAP 重建，不能视作三个独立场景。
