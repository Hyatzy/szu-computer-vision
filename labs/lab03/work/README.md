# 简化版三维高斯泼溅（3DGS）正向渲染 —— 运行说明

局部高斯拟合另需 OpenCV 和 C++17，命令及七个机位的分工见[工程首页](../README.md)。下文记录基础渲染实验。

## 依赖
- Python ≥ 3.9，原始实验需 numpy + Pillow，扩展实验还需 SciPy（不需要 pycolmap、不需要 opencv、不需要 venv）
- 实际验证环境（macOS，2026-12-05）：Python 3.9.6 / numpy 2.0.2 / Pillow 11.3.0，全流程 **2.6 秒**
- 日志里的 `divide by zero / overflow / invalid value in matmul` 是 macOS Accelerate BLAS 的假警告，
  102050 个重投影误差中非有限值为 0，不影响结果；代码已用 `np.errstate` 屏蔽并对结果做 `isfinite` 断言
- COLMAP 二进制由 `gsplat/colmap_bin.py` 按官方格式自行解析；结果与 pycolmap 给出的事实一致
  （OPENCV 相机、12977 点、226 视角、三目标帧均已注册）

## 运行入口
```bash
cd <项目根目录>          # 本文件所在目录的上一级
python3 work/run_all.py            # 全流程，约 2.6 s，生成 outputs/ 下的主实验结果
cd work && python3 -m gsplat.checks # 只跑手算校验（不通过会抛 AssertionError）
```
只需要系统自带的 numpy + Pillow，不需要 venv / pycolmap / cv2。
`run_all.py` 结束前会读回 `outputs/point_indices.txt` 并与种子生成的采样下标比对，不一致会直接报错。

## 数据来源
- 数据集：Nerfstudio **poster**
- 页面：<https://huggingface.co/datasets/nerfstudioteam/datasets/tree/461701c17e83c3f4d2481db32315aa7df703d2f8/poster>
- 固定 commit：`461701c17e83c3f4d2481db32315aa7df703d2f8`
- 下载方式（作业原文给出的就是这几个 resolve 链接）：
  `https://huggingface.co/datasets/nerfstudioteam/datasets/resolve/461701c17e83c3f4d2481db32315aa7df703d2f8/poster/<子路径>`
- 只取 `images_8/` 三帧缩小图与 `colmap/sparse/0/` 三个稀疏模型文件，清单与校验值如下。

| 文件 | 子路径 | 字节 | SHA-256（前 8…后 8） |
|---|---|---|---|
| frame_00001.png | images_8/ | 71966 | `355bb6da…8e002c22` |
| frame_00060.png | images_8/ | 72498 | `ba6505dd…137b9dcb` |
| frame_00076.png | images_8/ | 71375 | `353dedd6…f4354392` |
| cameras.bin | colmap/sparse/0/ | 96 | `c132d8c2…016dca5d` |
| images.bin | colmap/sparse/0/ | 4891152 | `5ae3b80b…d13a17fb` |
| points3D.bin | colmap/sparse/0/ | 1478235 | `51118917…e82ac3dd` |

（完整校验值用 `shasum -a 256 work/poster_data/*` 复现。）

## 输入文件
`work/poster_data/`：三张 135×240 图（`images_8`，原图 1080×1920 的 1/8），
`cameras.bin`、`images.bin`、`points3D.bin`（COLMAP 稀疏模型，坐标系为 1080×1920 全分辨率）。

## 关键参数
| 项 | 值 |
|---|---|
| 渲染分辨率 | 135×240，缩放比 0.125 |
| 缩放后内参 | fx=143.3941, fy=144.8532, cx=67.5, cy=120.0；畸变 k1,k2,p1,p2 不变 |
| 采样 | `random.Random(0).sample(range(12977), 3000)`，三维点按 point3D_id 升序编号 |
| σ | 0.6 × 3000 个采样点最近邻距离中位数(0.1110) = **0.0666** |
| 不透明度 | 0.85（常量）|
| 近平面 | z ≤ 0.2 剔除 |
| 二维正则 | Σ2D += 0.3·I |
| 包围盒 | 3·sqrt(λmax(Σ2D))，不截断 |
| α | clip(0.85·w, 0, 0.99) |
| 背景 | 黑 |

## 输出
- `outputs/point_indices.txt` / `point3D_ids.txt`：采样下标与对应 COLMAP 点 id
- `outputs/renders/`：`*_gaussian.png` 高斯渲染，`*_points.png` 投影中心打点
- `outputs/compare/`：`*_strip.png` 四联；`00060_factor_sigma.png`；`00060_factor_order.png`
- `outputs/diag/`：手算校验图、`00060_order_crop.png`（排序差异最大区域）、
  `00060_order_crop_edge.png`（椅座边缘的遮挡轮廓处）、`occlusion_00060_vs_00076.png`（换机位后的遮挡变化，COLMAP 匹配挑点）、
  `00060_center_overlay.png`、`depth_order_log.txt`
- `outputs/run_stats.json`：全部数值

## 复现校验
```bash
python3 work/run_all.py
python3 - <<'PY'
import json; s=json.load(open("outputs/run_stats.json"))
print(s["hand_check"]["red_near_got"], s["hand_check"]["blue_near_got"])   # [0.6,0,0.2] [0.3,0,0.5]
print(s["reprojection_px_fullres"]["with_distortion_all"]["median"])       # 0.872
print({k: v["psnr_vs_input"] for k, v in s["views"].items()})              # 6.777 / 7.995 / 7.297
PY
```

## 表 8、表 9 和图 10

在项目根目录运行 python3 work/refine.py。先在 00060 上比较 150 组参数，再用同一设置渲染其他视角。不需要下载额外数据。
search.csv 的 cap 为投影标准差上限，单位为像素，0 表示不限。每组使用相同的不透明度 0.85。local 按本组最近邻间距相对中位数调整尺度。
views.csv 每个视角按基准、无上限组中 PSNR 最高者、细节约束下 PSNR 最高者排列。四联图最左列为去畸变参照，右侧三列依次对应三行。lap 为四邻域灰度拉普拉斯绝对值均值。补充结果均以去畸变图为参照。
