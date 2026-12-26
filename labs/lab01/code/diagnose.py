"""
[INPUT]: 依赖 wide_panorama 的柱面画布图层与投影参数；依赖 OpenCV DIS 稠密光流
[OUTPUT]: residual_flow() 量出相邻两层在重叠区里剩余的错位（像素）；
          band_profile() 按画布行统计错位中位数；parallax_fit() 检验错位是否与 tan(俯角) 成正比
[POS]: code/ 的失败诊断工具。旋转模型只对“相机绕光心转动”成立；相机平移时，
       越近的地面错位越大。地面上一点的俯角 φ 满足 tanφ = h/Z（h 为相机高度，Z 为水平距离），
       平移 t 造成的视差约为 s·t/Z = (s·t/h)·tanφ，在柱面画布上正好与行坐标 v/s = tanφ 成正比
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""

from __future__ import annotations

import cv2
import numpy as np


def _gray8(img: np.ndarray, gain: float) -> np.ndarray:
    g = img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722
    return np.clip(g * gain, 0, 255).astype(np.uint8)


def residual_flow(layer_a, layer_b, gains=(1.0, 1.0), fb_tol=1.0):
    """在两层重叠的外接矩形里算 DIS 光流（a→b 与 b→a 各一次），返回
    (错位幅值图, 可信掩码, 矩形左上角, 光流场)。

    可信掩码 = 重叠区内部 ∩ 有纹理 ∩ 前后向一致（|F_ab(x) + F_ba(x+F_ab(x))| < fb_tol 像素）。
    跑道线与平移方向平行时存在孔径问题，光流会乱给值，前后向检查把这些像素剔掉。
    """

    (a, ma), (b, mb) = layer_a, layer_b
    ov = (ma > 0) & (mb > 0)
    ys, xs = np.nonzero(ov)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ga = _gray8(a[y0:y1, x0:x1], gains[0])
    gb = _gray8(b[y0:y1, x0:x1], gains[1])
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fab = dis.calc(ga, gb, None)
    fba = dis.calc(gb, ga, None)
    h, w = ga.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    back = cv2.remap(fba, gx + fab[..., 0], gy + fab[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(1e3, 1e3))
    consistent = np.linalg.norm(fab + back, axis=2) < fb_tol
    mag = np.linalg.norm(fab, axis=2)
    m = cv2.erode(ov[y0:y1, x0:x1].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    sx = cv2.Sobel(ga, cv2.CV_32F, 1, 0)
    sy = cv2.Sobel(ga, cv2.CV_32F, 0, 1)
    textured = np.hypot(sx, sy) > 20
    return mag, m & textured & consistent, (x0, y0), fab


def band_profile(mag, mask, origin, offset_v, scale, bands=40):
    """按画布行分带，返回 [(tanφ, 错位中位数, 像素数)]；tanφ = v/s，v 为柱面行坐标（向下为正）。"""

    h = mag.shape[0]
    out = []
    edges = np.linspace(0, h, bands + 1).astype(int)
    for r0, r1 in zip(edges[:-1], edges[1:]):
        sel = mask[r0:r1]
        if sel.sum() < 200:
            continue
        v = (origin[1] + (r0 + r1) / 2 + offset_v) / scale
        out.append((float(v), float(np.median(mag[r0:r1][sel])), int(sel.sum())))
    return out


def parallax_fit(profile, below=0.01, min_pixels=3000):
    """对地平线以下（tanφ > below）的带做 错位 = k·tanφ + b 的最小二乘拟合，返回 k、b、R²。

    可信像素少于 min_pixels 的带不参加拟合：近处跑道只剩与平移方向平行的线条，光流在那里不可信。
    """

    pts = np.array([(t, d) for t, d, n in profile if t > below and n >= min_pixels])
    if len(pts) < 3:
        return None
    A = np.column_stack([pts[:, 0], np.ones(len(pts))])
    (k, b), *_ = np.linalg.lstsq(A, pts[:, 1], rcond=None)
    pred = A @ np.array([k, b])
    ss = ((pts[:, 1] - pts[:, 1].mean()) ** 2).sum()
    r2 = 1 - ((pts[:, 1] - pred) ** 2).sum() / ss if ss > 0 else float("nan")
    return {"k_px": float(k), "b_px": float(b), "r2": float(r2), "n": int(len(pts))}
