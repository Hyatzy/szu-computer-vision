"""
[INPUT]: 依赖 diagnose.residual_flow 的稠密光流；依赖 wide_panorama 的投影公式（uv_to_rays）
         与 stitch_wide 结果里的旋转、焦距、主点、画布尺度
[OUTPUT]: correct_ground() 地平线以下改用地面平面单应重新取样，返回修正后的图层与每张图的拟合信息
[POS]: code/ 的失败例修正。旋转模型只对“无穷远平面”精确，相机平移后近处地面错开；
       地面是一个平面，两台相机看同一平面时像点之间恰好差一个单应。这里用中间图与第 i 张图
       重叠区地面上的稠密光流对应点拟合这个单应，把第 i 张图的地面重投到中间图的视角。
       地平线以上保持旋转模型；start < tanφ < start + ramp 的过渡带对两种取样坐标线性插值
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""

from __future__ import annotations

import cv2
import numpy as np

from diagnose import residual_flow
from wide_panorama import uv_to_rays


def _canvas_to_image(xc, yc, r, R):
    """画布坐标 -> 世界方向 -> 某张原图以主点为原点的像素坐标（z<=0 的给 NaN）。"""

    u = (xc + r.offset[0]) / r.scale
    v = (yc + r.offset[1]) / r.scale
    d = uv_to_rays(u, v, r.projection)
    cam = d @ R.T
    z = cam[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        px = r.focal * cam[..., 0] / z
        py = r.focal * cam[..., 1] / z
    px = np.where(z > 1e-6, px, np.nan)
    py = np.where(z > 1e-6, py, np.nan)
    return px, py


def correct_ground(images, r, gains, ramp=0.03, below=0.02, max_points=20000, start=0.0):
    """返回 (新图层列表, 每张图的拟合信息)。中间图（锚图）不动，其余每张图独立对齐到锚图。"""

    n = len(images)
    A = n // 2
    H_, W_ = r.layers[0][1].shape
    xs, ys = np.meshgrid(np.arange(W_, dtype=np.float32), np.arange(H_, dtype=np.float32))
    t = (ys + r.offset[1]) / r.scale
    w = np.clip((t - start) / ramp, 0, 1)
    cA = r.centers[A]
    gx_A, gy_A = _canvas_to_image(xs, ys, r, r.rotations[A])
    out = list(r.layers)
    infos: list = [None] * n
    for i in range(n):
        if i == A:
            continue
        _, mask, (x0, y0), flow = residual_flow(r.layers[A], r.layers[i], (gains[A], gains[i]))
        yy, xx = np.nonzero(mask)
        xa, ya = xx + x0, yy + y0
        keep = (ya + r.offset[1]) / r.scale > below            # 只用地平线以下的对应点
        xa, ya, xx, yy = xa[keep], ya[keep], xx[keep], yy[keep]
        if len(xa) < 500:
            continue
        idx = np.linspace(0, len(xa) - 1, min(max_points, len(xa))).astype(int)
        xa, ya, xx, yy = xa[idx], ya[idx], xx[idx], yy[idx]
        xb, yb = xa + flow[yy, xx, 0], ya + flow[yy, xx, 1]
        pa = np.column_stack(_canvas_to_image(xa.astype(np.float64), ya.astype(np.float64), r, r.rotations[A])) + cA
        pb = (np.column_stack(_canvas_to_image(xb.astype(np.float64), yb.astype(np.float64), r, r.rotations[i]))
              + r.centers[i])
        ok = np.isfinite(pa).all(1) & np.isfinite(pb).all(1)
        Hg, inl = cv2.findHomography(pa[ok], pb[ok], cv2.RANSAC, 2.0)
        if Hg is None:
            continue
        inl = inl.ravel().astype(bool)
        err = np.linalg.norm(cv2.perspectiveTransform(pa[ok][inl].reshape(1, -1, 2), Hg)[0] - pb[ok][inl], axis=1)
        infos[i] = {"points": int(ok.sum()), "inliers": int(inl.sum()),
                    "inlier_ratio": float(inl.mean()), "median_err_px": float(np.median(err)),
                    "H": Hg.tolist()}
        # 地面取样：画布 -> 锚图像素 -> 地面单应 -> 第 i 张像素；远景取样：画布 -> 第 i 张像素（旋转模型）
        q = np.stack([gx_A + cA[0], gy_A + cA[1], np.ones_like(gx_A)], -1) @ Hg.T
        with np.errstate(divide="ignore", invalid="ignore"):
            gx_g, gy_g = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]
        rx, ry = _canvas_to_image(xs, ys, r, r.rotations[i])
        rx, ry = rx + r.centers[i][0], ry + r.centers[i][1]
        mx = ((1 - w) * rx + w * gx_g).astype(np.float32)
        my = ((1 - w) * ry + w * gy_g).astype(np.float32)
        h, wd = images[i].shape[:2]
        valid = np.isfinite(mx) & np.isfinite(my) & (mx >= 0) & (mx <= wd - 1) & (my >= 0) & (my <= h - 1)
        mx[~valid], my[~valid] = -10, -10
        img = cv2.remap(images[i], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out[i] = (img, valid.astype(np.uint8) * 255)
    return out, infos
