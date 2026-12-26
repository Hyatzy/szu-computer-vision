"""
[INPUT]: 依赖 wide_panorama.render 输出的画布图层 (图像, 掩码) 与曝光增益；依赖 OpenCV 高斯模糊
[OUTPUT]: seam_labels() 按拍摄顺序逐张用动态规划找最佳缝合线，给画布每个像素指定唯一来源；
          seam_blend() 只在缝合线两侧几个像素内过渡
[POS]: code/ 的融合替代方案。基础示例的羽化在 96 像素宽的重叠带里加权平均，对不齐的地方会叠出重影；
       本文件让缝合线绕开差异大的地方，用于视差造成的失败例修正与宽视角组对照
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""

from __future__ import annotations

import cv2
import numpy as np

BIG = 1e6


def _gray(img: np.ndarray, gain: float) -> np.ndarray:
    g = img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722
    return g.astype(np.float32) * gain


def _dp_seam(cost: np.ndarray) -> np.ndarray:
    """自上而下的动态规划：每行列号最多变 1，返回累计代价最小的路径（每行一个列号）。"""

    h, w = cost.shape
    acc = cost.copy()
    back = np.zeros((h, w), np.int8)
    for y in range(1, h):
        prev = acc[y - 1]
        left = np.r_[BIG * 10, prev[:-1]]
        right = np.r_[prev[1:], BIG * 10]
        stack = np.vstack([left, prev, right])
        k = np.argmin(stack, axis=0)
        acc[y] += stack[k, np.arange(w)]
        back[y] = k - 1
    path = np.empty(h, np.int64)
    path[-1] = int(np.argmin(acc[-1]))
    for y in range(h - 1, 0, -1):
        path[y - 1] = path[y] + back[y, path[y]]
    return path


def seam_labels(layers, gains) -> tuple[np.ndarray, list]:
    """按顺序合成：已有区域与第 i 张的重叠里找一条竖直缝，缝右侧归第 i 张。

    代价 = 两图亮度差 + 两图梯度差，重叠区外代价为 BIG，缝只能在重叠区里走。
    """

    h, w = layers[0][1].shape
    label = np.full((h, w), -1, np.int16)
    comp = np.zeros((h, w), np.float32)          # 当前合成结果的亮度
    seams = []
    for i, ((img, mask), g) in enumerate(zip(layers, gains)):
        valid = mask > 0
        gi = _gray(img, g)
        ov = valid & (label >= 0)
        if ov.any():
            ys, xs = np.nonzero(ov)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            a, b = comp[y0:y1, x0:x1], gi[y0:y1, x0:x1]
            gxa, gya = cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)
            gxb, gyb = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)
            cost = np.abs(a - b) + 0.25 * (np.abs(gxa - gxb) + np.abs(gya - gyb))
            cost = np.where(ov[y0:y1, x0:x1], cost, BIG)
            path = _dp_seam(cost) + x0
            cols = np.arange(w)[None, :]
            right = np.zeros((h, w), bool)
            right[y0:y1] = cols >= path[:, None]
            take = valid & ((label < 0) | right)
            seams.append(np.column_stack([path, np.arange(y0, y1)]))
        else:
            take = valid
            seams.append(None)
        label[take] = i
        comp[take] = gi[take]
    return label, seams


def seam_blend(layers, gains, label: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """每层权重 = 自己的标签区域做小半径高斯模糊再乘有效掩码，归一化后加权。"""

    h, w = label.shape
    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w), np.float32)
    for i, ((img, mask), g) in enumerate(zip(layers, gains)):
        own = (label == i).astype(np.float32)
        if not own.any():
            continue
        wgt = cv2.GaussianBlur(own, (0, 0), sigma) * (mask > 0)
        acc += img.astype(np.float32) * g * wgt[..., None]
        wsum += wgt
    out = np.zeros((h, w, 3), np.uint8)
    ok = wsum > 1e-6
    out[ok] = np.clip(acc[ok] / wsum[ok, None], 0, 255).astype(np.uint8)
    return out
