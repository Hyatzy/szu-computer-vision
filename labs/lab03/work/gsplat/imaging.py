"""最小图像工具：读存、缩放、标签、去畸变。只依赖 NumPy + Pillow。"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_rgb(path, img):
    Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).save(path)


def resize_nearest(img, k):
    h, w = img.shape[:2]
    idx_y = (np.arange(int(h * k)) / k).astype(int).clip(0, h - 1)
    idx_x = (np.arange(int(w * k)) / k).astype(int).clip(0, w - 1)
    return img[idx_y][:, idx_x]


def resize_bilinear(img, w, h):
    H, W = img.shape[:2]
    ys = (np.arange(h) + 0.5) * H / h - 0.5
    xs = (np.arange(w) + 0.5) * W / w - 0.5
    y0 = np.floor(ys).astype(int).clip(0, H - 1)
    x0 = np.floor(xs).astype(int).clip(0, W - 1)
    y1 = (y0 + 1).clip(0, H - 1)
    x1 = (x0 + 1).clip(0, W - 1)
    wy = (ys - y0).clip(0, 1)[:, None, None]
    wx = (xs - x0).clip(0, 1)[None, :, None]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return (top * (1 - wy) + bot * wy).astype(np.float32)


def _distort(x, y, k):
    """OPENCV 畸变模型（k1,k2,p1,p2 或加 k3）。"""
    k1, k2, p1, p2 = k[0], k[1], k[2], k[3]
    k3 = k[4] if len(k) > 4 else 0.0
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


def undistort(img, K, dist):
    """逆映射去畸变：对每个输出像素求其在畸变图中的来源坐标，双线性采样。"""
    if dist is None or not np.any(np.asarray(dist)):
        return img
    H, W = img.shape[:2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (us - cx) / fx
    y = (vs - cy) / fy
    xd, yd = _distort(x, y, np.asarray(dist, dtype=float))
    sd_x = np.clip(xd * fx + cx - 0.5, 0, W - 1)
    sd_y = np.clip(yd * fy + cy - 0.5, 0, H - 1)
    x0 = np.floor(sd_x).astype(int); y0 = np.floor(sd_y).astype(int)
    x1 = (x0 + 1).clip(0, W - 1); y1 = (y0 + 1).clip(0, H - 1)
    wx = (sd_x - x0)[:, :, None]; wy = (sd_y - y0)[:, :, None]
    out = (img[y0, x0] * (1 - wx) * (1 - wy) + img[y0, x1] * wx * (1 - wy)
           + img[y1, x0] * (1 - wx) * wy + img[y1, x1] * wx * wy)
    return out.astype(np.float32)


def draw_label(img, text, scale=1):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.text((3, 1), text, fill=(255, 255, 255))
    out = np.asarray(im, dtype=np.float32) / 255.0
    if scale > 1:
        out = resize_nearest(out, scale)
    return out


def box_mean(x, k):
    """积分图均值滤波，用于找差异最集中的区域。"""
    pad = k // 2
    p = np.pad(x.astype(np.float64), pad, mode="edge")
    ii = p.cumsum(0).cumsum(1)
    ii = np.pad(ii, ((1, 0), (1, 0)))
    H, W = x.shape
    s = (ii[k:k + H, k:k + W] - ii[0:H, k:k + W]
         - ii[k:k + H, 0:W] + ii[0:H, 0:W])
    return (s / (k * k)).astype(np.float32)
