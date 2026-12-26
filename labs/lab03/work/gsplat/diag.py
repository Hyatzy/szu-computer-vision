"""诊断工具（不参与正式渲染）：逐高斯记录合成过程中的透射率与深度。

与 render.splat 使用完全相同的近->远顺序、3σ 包围盒和 α 公式，只是额外记录：
  Tc[i]     第 i 个高斯合成"之前"其投影中心像素的透射率 T（≈ 该高斯中心是否被前面的高斯挡住）
  zfront    每个像素上第一个 α>0.3 的高斯的深度（前景深度）
  zmin/zmax 每个像素上 α>0.05 的高斯的最小/最大深度（深度跨度大 = 遮挡边界）
"""
from __future__ import annotations

import numpy as np

from .render import _inv2


def trace(proj, opacity, H, W):
    keep = proj["keep"]
    idx = np.nonzero(keep)[0]
    idx = idx[np.argsort(proj["z"][idx])]          # 近 -> 远，与正式渲染一致
    T = np.ones((H, W))
    Tc = np.full(len(keep), np.nan)
    zfront = np.full((H, W), np.inf)
    zmin = np.full((H, W), np.inf)
    zmax = np.zeros((H, W))
    for i in idx:
        u, v, r, z = proj["u"][i], proj["v"][i], proj["radius"][i], proj["z"][i]
        cu, cv = int(np.floor(u)), int(np.floor(v))
        if 0 <= cu < W and 0 <= cv < H:
            Tc[i] = T[cv, cu]
        x0 = max(0, int(np.floor(u - r))); x1 = min(W - 1, int(np.ceil(u + r)))
        y0 = max(0, int(np.floor(v - r))); y1 = min(H - 1, int(np.ceil(v + r)))
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1) + 0.5; ys = np.arange(y0, y1 + 1) + 0.5
        dx = xs[None, :] - u; dy = ys[:, None] - v
        inv = _inv2(proj["cov2d"][i])
        w = np.exp(-0.5 * (inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy))
        a = np.clip(opacity[i] * w, 0, 0.99); a = np.where(w > 1e-3, a, 0.0)
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        zf = zfront[sl]; zf[(a > 0.3) & np.isinf(zf)] = z
        m = a > 0.05
        zmin[sl] = np.where(m, np.minimum(zmin[sl], z), zmin[sl])
        zmax[sl] = np.where(m, np.maximum(zmax[sl], z), zmax[sl])
        T[sl] *= (1 - a)
    return dict(Tc=Tc, zfront=zfront, zmin=zmin, zmax=zmax)
