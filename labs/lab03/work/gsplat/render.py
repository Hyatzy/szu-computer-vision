# [INPUT] 投影、颜色、不透明度和可选的权重回调
# [OUTPUT] 合成图及覆盖掩码。背景只按剩余透射率合成一次。
# [POS] 供主实验与扩展训练共用的前向合成
# [PROTOCOL]: Update this header on change, then check CLAUDE.md
"""简化版 3D 高斯泼溅：投影 + 按深度排序的 alpha 合成。

只依赖 NumPy。核心两步：
  project_gaussians  三维各向同性高斯 -> 二维椭圆（J Σc Jᵀ）
  splat              每个高斯只写自己 3σ 窗口内的像素，前向合成
"""
from __future__ import annotations

import numpy as np

Z_NEAR = 0.2          # 相机前方的有效深度下界
SIGMA_EPS = 0.3       # 二维协方差的正则项，保证可逆


def isotropic_cov(N, sigma):
    """N 个各向同性三维协方差 (N,3,3)。"""
    return np.tile(np.eye(3) * (sigma ** 2), (N, 1, 1))


def project_gaussians(mu_w, cov_w, view, z_near=Z_NEAR, sigma_eps=SIGMA_EPS):
    """世界坐标高斯 -> 像素中心、二维协方差、相机深度。

    返回 dict：u, v, cov2d, z, radius, keep
      keep=False 的高斯在相机后方或过近，必须剔除。
    """
    R, t, K = view.R, view.t, view.K
    # macOS Accelerate BLAS 对有限输入的 matmul 会误报 divide/overflow 警告，这里屏蔽并在下面断言结果有限
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        mu_c = mu_w @ R.T + t                   # Xc = R Xw + t
    assert np.isfinite(mu_c).all(), "相机坐标出现非有限值"
    z = mu_c[:, 2]
    keep = z > z_near

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    zs = np.where(keep, z, 1.0)                 # 防止除零
    u = fx * mu_c[:, 0] / zs + cx
    v = fy * mu_c[:, 1] / zs + cy

    # 针孔投影对相机坐标的雅可比 J = d(u,v)/d(Xc)
    N = len(mu_w)
    J = np.zeros((N, 2, 3))
    J[:, 0, 0] = fx / zs
    J[:, 0, 2] = -fx * mu_c[:, 0] / zs ** 2
    J[:, 1, 1] = fy / zs
    J[:, 1, 2] = -fy * mu_c[:, 1] / zs ** 2

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        cov_c = R @ cov_w @ R.T                 # 世界协方差旋到相机系
        cov2d = J @ cov_c @ np.transpose(J, (0, 2, 1))
    assert np.isfinite(cov2d[keep]).all(), "二维协方差出现非有限值"
    cov2d += np.eye(2) * sigma_eps              # 加正对角项便于求逆

    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det = a * c - b * b
    ok = keep & (det > 1e-12)
    tr = 0.5 * (a + c)
    disc = np.sqrt(np.maximum(tr ** 2 - det, 0.0))
    lam_max = tr + disc                         # 最大特征值
    radius = 3.0 * np.sqrt(np.maximum(lam_max, 0.0))
    return dict(u=u, v=v, cov2d=cov2d, z=z, radius=radius, keep=ok)


def _inv2(cov):
    a, b, c = cov[0, 0], cov[0, 1], cov[1, 1]
    det = a * c - b * b
    return np.array([[c, -b], [-b, a]]) / det


def splat(proj, colors, opacity, H, W, bg=(0.0, 0.0, 0.0),
          order="near", weight_pow=1.0, max_radius=None, contribution=None):
    """前向合成：从最近的高斯开始，C += T·α·c，T ← T·(1-α)。

    order: "near" 正确（近->远）；"far" 反向，用来暴露排序错误；
           "raw" 保持输入顺序。
    """
    keep = proj["keep"]
    idx = np.nonzero(keep)[0]

    if order == "near":
        idx = idx[np.argsort(proj["z"][idx])]
    elif order == "far":
        idx = idx[np.argsort(-proj["z"][idx])]

    C = np.zeros((H, W, 3), dtype=float)
    T = np.ones((H, W), dtype=float)
    written = np.zeros((H, W), dtype=bool)

    # 包围盒严格取 3σ 半径；max_radius 仅供调试时限制超大近处高斯（默认不截断）
    rmax = np.inf if max_radius is None else max_radius * min(H, W)
    for i in idx:
        r = proj["radius"][i]
        if not np.isfinite(r) or r <= 0.5:
            continue
        r = min(r, rmax)
        ui, vi = proj["u"][i], proj["v"][i]
        x0 = max(0, int(np.floor(ui - r)))
        x1 = min(W - 1, int(np.ceil(ui + r)))
        y0 = max(0, int(np.floor(vi - r)))
        y1 = min(H - 1, int(np.ceil(vi + r)))
        if x1 < x0 or y1 < y0:
            continue

        ys = np.arange(y0, y1 + 1) + 0.5
        xs = np.arange(x0, x1 + 1) + 0.5
        dx = xs[None, :] - ui
        dy = ys[:, None] - vi
        inv = _inv2(proj["cov2d"][i])
        maha = inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
        w = np.exp(-0.5 * maha)
        if weight_pow != 1.0:
            w = w ** weight_pow
        alpha = np.clip(opacity[i] * w, 0.0, 0.99)
        alpha = np.where(w > 1e-3, alpha, 0.0)
        if not alpha.any():
            continue

        sub_T = T[y0:y1 + 1, x0:x1 + 1]
        sub_C = C[y0:y1 + 1, x0:x1 + 1]
        weight = sub_T * alpha
        if contribution is not None:
            contribution(i, x0, y0, weight)
        sub_C += weight[:, :, None] * colors[i][None, None, :]
        sub_T *= (1.0 - alpha)
        written[y0:y1 + 1, x0:x1 + 1] |= alpha > 0

    C += T[:, :, None] * np.asarray(bg, dtype=float)   # 剩余透射率乘背景
    return np.clip(C, 0.0, 1.0), written


def render_view(mu_w, cov_w, colors, opacity, view, order="near", bg=(0, 0, 0)):
    proj = project_gaussians(mu_w, cov_w, view)
    img, _ = splat(proj, colors, opacity, view.H, view.W, bg=bg, order=order)
    return img, proj


def shadow_image(mu_w, cov_w, colors, opacity, view):
    """只用投影中心打点，作为几何对照（不含任何椭圆）。"""
    proj = project_gaussians(mu_w, cov_w, view)
    img = np.zeros((view.H, view.W, 3), dtype=float)
    m = proj["keep"]
    u = np.round(proj["u"][m] - 0.5).astype(int)
    v = np.round(proj["v"][m] - 0.5).astype(int)
    ins = (u >= 0) & (u < view.W) & (v >= 0) & (v < view.H)
    img[v[ins], u[ins]] = colors[m][ins]
    return img, proj
