"""
[INPUT]: 依赖 torch；输入为原图与任一增强网络输出，二者同尺寸、取值 [0,1]
[OUTPUT]: 对外提供 luminance、gaussian_blur、alpha_from_luminance、lam_fuse、LAM_MODES
[POS]: methods 的唯一自研模块 LAM（局部光照感知融合）。不依赖具体增强网络，消融变体与正式方法共用同一函数
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import math

import torch
import torch.nn.functional as F

# ============================================================
# 开题第 9 节：Y → L = Gσ * Y → α = clip((τh − L)/(τh − τl), 0, 1)
#            I_out = α ⊙ I_enh + (1 − α) ⊙ I_in
# 消融变体：
#   smooth  正式 LAM，α 由高斯平滑后的局部亮度决定
#   pixel   α 由逐像素亮度决定（无平滑）
#   fixed   α 取 smooth 版 α 的全图均值（同样的平均混合比例，去掉空间自适应）
# ============================================================
LAM_MODES = ("smooth", "pixel", "fixed")


def luminance(x):
    """BT.601 亮度，x: (B,3,H,W) → (B,1,H,W)。"""
    w = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


def gaussian_blur(y, sigma):
    """可分离高斯滤波，反射边界；sigma 以像素计。"""
    if sigma <= 0:
        return y
    r = max(1, int(math.ceil(3 * sigma)))
    r = min(r, y.shape[-2] - 1, y.shape[-1] - 1)
    t = torch.arange(-r, r + 1, device=y.device, dtype=y.dtype)
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return y


def alpha_from_luminance(L, tau_l, tau_h):
    assert tau_h > tau_l, "需要 τh > τl"
    return ((tau_h - L) / (tau_h - tau_l)).clamp(0, 1)


def lam_fuse(inp, enh, tau_l=0.15, tau_h=0.65, sigma=15.0, mode="smooth"):
    """返回 (融合结果, α 图, 局部亮度 L)。α 图形状 (B,1,H,W)。"""
    Y = luminance(inp)
    L_smooth = gaussian_blur(Y, sigma)
    if mode == "smooth":
        L = L_smooth
        alpha = alpha_from_luminance(L, tau_l, tau_h)
    elif mode == "pixel":
        L = Y
        alpha = alpha_from_luminance(L, tau_l, tau_h)
    elif mode == "fixed":
        L = L_smooth
        a = alpha_from_luminance(L, tau_l, tau_h).mean(dim=(1, 2, 3), keepdim=True)
        alpha = a.expand_as(Y)
    else:
        raise ValueError(f"未知 LAM 模式: {mode}")
    out = alpha * enh + (1 - alpha) * inp
    return out, alpha, L
