"""
[INPUT]: 依赖 numpy；输入正常光照 sRGB 图（HxWx3 float32 [0,1]）
[OUTPUT]: 对外提供 srgb_to_linear、linear_to_srgb、simulate_lowlight、noisy_realizations
[POS]: 开题第 15 节“退化模拟”接口（三个科研接口之一）。第一版只作探索工具：由正常光照图按曝光系数、噪声参数与种子生成同曝光无噪图、加噪图及元数据；课程实验不依赖它
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import numpy as np

# ============================================================
# 简化模型（开题第 3 节）：线性空间 I_lin = t·X + n，Var(n|X) = a·t·X + b
#   t = 2^EV（EV ≤ 0 表示欠曝）
#   a 为光子噪声增益（Poisson 部分，按 a 缩放的泊松分布实现），b 为读出噪声方差
# 相机处理 P 近似为标准 sRGB 伽马曲线。这只是第一版模拟，不等于真实相机 ISP
# ============================================================


def srgb_to_linear(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _noisy_linear(lin_dark, a, b, rng):
    if a > 0:
        shot = rng.poisson(lin_dark / a) * a
    else:
        shot = lin_dark
    read = rng.normal(0.0, np.sqrt(b), size=lin_dark.shape) if b > 0 else 0.0
    return shot + read


def simulate_lowlight(img, ev=-3.0, a=0.01, b=1e-4, seed=0, illum_map=None):
    """
    返回 (clean_dark, noisy, meta)，均为 sRGB float32 [0,1]。
    clean_dark：同曝光无噪图，是衡量噪声影响的参照（例如 φ(noisy) − φ(clean_dark)），不是正常曝光 GT。
    illum_map：可选 HxW 空间光照系数（乘在 t 上），用于构造空间不均匀光照。
    """
    rng = np.random.default_rng(seed)
    t = 2.0 ** ev
    lin = srgb_to_linear(img.astype(np.float64))
    gain = t if illum_map is None else t * illum_map[..., None]
    lin_dark = lin * gain
    clean = linear_to_srgb(lin_dark).astype(np.float32)
    noisy = linear_to_srgb(_noisy_linear(lin_dark, a, b, rng)).astype(np.float32)
    meta = {"ev": ev, "t": t, "a": a, "b": b, "seed": seed, "spatial": illum_map is not None,
            "model": "srgb-gamma + poisson-gaussian v1"}
    return clean, noisy, meta


def noisy_realizations(img, n, ev=-3.0, a=0.01, b=1e-4, seed=0, illum_map=None):
    """同一场景、同一曝光下的 n 次独立加噪（种子 seed..seed+n-1），clean_dark 只算一次。"""
    clean, _, meta = simulate_lowlight(img, ev, a, b, seed, illum_map)
    noisy = [simulate_lowlight(img, ev, a, b, seed + i, illum_map)[1] for i in range(n)]
    meta = {**meta, "n": n}
    return clean, np.stack(noisy), meta
