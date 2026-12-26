"""
[INPUT]: 依赖 numpy、OpenCV、torch、lpips
[OUTPUT]: 对外提供 ROOT/DATA/OUT 路径、load_rgb/save_rgb、to_tensor/to_numpy、psnr/ssim/LpipsMeter、Timer、run_dir、update_metrics
[POS]: experiments 的公共底座。指标口径与 Multinex 官方 test.py 一致（PSNR 用 [0,1] 浮点 RGB；SSIM 为 uint8 逐通道高斯窗均值），不用 GT-Mean。图像读写经字节缓冲（imdecode/imencode），Windows 中文路径可用
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NVX_DATA", ROOT / "data"))
OUT = Path(os.environ.get("NVX_OUT", ROOT / "outputs"))


# ============================================================
# 读写与张量转换
# ============================================================
def load_rgb(path):
    # 经字节缓冲解码：Windows 上 cv2.imread 读不了含中文的路径
    buf = np.fromfile(str(path), dtype=np.uint8) if Path(path).is_file() else None
    img = None if buf is None else cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def save_rgb(path, img):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(Path(path).suffix, cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError(f"无法编码图像：{path}")
    buf.tofile(str(path))


def to_tensor(img, device):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).to(device)


def to_numpy(t):
    return t.squeeze(0).permute(1, 2, 0).float().cpu().numpy()


# ============================================================
# 指标：与官方 Enhancement/utils.py 同口径
# ============================================================
def psnr(pred, gt):
    mse = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))


def _ssim_channel(a, b):
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    a, b = a.astype(np.float64), b.astype(np.float64)
    k = cv2.getGaussianKernel(11, 1.5)
    win = np.outer(k, k.T)
    f = lambda z: cv2.filter2D(z, -1, win)[5:-5, 5:-5]
    mu1, mu2 = f(a), f(b)
    s1, s2, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s1 + s2 + c2))
    return m.mean()


def ssim(pred, gt):
    p = (np.clip(pred, 0, 1) * 255).round().astype(np.uint8)
    g = (np.clip(gt, 0, 1) * 255).round().astype(np.uint8)
    return float(np.mean([_ssim_channel(p[..., i], g[..., i]) for i in range(3)]))


class LpipsMeter:
    """LPIPS(alex)，首次调用时才加载网络。"""

    def __init__(self, device):
        self.device, self.fn = device, None

    def __call__(self, pred, gt):
        if self.fn is None:
            import lpips
            self.fn = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
        with torch.no_grad():
            a = to_tensor(pred, self.device) * 2 - 1
            b = to_tensor(gt, self.device) * 2 - 1
            return float(self.fn(a, b).item())


# ============================================================
# 计时：GPU/MPS 异步，计时前后同步
# ============================================================
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class Timer:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        _sync(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        _sync(self.device)
        self.ms = (time.perf_counter() - self.t0) * 1000


def run_dir(exp, tag, overwrite=False):
    """outputs/<exp>/<tag>/。同一 tag 已有结果时拒绝覆盖，换 tag 另存一版。"""
    d = OUT / exp / tag
    if d.exists() and any(d.iterdir()) and not overwrite:
        raise SystemExit(f"{d} 已有结果。换 --tag，或加 --overwrite 明确覆盖。")
    d.mkdir(parents=True, exist_ok=True)
    return d


# ============================================================
# outputs/metrics.json：报告里所有汇总数字的唯一来源，按实验键合并写入
# ============================================================
def update_metrics(key, value):
    path = OUT / "metrics.json"
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
