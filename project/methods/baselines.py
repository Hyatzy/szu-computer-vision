"""
[INPUT]: 依赖 numpy、OpenCV；输入 HxWx3 RGB float32 [0,1]
[OUTPUT]: 对外提供 gamma_correct、clahe
[POS]: methods 的传统基线，供增强实验对照；不参与 LAM 与网络推理
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import cv2
import numpy as np


def gamma_correct(img, gamma):
    """I_out = I^gamma，gamma < 1 提亮。"""
    return np.power(np.clip(img, 0, 1), gamma).astype(np.float32)


def clahe(img, clip_limit=2.0, tile=8):
    """只在 Lab 的 L 通道做 CLAHE，避免色偏。"""
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
