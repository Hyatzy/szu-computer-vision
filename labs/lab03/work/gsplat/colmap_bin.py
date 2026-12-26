"""纯 NumPy 读取 COLMAP 稀疏模型二进制文件（cameras.bin / images.bin / points3D.bin）。

不依赖 pycolmap：该包在 macOS venv 里会注册 glog 信号处理，且与 Accelerate 版 numpy
同进程时出现过挂起，所以这里按 COLMAP 官方二进制格式自行解析。
"""
from __future__ import annotations

import os
import struct

import numpy as np

# COLMAP 相机模型 id -> (名称, 参数个数)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}


def _read(f, fmt):
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(size))


def read_cameras(path):
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cid, model_id, w, h = _read(f, "iiQQ")
            name, npar = CAMERA_MODELS[model_id]
            params = np.array(_read(f, "d" * npar))
            cams[cid] = dict(id=cid, model=name, width=w, height=h, params=params)
    return cams


def qvec_to_R(q):
    """COLMAP 四元数 (w, x, y, z) -> 旋转矩阵（世界 -> 相机）。"""
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_images(path):
    imgs = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            (iid,) = _read(f, "i")
            q = np.array(_read(f, "dddd"))
            t = np.array(_read(f, "ddd"))
            (cid,) = _read(f, "i")
            name = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            (np2d,) = _read(f, "Q")
            raw = np.frombuffer(f.read(24 * np2d),
                                dtype=[("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
            imgs[iid] = dict(id=iid, R=qvec_to_R(q), t=t, camera_id=cid,
                             name=name.decode("utf-8"),
                             xy=np.stack([raw["x"], raw["y"]], 1).copy(),
                             point3D_ids=raw["pid"].copy())
    return imgs


def read_points3D(path):
    ids, xyz, rgb, err = [], [], [], []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            pid, x, y, z, r, g, b, e, tl = _read(f, "QdddBBBdQ")
            f.seek(8 * tl, os.SEEK_CUR)          # 跳过 track (image_id, point2D_idx)
            ids.append(pid); xyz.append((x, y, z)); rgb.append((r, g, b)); err.append(e)
    order = np.argsort(ids)                      # 固定按 point3D_id 升序，保证索引可复现
    return (np.asarray(ids, dtype=np.int64)[order], np.asarray(xyz, float)[order],
            np.asarray(rgb, np.uint8)[order], np.asarray(err, float)[order])


def read_model(model_dir):
    return (read_cameras(os.path.join(model_dir, "cameras.bin")),
            read_images(os.path.join(model_dir, "images.bin")),
            read_points3D(os.path.join(model_dir, "points3D.bin")))
